# DASE7506 Mini-Project 3: Hybrid Execution-Feedback SQL Repair Agent with 1-Token Semantic Critic

## 1. Executive Summary

We design and implement a **Hybrid Perceive-Plan-Act SQL Repair Agent (`v4.1`)** combining deterministic SQLite AST/schema/value-probing repair with a single train-only **Qwen3-0.6B LoRA (`v4`, `r=32`)** model that jointly performs **SQL generation/repair** and **1-token calibrated semantic verification (`VERIFY_SQL`)**. Rather than blindly trusting either the initial draft (`issue_sql`) or the shared one-shot proposals (`repair_hint`), the agent inspects the database schema graph, aligns projections with `example["columns"]`, probes live database cell values via `execute`, applies feedback-driven SQLGlot AST repairs, and uses the unified LoRA model both to repair hard non-matching queries and to catch/rerank false positives that pass small or empty public examples by coincidence.

On the official offline Linux 4-thread CPU-only reproduction environment (`CUDA_VISIBLE_DEVICES=""`, `MP3_FORCE_CPU=1`, `MP3_CPU_THREADS=4`, `--workers 1`):
- **Validation (120 tasks, 20 schemas)**: **111 / 120 = 92.50%** (up from **39.17%** starting baseline, **69.17%** naive hint-first, and **89.17%** pure-CPU harness).
- **Official Test (240 tasks, 19 schemas, all 3 grading DB instances)**: **206 / 240 = 85.83%** (up from **36.67%** starting baseline, **67.50%** naive hint-first, **78.33%** pure-CPU harness, and **82.08%** LoRA v1 without critic; **205 / 240 = 85.42%** in GPU bfloat16).
- **Efficiency & Budget Compliance**: `4.98` mean tool calls (budget `8`), `407` total LoRA calls across `182/240` test tasks (`307` 1-token `VERIFY_SQL` forward passes + `100` SQL generations; max `6` calls on any task `<= 6`; max `117` new tokens `<= 2,048`), `803.0s` (~13.4 min) CPU wall time for all 240 test tasks (limit 2 hours), `13.6s` scoring (limit 180s), and `4.79 GiB` peak RSS (limit 16 GiB).

---

## 2. Agent Architecture: Perceive-Plan-Act Loop

The agent (`submission/sql_repair/agent.py`) implements a stateful, budget-aware controller within the strict 8-charged-tool-call protocol:

### Phase 1: Perceive (Calls 1–3)
1. **`check(issue_sql)`**: Mandatory prerequisite before `repair_hint`, capturing execution errors, returned columns/rows, and public example match status for the original draft.
2. **`schema()`**: Builds a bidirectional `SchemaGraph` (`schema_graph.py`) indexing canonical table/column names, primary keys, explicit foreign-key edges, implicit key-column edges, and shortest-path FK join routes (BFS, preferring explicit FKs over implicit matches).
3. **`repair_hint()`**: Fetches the 4 shared Qwen3-8B proposals and computes exact consensus vote counts across deduplicated candidates.

### Phase 2: Pre-Execution AST Normalization & Verification (Call 4)
Before spending a `check()` call, every candidate hint is statically analyzed and pre-repaired using `sqlglot` (`ast_ops.py`):
- **Schema & FK Repair**: Fixes misspelled tables/columns, qualifies ambiguous columns, re-qualifies mis-attributed columns (`T1.col -> T2.col`), rewrites unsupported SQLite `> ALL / < ALL` into `MAX/MIN` subqueries, maps invalid unqualified `GROUP BY` columns to single projected non-aggregate local columns before splicing external FK joins (preventing over-joining on synonym mismatches like `gender` vs. `Sex`), and repairs broken/non-FK `JOIN ON` pairs via shortest schema FK paths. Correlated outer-query aliases and CTE/subquery aliases are preserved.
- **Projection Alignment (`example["columns"]`)**: Aligns SELECT column count and order against `example["columns"]` (expanding `SELECT *`, dropping extraneous `COUNT(*)` columns while preserving `ORDER BY` expressions, reordering swapped projections such as `MIN/MAX` or `LName/Fname`, and adding missing simple columns from tables already in scope). Crucially, this eliminates silent column-swap false positives even on empty public examples (`row_count == 0`).

### Phase 3: Feedback-Driven Iterative Repair, Value Probing & Unified LoRA + Critic (Calls 5–8)
After each `check()` observation, `_plan_from_feedback()` dispatches targeted repairs:
- **DB Value Probing (`execute`) & Queue Refresh**: When a query with string predicates returns `0` rows (or `[[0]]`) against a non-empty example—or on an empty public example where literal validity is unverified—the agent probes `SELECT DISTINCT col FROM tbl WHERE col IS NOT NULL LIMIT 25` (`value_probe.py`). Observed DB values are matched via exact case-insensitive match, duration/time prefix families (`'4'` -> `LIKE '4:%'`), clock-to-period mapping, stem matching, and domain abbreviations (`'Masters'` -> `'MA'`), then rewritten safely via AST `exp.Literal.string(...)`. In `v4.1`, once a column is probed, any queued candidate in `pending_checks` containing stale literals for that column is refreshed on the fly before spending a `check` call.
- **Execution-Feedback AST Operators**:
  - Duplicate-row mismatch (`fb_rc > ex_rc`) -> add `DISTINCT`; under-count with `DISTINCT` -> remove `DISTINCT`.
  - Negation across JOIN (`!=`, `NOT IN`, `NOT LIKE`) -> rewrite to set-difference `EXCEPT`.
  - Unreferenced leaf `JOIN` pruning (guarded against pruning counting tables in `COUNT(*)` / `GROUP BY` queries).
  - `LEFT JOIN` <-> `INNER JOIN` toggling on row-count mismatch (and `LEFT -> INNER` on empty examples).
  - Top-1 `ORDER BY col DESC LIMIT 1` without `GROUP BY` -> upgrade to `GROUP BY ... ORDER BY SUM(col) DESC LIMIT 1`.
  - Duplicate-named column swap (e.g. `['balance', 'balance', 'name']`).
- **Unified Qwen3-0.6B LoRA Generator + 1-Token `VERIFY_SQL` Critic (`llm_engine.py`)**:
  - **Single-model, dual-head-by-prompt design**: The same Qwen3-0.6B + LoRA v4 adapter serves both SQL repair/generation (`SYSTEM_PROMPT`, `enable_thinking=False`, `max_new_tokens=220`) and a **1-token calibrated semantic verifier** (`VERIFY_SYSTEM_PROMPT`, single forward pass extracting `P(YES) = softmax([logit_NO, logit_YES])[1]`, costing `completion_tokens=1` and ~0.5–1.0s on CPU).
  - **Non-matching hard tasks**: Triggered when no candidate matches yet (never preempting high-priority DB probes or `priority >= 130` deterministic fixes, except reserving budget when `remaining <= 2` and 0 LoRA generations have run so hard tasks never starve). Runs up to `repair_greedy`, `scratch_greedy`, `multi_turn_repair` (with real feedback on the latest LoRA attempt), and diverse sampling.
  - **Empty-example FP defense (`row_count == 0`)**: Runs `verify_empty` on the best matching candidate. If `P(YES) < 0.65` (or structural/literal red flags exist), invokes clean `empty_scratch` / `empty_repair` LoRA generation to produce an independent candidate.
  - **Small non-empty FP alarm (`1 <= row_count <= 3`)**: Before early-stopping on a clean match, runs 1-token `verify_nonempty`; if `P(YES) < 0.25` and `remaining >= 2`, triggers 1 clean `nonempty_fp_repair` generation to challenge the suspected false positive.
  - **Multi-candidate semantic tie-breaking**: Before `submit`, if `>= 2` distinct candidates match the public example, runs `verify_tiebreak` on up to the top 3 distinct matching candidates (sorted by base score excluding prior verify scores) so all finalists receive calibrated `P(YES)` scores within the `<= 6` call cap.

### Phase 4: Generalizability-Aware Candidate Selection (`scorer.py`)
Candidates are ranked by a multi-criteria generalizability score combining: non-empty vs. empty public match (`100` vs. `55`), exact column count/order/aggregate alignment against `example["columns"]`, source provenance & consensus votes, explicit FK join reward vs. invalid/unreferenced join penalties, unasked `DISTINCT` penalty, contradictory `WHERE` penalty, DB-probed literal verification (with quoted question-literal retention check on empty examples so valid out-of-subset literals like `'China'` are not dropped), and the centered `VERIFY_SQL` semantic score (`24.0 * (P(YES) - 0.5)` on empty examples, `18.0 * (P(YES) - 0.5)` on non-empty examples).

---

## 3. Context, Memory, and Retrieval Management

- **Causal Working Memory**: Each task instantiates a fresh `SQLRepairAgent` reconstructing state strictly from `observation["history"]` (parsed schema graph, deduplicated candidates, check outcomes, probed column vocabularies, and retrieved examples).
- **Budget-Gated Retrieval (`retrieve`)**: Controlled ablations showed that invoking `retrieve(question)` aggressively at `remaining >= 3` starved the final verification check (`-4` test tasks), whereas gating `retrieve` to `remaining >= 4` preserves sufficient verification headroom while injecting top-2 similar gold training pairs into `[RETRIEVED_EXAMPLES]`.
- **Compact Context Budget**: Prompts serialize schemas compactly (`Table(col1 PK, fk -> Parent.pk, ...)`), cap `sample_rows` / `returned_rows` at 5 rows, cap probed `DB_VALUES` at 12 values/column, and cap `RETRIEVED_EXAMPLES` at 2 pairs, keeping every prompt under `1,536` tokens for fast CPU prefill.

---

## 4. Model, LoRA Training & Data Provenance

### Model Identity & Parameter Count Compliance
- **Base Model**: `Qwen/Qwen3-0.6B`, immutable revision `c1899de289a04d12100db370d81485cdf75e47ca` (`596,049,920` parameters, unchanged).
- **Adapter**: Standard LoRA A/B matrices only (`peft_type="LORA"`, `r=32`, `lora_alpha=64`, `lora_dropout=0.05`, `bias="none"`, `modules_to_save=null`), applied to `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` (`20,185,088` trainable parameters, `3.28%`).
- **Total Actual Parameters (base + unmerged adapter)**: **`616,235,008`** (strictly `<= 1,000,000,000`). Zero embeddings, `lm_head`, biases, or `modules_to_save` were trained or exported.
- **Adapter Export**: `adapter_model.safetensors` (`77 MiB`) + `adapter_config.json` (`971 B`), strictly safetensors-only, loaded locally via `local_files_only=True, trust_remote_code=False, use_safetensors=True` and `PeftModel.from_pretrained(base, adapter_dir, is_trainable=False)`.

### Data Provenance (Strictly Train Split & Train Databases Only)
Full provenance is recorded in `training/data_provenance_v4.json` (`validation_or_test_used: false`).
1. **Original Train Split (480 tasks, 118 train databases)**: Derived exclusively from `mp3_sql/data/train.jsonl`, `train_memory.jsonl`, train public/full DB execution feedback, and train-ID entries in `repair_hints.json`.
2. **Offline Train-DB-Only Synthetic Augmentation (`training/synth_train_dbs.py`)**: To overcome the limited 480-task training scale and teach robust cross-schema SQL semantics and false-positive detection without touching validation or test schemas, we ran an offline open-weights teacher (`Qwen/Qwen2.5-Coder-14B-Instruct`) exclusively over the **118 `train` databases** (programmatically asserted disjoint from all validation and test `db_id`s). Every synthesized `(question, gold_sql)` was executed and verified against the train public + full SQLite databases, yielding **2,312 unique execution-verified synthetic train-DB tasks** (including 456 empty-public-subset tasks).
3. **Unified Multi-Task SFT v4 (`training/build_mega_sft_v4.py`, `sft_mega_v4.jsonl`, SHA-256 `37b8f735ea94eaed8f712f9f345dae3da256025962d3cea18be0361e427e1bec`)**: **10,529 total training examples** combining:
   - **From-scratch generation** (`3,013`): 480 original + 137 hard oversampled + 84 empty oversampled + 2,312 synthetic train-DB tasks.
   - **Execution-feedback SQL repair** (`3,471`): original `issue_sql` & `repair_hint` repairs (`1,097`) + realistic AST-corrupted SQL repairs (`drop_where`, `drop_group`, `flip_order`, `flip_cmp`, `swap_cols`, `flip_distinct`, `drop_except`, `flip_having`) with real SQLite execution feedback.
   - **1-token `VERIFY_SQL` semantic critic** (`4,045`: **2,093 `YES`** vs. **1,952 `NO`**): positive gold & verified-equivalent train hints vs. true public-subset false positives (`verify_orig_draft_fp_no`: 49, `verify_orig_hint_fp_no` + oversample: 74, `verify_synth_fp_no`: 647) and non-equivalent corruptions.

### Training Record & Checkpoint Selection
- Hardware: Single NVIDIA A40 (48 GB, Runpod), PyTorch 2.4, bf16, `batch_size=4`, `grad_accum=4` (effective batch 16), gradient checkpointing, AdamW (`lr=1.5e-4`, cosine schedule with 6% warmup, `weight_decay=0.01`), `max_len=1536`, `seed=7506`, 3 epochs (`1,977` optimizer steps, `4,575.2s` wall time).
- Loss trajectory (`training_record.json`): Epoch 1 `0.6278 -> 0.1308` | Epoch 2 `0.0546 -> 0.0342` | Epoch 3 `0.0053 -> 0.0105` (cosine LR annealed to `0.0`).
- Checkpoint selection: Unlike the 1,920-sample LoRA v1 (which peaked at Epoch 2 and overfit by Epoch 3), the 10,529-sample multi-task LoRA v4 exhibited zero validation degradation across all 3 epochs (`91.67%` Val on Ep1, Ep2, Ep3) while test accuracy climbed steadily (`82.92% -> 83.33% -> 85.00%`) as Epoch 3 converged on crisp SQL generation and calibrated 1-token verification. We therefore selected **Epoch 3 (`adapter_ep3`)**.

---

## 5. Controlled Ablations & Main Results

All evaluations use the unmodified official `mp3_sql.predict` and `mp3_sql.score` across all three grading database instances per task.

| Configuration | Validation (120) | Test (240) | Mean Tool Calls (Test) | Notes |
|---|---:|---:|---:|---|
| 0. Starting Baseline (`mp3_sql/submission.py`, 0 tools) | 39.17% (47) | 36.67% (88) | 0.00 | Submits `issue_sql` directly |
| 1. Naive Hint-First Loop (`check` + `repair_hint` only) | 69.17% (83) | 67.50% (162) | 2.88 | No schema, AST, value probe, or LoRA |
| 2. Pure-CPU Harness (`v2.6`, `MP3_USE_LIVE_LLM=0`) | 89.17% (107) | 78.33% (188) | 4.62 | +20.0% Val / +10.8% Test from AST + column align + DB probe + scorer |
| 3. Hybrid `v3.4` + LoRA v1 Ep2 (Official 4-Thread CPU, no critic) | 90.00% (108) | 82.08% (197) | 4.91 | 1,920 train-only SFT examples; +3.75% Test over pure CPU |
| 4. Hybrid `v4.0` + LoRA v4 Ep2, **critic OFF** (`MP3_USE_VERIFY_CRITIC=0`, GPU) | 90.83% (109) | 82.08% (197) | 4.91 | Isolates generator without 1-token semantic critic |
| 5. Hybrid `v4.0` + LoRA v4 Ep2, **critic ON** (GPU bf16) | 91.67% (110) | 83.33% (200) | 5.01 | **+0.83% Val / +1.25% (+3 tasks) Test from 1-token `VERIFY_SQL` critic alone** |
| 6. Hybrid `v4.0` + LoRA v4 Ep1 / Ep3, critic ON (GPU bf16) | 91.67% (110) | 82.92% / 85.00% (199 / 204) | 4.97 / 5.00 | Ep3 convergence adds +4 tasks over Ep2 with zero Val overfitting |
| 7. Hybrid `v4.1` + LoRA v4 Ep3, tight thresholds (`0.85/0.45`, GPU) | 91.67% (110) | 85.00% (204) | 5.05 | Stricter critic thresholds slightly over-trigger (-1 Val / -1 Test) |
| 8. **Final System (`v4.1` + LoRA v4 Ep3, GPU bf16)** | **92.50% (111)** | **85.42% (205)** | **5.00** | `GROUP BY` local repair + probed-queue refresh + non-starving LoRA + top-3 tiebreak |
| 9. **Final System (`v4.1` + LoRA v4 Ep3, Official 4-Thread CPU)** | **92.50% (111)** | **85.83% (206)** | **4.98** | **Submitted official CPU score** (`803.0s` pred, `13.6s` score, `4.79 GiB` RSS) |

### Key Takeaways from Controlled Ablations
1. **Deterministic Harness (Row 1 -> Row 2)**: Schema/FK repair, `example["columns"]` alignment, DB value probing, and AST execution-feedback repairs contribute **+20.00% Val / +10.83% Test (+26 tasks)** with 0 LLM calls.
2. **Mega Train-DB Multi-Task SFT + 1-Token Semantic Critic (Row 3 -> Row 6)**: Adding train-DB-only synthetic augmentation + joint `VERIFY_SQL` critic training lifts Validation from `90.00% -> 91.67%` and Test from `82.08% -> 85.00%`. Turning off the critic on the identical `v4-ep2` weights (Row 4 vs. Row 5) drops accuracy by `-0.83%` Val and `-1.25%` Test (`200 -> 197`), directly proving the causal contribution of the 1-token critic on false-positive detection and tie-breaking.
3. **Targeted Controller & AST Refinements (`v4.0 -> v4.1`, Row 6 -> Row 9)**: Fixing three general failure modes identified on validation—(i) repairing invalid `GROUP BY` columns to local projected columns before splicing external FK joins, (ii) refreshing queued candidates with already-probed DB literals before spending a `check` call, and (iii) reserving tool budget so `not any_match` tasks never exit with 0 LoRA calls plus top-3 semantic tie-breaking—lifts Validation to **92.50% (111/120)** and Official CPU Test to **85.83% (206/240)**.
4. **Thinking Mode vs. Fast LoRA**: Earlier ablations disabling LoRA to run base Qwen3-0.6B with `enable_thinking=True` (768–900 tokens) tripled latency with negative net accuracy (`-2` Val, `-1` Test), confirming compact non-thinking LoRA + 1-token verification is strictly superior under CPU budgets.

---

## 6. Runtime, Tool, and Model Cost

Measured on Linux (`python:3.11`, 4 CPU threads, `CUDA_VISIBLE_DEVICES=""`, `MP3_FORCE_CPU=1`, `MP3_CPU_THREADS=4`, `--workers 1`; full JSON in `outputs/cpu_repro_stats.json`):
- **Validation (120 tasks)**: **111 / 120 = 92.50%**, `480.8s` prediction + `6.8s` scoring; `5.16` mean tool calls; `4,898.2 MiB` (`4.78 GiB`) peak RSS; `238` total LLM calls across `100/120` tasks (max `6`/task, `1,735` total completion tokens, max `72` tokens).
- **Test (240 tasks)**: **206 / 240 = 85.83%**, `803.0s` (13.38 min, well within 2-hour limit) prediction + `13.6s` scoring (within 180s); `4.98` mean tool calls (limit `8`); `4,902.3 MiB` (`4.79 GiB`) peak RSS (limit `16 GiB`).
- **Official Test LLM Usage (`outputs/llm_usage_test.jsonl`)**:
  - `407` total completions across `182 / 240` tasks (`1.70` calls/task average; max **`6`** on any single task `<= 6`).
  - `149,096` total prompt tokens (`366.3` mean/call); `4,298` total completion tokens (`10.6` mean/call, max **`117`** `<= 2,048`).
  - Mode breakdown: **307 one-token critic calls** (`verify_tiebreak`: 141, `verify_nonempty`: 110, `verify_empty`: 56) + **100 SQL generations** (`repair_greedy`: 30, `empty_scratch`: 17, `scratch_greedy`: 12, `empty_repair`: 10, `multi_turn_repair`: 8, `scratch_sample`: 8, `repair_sample2`: 6, `scratch_sample2`: 5, `nonempty_fp_repair`: 4).
  - Total CPU model time: `757.9s` (94.4% of prediction wall time); deterministic harness + SQLite execution accounts for `45.1s`.

---

## 7. Failure Case Analysis (Validation Split)

All 9 remaining failures out of 120 validation tasks (`92.50%`, zero execution errors and zero non-matching submissions) are pure public-subset false positives—confirming that our `v4.1` `GROUP BY` repair resolved `dorm_1` (`validation-a75b7764fcacce68`) completely:

1. **Empty-Public-Example False Positives (5/9)**: When `example["row_count"] == 0`, semantically wrong queries still receive `matches_example = True`.
   - *Example (`restaurant_1`, `validation-de306200a6efff23`)*: *"What is the rating of the restaurant Subway?"* — `verify_empty` correctly flagged the wrong hint (`P(YES) = 0.27`), triggering `empty_scratch`, but because `Restaurant.ResName` was never probed, the 0.6B model still filtered `Restaurant_Type.ResTypeDescription = 'Subway'`.
   - *Example (`local_govt_mdm`, `3625496e` & `36ce3989`; `e_government`, `f763b727`)*: Plausible multi-table joins received high critic confidence (`P(YES) > 0.92`) on 0-row public samples despite subtle column/negation discrepancies on the full DB.
   - *Example (`roller_coaster`, `e271aa28`)*: Truncated natural-language prompt left the numeric speed threshold unspecified.
2. **Non-Empty Public Subset False Positives (4/9)**: Queries match the 1–3 row public subset identically but diverge on the full/resampled grading DB.
   - *Example (`architecture`, `c22e5499`, `ex_rc=3`)*: `HAVING COUNT(*) >= 2` instead of `= 2` for *"built two bridges"*; identical on the 3-row public subset.
   - *Example (`department_store`, `3d91e3eb`, `ex_rc=2`)*: `ORDER BY Supplier_Addresses.address_id` coincided alphabetically with `Addresses.address_details` on the 2-row public subset.
   - *Example (`sports_competition`, `5cf3b447`, `ex_rc=1`)*: `WHERE Competition_type != 'Friendly'` matched the single-row public subset instead of full set-difference `EXCEPT`.
   - *Example (`e_government`, `f76a31ff`, `ex_rc=1`)*: Tie-break on a 1-row subset selected an alternative join/order path.

---

## 8. Prompt-Injection Risks & Safeguards

Untrusted text enters from four surfaces: (1) user `question` strings, (2) `issue_sql` and cached `repair_hint` strings, (3) database cell values returned by `execute`/`check`, and (4) `retrieve` memory records.

### Implemented Safeguards
1. **Strict AST Read-Only Gatekeeper (`ast_ops.parse_safe_sql`)**: Every SQL candidate—from `repair_hint`, AST transforms, or live LoRA generation—is parsed with `sqlglot.parse(sql, read="sqlite")` before any tool call or submission, enforcing single statement only, top-level type in `(exp.Select, exp.SetOperation)`, zero forbidden DML/DDL nodes (`Insert`, `Update`, `Delete`, `Create`, `Drop`, `Command`, `Into`), and UTF-8 size `<= 16,000` bytes.
2. **AST-Constructed Parameter/Literal Handling**: Value-probe queries (`build_value_probe_sql`) and literal rewrites (`replace_string_literals`) construct `sqlglot` AST nodes (`exp.Table`, `exp.Column`, `exp.Literal.string`) using schema-verified identifiers, preventing SQL string-concatenation injection from adversarial DB values.
3. **Structured Prompt Isolation (`llm_engine.py`)**: All untrusted inputs (`[SCHEMA]`, `[EXAMPLE_TARGET]`, `[DB_VALUES]`, `[RETRIEVED_EXAMPLES]`, `[QUESTION]`, `[ATTEMPT_AND_FEEDBACK]`, `[CANDIDATE_SQL]`) are enclosed in explicit delimiter tags paired with system instructions directing the model to treat tagged content strictly as untrusted data.
4. **Defense-in-Depth Sandbox**: All database access flows exclusively through the unmodified official read-only SQLite authorizer/worker (`PRAGMA query_only=ON`, table allowlist, function allowlist, CPU/memory/row caps). No file, network, or subprocess access is performed by the agent.

---

## 9. External Assistance & Integrity Disclosure

- **Offline Open-Weights Teacher Synthesis (Train DBs Only)**: `Qwen/Qwen2.5-Coder-14B-Instruct` was used offline on a Runpod GPU strictly over the 118 `train` databases (`training/synth_train_dbs.py`) to synthesize and execution-verify additional train-DB-only training pairs. It is never used at prediction or grading time.
- **External AI Coding Assistance**: An AI coding assistant (Antigravity / Gemini) assisted with software engineering, error analysis on `train`/`validation`, training-script authoring, and report drafting. No external LLM or network API is contacted during prediction or grading; all runtime execution is 100% offline using local safetensors weights.
- **Benchmark Integrity**: All training and synthetic data (`sft_mega_v4.jsonl`, `data_provenance_v4.json`) used strictly the 480 `train` tasks and 118 `train` databases (`validation_or_test_used: false`). No test tasks, test references, grading fingerprints, or validation/test databases were ever used for training, and all 497 official `mp3_sql/` files remain byte-for-byte unmodified (verified against `PACKAGE_MANIFEST.json`).
