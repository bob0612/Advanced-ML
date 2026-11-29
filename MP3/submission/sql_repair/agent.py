"""State-dependent Perceive-Plan-Act SQL Repair Agent (v3.0 Hybrid CPU + Qwen3-0.6B LoRA)."""
from collections import Counter
import os
import re

from sql_repair.ast_ops import (
    align_select_columns,
    column_alignment_score,
    convert_left_to_inner_join,
    convert_neq_join_to_except,
    extract_string_predicates,
    fix_schema_errors,
    has_distinct_in_top_select,
    inspect_structural_health,
    parse_safe_sql,
    prune_unreferenced_joins,
    replace_string_literals,
    swap_duplicate_select_columns,
    toggle_distinct,
    upgrade_top1_order_to_grouped_sum,
)
from sql_repair.llm_engine import build_user_prompt, build_verify_prompt, get_llm_engine
from sql_repair.schema_graph import SchemaGraph
from sql_repair.scorer import question_asks_distinct, score_candidate
from sql_repair.value_probe import build_value_probe_sql, match_literal_to_db_values


def _canon_key(sql):
    return re.sub(r"\s+", " ", (sql or "").strip())


class SQLRepairAgent:
    """Budget-aware (8 tool calls) Perceive-Plan-Act SQL repair controller.

    Combines:
      1. Deterministic schema/FK graph & SQLGlot AST pre-/post-repair
      2. Dynamic DB value probing via `execute`
      3. Optional targeted live Qwen3-0.6B LoRA repair (<= 6 completions/task)
         invoked ONLY on hard non-matching or empty-example tasks.
    """

    def __init__(self, config=None):
        self.config = dict(config or {})
        if os.environ.get("MP3_USE_LIVE_LLM") is not None:
            self.config["use_live_llm"] = os.environ["MP3_USE_LIVE_LLM"] in ("1", "true", "True")
        self.weights = self.config.get("weights", {})
        self.llm = get_llm_engine(self.config)
        self.max_llm_calls = min(int(self.config.get("max_llm_calls", 6)), 6)
        self.llm_on_empty = bool(self.config.get("llm_on_empty", True))
        self.retrieve_min_remaining = int(self.config.get("retrieve_min_remaining", 4))
        self.use_verify_critic = bool(self.config.get("use_verify_critic", True))
        if os.environ.get("MP3_USE_VERIFY_CRITIC") is not None:
            self.use_verify_critic = os.environ["MP3_USE_VERIFY_CRITIC"] in ("1", "true", "True")
        self.verify_empty_thresh = float(
            os.environ.get("MP3_VERIFY_EMPTY_THRESH", self.config.get("verify_empty_thresh", 0.65))
        )
        self.verify_nonempty_alarm = float(
            os.environ.get("MP3_VERIFY_NONEMPTY_ALARM", self.config.get("verify_nonempty_alarm", 0.25))
        )
        self.llm_calls = 0
        self.llm_modes_done = set()

        self.schema = None
        self.schema_raw = None
        self.hints_raw = None
        self.hint_votes = {}
        self.retrieved = None
        self.retrieve_called = False
        self.candidates = {}
        self.checked_exact = set()
        self.executed_exact = set()
        self.probed_cols = {}
        self.probe_queue = []
        self.pending_checks = []
        self.queued_keys = set()
        self.seed_initialized = False
        self._last_probe_meta = None

    def _record_candidate(self, sql, source, hint_votes=0, fb=None, lora_votes=0):
        if not sql:
            return
        entry = self.candidates.get(sql)
        if entry is None:
            entry = {
                "sql": sql,
                "source": source,
                "hint_votes": hint_votes,
                "lora_votes": lora_votes,
                "fb": fb,
                "verified_literals": 0,
                "unverified_literals": 0,
            }
            self.candidates[sql] = entry
        else:
            if fb is not None:
                entry["fb"] = fb
            if hint_votes > entry["hint_votes"]:
                entry["hint_votes"] = hint_votes
            entry["lora_votes"] = entry.get("lora_votes", 0) + lora_votes

    def _enqueue_check(self, priority, sql, source, hint_votes=0, tag="", lora_votes=0):
        if not sql or sql in self.checked_exact:
            # If a LoRA call agrees with an already-checked candidate, boost its vote!
            if sql in self.candidates and lora_votes > 0:
                self.candidates[sql]["lora_votes"] = self.candidates[sql].get("lora_votes", 0) + lora_votes
            return
        if parse_safe_sql(sql) is None:
            return
        key = _canon_key(sql)
        if key in self.queued_keys:
            for c_sql, c in self.candidates.items():
                if _canon_key(c_sql) == key and lora_votes > 0:
                    c["lora_votes"] = c.get("lora_votes", 0) + lora_votes
            return
        self.queued_keys.add(key)
        self.pending_checks.append((priority, len(self.pending_checks), sql, source, hint_votes, tag, lora_votes))

    def _ingest_history(self, observation):
        for event in observation["history"]:
            tool = event["tool"]
            obs = event.get("observation")
            if tool == "schema" and self.schema is None:
                self.schema_raw = obs
                self.schema = SchemaGraph(obs)
            elif tool == "repair_hint" and self.hints_raw is None:
                self.hints_raw = list(obs or [])
                counts = Counter(_canon_key(h) for h in self.hints_raw)
                for h in self.hints_raw:
                    self.hint_votes[h] = counts[_canon_key(h)]
            elif tool == "retrieve":
                self.retrieve_called = True
                self.retrieved = list(obs or [])
            elif tool == "check":
                sql = event["sql"]
                self.checked_exact.add(sql)
                self.queued_keys.add(_canon_key(sql))
                if sql in self.candidates:
                    self.candidates[sql]["fb"] = obs
                else:
                    src = "draft" if sql == observation["issue_sql"] else "hint"
                    self._record_candidate(sql, src, self.hint_votes.get(sql, 0), obs)
            elif tool == "execute":
                sql = event["sql"]
                self.executed_exact.add(sql)
                if obs and obs.get("ok") and self._last_probe_meta is not None:
                    meta = self._last_probe_meta
                    if meta["probe_sql"] == sql:
                        vals = [r[0] for r in obs.get("rows", []) if r]
                        self.probed_cols[(meta["table"], meta["col"])] = vals
                        self._last_probe_meta = None

    def _update_literal_verification(self, observation=None):
        if not self.probed_cols or self.schema is None:
            return
        question = (observation["task"]["question"] if observation else "") or ""
        q_low = question.lower()
        ex_rc = observation["example"].get("row_count", 0) if observation else 1
        for sql, cand in self.candidates.items():
            preds = extract_string_predicates(sql, self.schema)
            ver, unver = 0, 0
            for tc, cc, lit, op in preds:
                if op == "Like":
                    continue
                vals = self.probed_cols.get((tc, cc))
                if vals is not None:
                    str_vals = {str(v) for v in vals if v is not None}
                    if lit in str_vals:
                        ver += 1
                    else:
                        # On empty public examples (ex_rc == 0), a literal explicitly named in the
                        # question may legitimately be absent from the tiny public DB subset!
                        # Only mark it unverified if a close DB variant exists (e.g. case/stem) OR
                        # the literal is NOT mentioned in the question at all (e.g. '07:00').
                        mode, matched = match_literal_to_db_values(lit, vals, question)
                        lit_in_q = lit.lower() in q_low
                        if ex_rc > 0 or (mode is not None and matched != lit) or (not lit_in_q):
                            unver += 1
            cand["verified_literals"] = ver
            cand["unverified_literals"] = unver

    def _postprocess_llm_sql(self, raw_sql, ex_cols):
        """Safely validate & AST-polish a LoRA-generated SQL before checking."""
        if not raw_sql or parse_safe_sql(raw_sql) is None:
            return None
        work = raw_sql.strip()
        fixes = fix_schema_errors(work, self.schema)
        if fixes:
            work = fixes[-1][1]
        aligned = align_select_columns(work, ex_cols, self.schema)
        if aligned:
            work = aligned
        return work if parse_safe_sql(work) is not None else None

    def _seed_candidates_from_hints(self, observation):
        self.seed_initialized = True
        ex_cols = observation["example"].get("columns", [])
        ex_rc = observation["example"].get("row_count", 0)
        question = observation["task"]["question"]
        asks_dist = question_asks_distinct(question)

        uniq_hints = []
        seen = set()
        for h in (self.hints_raw or []):
            k = _canon_key(h)
            if k not in seen:
                seen.add(k)
                uniq_hints.append((self.hint_votes.get(h, 1), h))
        uniq_hints.sort(key=lambda x: -x[0])

        for rank, (votes, h) in enumerate(uniq_hints):
            base_prio = 100.0 - rank * 4.0 + votes * 1.5

            schema_fixes = fix_schema_errors(h, self.schema)
            work_sql = h
            if schema_fixes:
                fixed_h = schema_fixes[-1][1]
                aligned_fh = align_select_columns(fixed_h, ex_cols, self.schema)
                if aligned_fh:
                    self._enqueue_check(base_prio + 15.0, aligned_fh, "repaired_hint", votes, "pre_schema+align")
                    self._enqueue_check(40.0 - rank * 2.0, fixed_h, "repaired_hint", votes, "pre_schema_fallback")
                else:
                    self._enqueue_check(base_prio + 12.0, fixed_h, "repaired_hint", votes, "pre_schema")
                self._enqueue_check(30.0 - rank * 2.0, h, "hint", votes, "raw_hint_after_schema")
                work_sql = aligned_fh or fixed_h
            else:
                cnt_ok, pos_ratio, _ = column_alignment_score(h, ex_cols)
                aligned_h = align_select_columns(h, ex_cols, self.schema)
                if aligned_h and (not cnt_ok or pos_ratio < 0.99):
                    self._enqueue_check(base_prio + 14.0, aligned_h, "repaired_hint", votes, "pre_align")
                    self._enqueue_check(35.0 - rank * 2.0, h, "hint", votes, "raw_hint_misaligned")
                    work_sql = aligned_h
                else:
                    self._enqueue_check(base_prio + 5.0, h, "hint", votes, "raw_hint")

            health = inspect_structural_health(work_sql, self.schema)
            if health.get("valid") and health["has_distinct"] and not asks_dist and health["total_joins"] == 0:
                nodist = toggle_distinct(work_sql, add=False)
                if nodist:
                    self._enqueue_check(base_prio - 8.0, nodist, "repaired_hint", votes, "drop_unasked_distinct")

            if ex_rc == 0 and health.get("valid") and health["has_left_join"]:
                for tag, lsql in convert_left_to_inner_join(work_sql):
                    if tag == "left_to_inner":
                        self._enqueue_check(base_prio + 3.0, lsql, "repaired_hint", votes, "empty_left_to_inner")

        draft = observation["issue_sql"]
        draft_fb = self.candidates.get(draft, {}).get("fb")
        if draft_fb and not draft_fb.get("matches_example"):
            aligned_d = align_select_columns(draft, ex_cols, self.schema)
            if aligned_d:
                self._enqueue_check(55.0, aligned_d, "repaired_draft", 0, "draft_align")
            for _, fixed_d in fix_schema_errors(draft, self.schema):
                aligned_fd = align_select_columns(fixed_d, ex_cols, self.schema) or fixed_d
                self._enqueue_check(52.0, aligned_fd, "repaired_draft", 0, "draft_schema")

    def _plan_from_feedback(self, observation):
        ex = observation["example"]
        ex_cols = ex.get("columns", [])
        ex_rc = ex.get("row_count", 0)
        ex_rows = ex.get("rows", [])
        question = observation["task"]["question"]
        asks_dist = question_asks_distinct(question)

        checked_cands = [c for c in self.candidates.values() if c.get("fb") is not None]
        if not checked_cands:
            return

        checked_cands.sort(
            key=lambda c: (
                c["source"] in ("lora_repair", "lora_scratch", "hint", "repaired_hint"),
                c["fb"].get("ok", False),
                c["hint_votes"],
            ),
            reverse=True,
        )

        for cand in checked_cands[:3]:
            sql = cand["sql"]
            fb = cand["fb"]
            src = "repaired_hint" if "hint" in cand["source"] else (
                cand["source"] if "lora" in cand["source"] else "repaired_draft"
            )
            votes = cand["hint_votes"]

            if not fb.get("ok"):
                err_msg = (fb.get("error") or {}).get("message", "")
                for _, fixed in fix_schema_errors(sql, self.schema, err_msg):
                    aligned = align_select_columns(fixed, ex_cols, self.schema) or fixed
                    self._enqueue_check(92.0, aligned, src, votes, "err_schema_fix")
                continue

            if fb.get("matches_example"):
                health = inspect_structural_health(sql, self.schema, question=question)
                if health.get("valid"):
                    if health["unreferenced_joins"] > 0:
                        for ps in prune_unreferenced_joins(sql, self.schema, question=question):
                            self._enqueue_check(145.0, ps, src, votes, "fp_prune_unref_join")
                    draft_cand = self.candidates.get(observation["issue_sql"], {})
                    draft_matched_nodist = (
                        bool((draft_cand.get("fb") or {}).get("matches_example"))
                        and not has_distinct_in_top_select(observation["issue_sql"])
                    )
                    if health["has_distinct"] and not asks_dist and (health["total_joins"] == 0 or draft_matched_nodist):
                        nodist = toggle_distinct(sql, add=False)
                        if nodist:
                            self._enqueue_check(130.0, nodist, src, votes, "fp_drop_distinct")
                    if ex_rc == 0:
                        for tc, cc, lit, op in extract_string_predicates(sql, self.schema):
                            if op != "Like" and (tc, cc) not in self.probed_cols:
                                self.probe_queue.append((140.0, tc, cc, lit, sql, src, votes))
                continue

            fb_rows = fb.get("rows", [])
            fb_rc = fb.get("row_count", 0)
            fb_cols = fb.get("columns", [])

            aligned = align_select_columns(sql, ex_cols, self.schema)
            if aligned:
                self._enqueue_check(135.0, aligned, src, votes, "fb_align_cols")

            if ex_rc > 0 and fb_rc == ex_rc and len(fb_cols) == len(ex_cols):
                for sw_sql in swap_duplicate_select_columns(sql, ex_cols):
                    self._enqueue_check(133.0, sw_sql, src, votes, "fb_swap_dup_cols")

            if (fb_rc == 0 and ex_rc > 0) or (ex_rc == 1 and fb_rc == 1 and fb_rows == [[0]] and ex_rows != [[0]]):
                for tc, cc, lit, op in extract_string_predicates(sql, self.schema):
                    if op != "Like" and (tc, cc) not in self.probed_cols:
                        self.probe_queue.append((150.0, tc, cc, lit, sql, src, votes))

            if ex_rc > 0 and fb_rc > ex_rc and len(fb_cols) == len(ex_cols):
                uniq_fb = {tuple(str(x) for x in r) for r in fb_rows}
                if len(uniq_fb) < len(fb_rows) or fb_rc > ex_rc:
                    d_sql = toggle_distinct(sql, add=True)
                    if d_sql:
                        self._enqueue_check(134.0, d_sql, src, votes, "fb_add_distinct")

            if ex_rc > 0 and fb_rc < ex_rc and has_distinct_in_top_select(sql):
                nd_sql = toggle_distinct(sql, add=False)
                if nd_sql:
                    self._enqueue_check(131.0, nd_sql, src, votes, "fb_remove_distinct")

            for ex_sql in convert_neq_join_to_except(sql, self.schema):
                self._enqueue_check(136.0, ex_sql, src, votes, "fb_neq_to_except")

            for pruned in prune_unreferenced_joins(sql, self.schema, question=question):
                self._enqueue_check(125.0, pruned, src, votes, "fb_prune_join")

            for tag, jsql in convert_left_to_inner_join(sql):
                if (tag == "left_to_inner" and fb_rc > ex_rc) or (tag == "inner_to_left" and fb_rc < ex_rc):
                    self._enqueue_check(122.0, jsql, src, votes, f"fb_{tag}")

            if observation.get("ordered") and ex_rc == 1 and fb_rc == 1:
                g_sql = upgrade_top1_order_to_grouped_sum(sql)
                if g_sql:
                    self._enqueue_check(126.0, g_sql, src, votes, "fb_top1_grouped_sum")

        if self.probed_cols:
            for cand in checked_cands[:3]:
                sql = cand["sql"]
                src = "repaired_hint" if "hint" in cand["source"] else "repaired_draft"
                votes = cand["hint_votes"]
                preds = extract_string_predicates(sql, self.schema)
                repl = {}
                like_pats = {}
                for tc, cc, lit, op in preds:
                    if op == "Like":
                        continue
                    vals = self.probed_cols.get((tc, cc))
                    if vals is not None:
                        mode, matched = match_literal_to_db_values(lit, vals, question)
                        if mode == "exact" and matched != lit:
                            repl[lit] = matched
                        elif mode == "like" and matched:
                            like_pats[lit] = matched
                if repl or like_pats:
                    new_sql = replace_string_literals(sql, repl, like_pats)
                    if new_sql:
                        self._enqueue_check(160.0, new_sql, src, votes, "probe_lit_fix")

    def _has_any_public_match(self):
        return any(
            (c.get("fb") or {}).get("matches_example", False)
            for c in self.candidates.values()
        )

    def _has_checked_any_hint(self):
        if not self.seed_initialized:
            return False
        if any(
            c.get("fb") is not None and c["source"] in ("hint", "repaired_hint")
            for c in self.candidates.values()
        ):
            return True
        # CRITICAL: if all hints were identical to the already-checked original draft,
        # they are already checked in self.checked_exact!
        checked_canon = {_canon_key(s) for s in self.checked_exact}
        if self.hints_raw and all(_canon_key(h) in checked_canon for h in self.hints_raw):
            return True
        return False

    def _verify_candidate(self, cand, observation, mode="verify_sql"):
        """Run 1-token calibrated VERIFY_SQL critic on a candidate (if budget allows)."""
        if (
            cand is None
            or self.llm is None
            or not self.use_verify_critic
            or self.llm_calls >= self.max_llm_calls
            or cand.get("verify_p_yes") is not None
        ):
            return cand.get("verify_p_yes") if cand else None
        self.llm_calls += 1
        prompt = build_verify_prompt(
            question=observation["task"]["question"],
            schema_list=self.schema_raw,
            example=observation["example"],
            ordered=observation["ordered"],
            candidate_sql=cand["sql"],
            db_vals=self.probed_cols,
        )
        p_yes = self.llm.score_verify_sql(
            task_id=observation["task"]["id"],
            call_index=self.llm_calls,
            mode=mode,
            user_prompt=prompt,
        )
        cand["verify_p_yes"] = p_yes
        return p_yes

    def _has_high_confidence_match(self, observation):
        ex = observation["example"]
        ex_rc = ex.get("row_count", 0)
        ex_cols = ex.get("columns", [])
        question = observation["task"]["question"]
        asks_dist = question_asks_distinct(question)

        if ex_rc == 0:
            return False

        for item in self.pending_checks:
            if item[2] not in self.checked_exact and item[5] in ("fp_prune_unref_join", "fp_drop_distinct"):
                return False

        # Also check a second distinct raw/pre-aligned hint before early-stopping!
        if observation["remaining"] >= 3:
            for item in self.pending_checks:
                if item[2] not in self.checked_exact and item[5] in ("raw_hint", "pre_align", "pre_schema+align"):
                    return False

        for cand in self.candidates.values():
            fb = cand.get("fb")
            if not fb or not fb.get("matches_example"):
                continue
            if cand["source"] not in ("hint", "repaired_hint", "lora_repair", "lora_scratch"):
                continue
            cnt_ok, pos_ratio, _ = column_alignment_score(cand["sql"], ex_cols)
            health = inspect_structural_health(cand["sql"], self.schema, question=question)
            if not cnt_ok or pos_ratio < 0.8:
                continue
            if not health.get("valid") or health["invalid_joins"] > 0 or health["contradictory_where"]:
                continue
            if health["unreferenced_joins"] > 0:
                continue
            if health["has_distinct"] and not asks_dist and health["total_joins"] == 0:
                continue
            # On small non-empty public subsets (1 <= ex_rc <= 3), run 1-token VERIFY_SQL alarm check!
            if self.use_verify_critic and self.llm is not None and ex_rc <= 3 and "nonempty_fp_repair" not in self.llm_modes_done:
                p_yes = self._verify_candidate(cand, observation, mode="verify_nonempty")
                if p_yes is not None and p_yes < self.verify_nonempty_alarm and observation["remaining"] >= 2:
                    return False
            return True
        return False

    def _maybe_run_lora_step(self, observation):
        """Invoke local Qwen3-0.6B LoRA when needed on hard non-matching or empty-example tasks.
        Returns True if a new check candidate was enqueued.
        """
        if self.llm is None or self.llm_calls >= self.max_llm_calls:
            return False
        if not self._has_checked_any_hint():
            return False

        ex = observation["example"]
        ex_rc = ex.get("row_count", 0)
        ex_cols = ex.get("columns", [])
        ordered = observation["ordered"]
        question = observation["task"]["question"]
        tid = observation["task"]["id"]
        any_match = self._has_any_public_match()

        # Do not call LoRA if non-empty public example already matched cleanly AND passed critic check
        if any_match and ex_rc > 0:
            # Only trigger targeted FP repair if critic raised a strong false-positive alarm!
            checked_m = [c for c in self.candidates.values() if (c.get("fb") or {}).get("matches_example")]
            alarmed = any(
                c.get("verify_p_yes") is not None and c["verify_p_yes"] < self.verify_nonempty_alarm
                for c in checked_m
            )
            if not alarmed or "nonempty_fp_repair" in self.llm_modes_done:
                return False
        if any_match and ex_rc == 0 and not self.llm_on_empty:
            return False

        # Pick best current attempt AND latest LoRA attempt for multi-turn feedback
        checked = [c for c in self.candidates.values() if c.get("fb") is not None]
        checked.sort(
            key=lambda c: score_candidate(c, observation, self.schema, self.weights),
            reverse=True,
        )
        best_cand = checked[0] if checked else None
        lora_checked = [c for c in checked if "lora" in c["source"]]
        latest_lora = lora_checked[-1] if lora_checked else best_cand

        # Choose next LoRA mode (crisp Spider-LoRA non-thinking generation for speed + accuracy)
        mode = None
        temp = 0.0
        max_tok = 220
        attempt_arg = None
        src_label = "lora_repair"

        if not any_match:
            if "repair_greedy" not in self.llm_modes_done and best_cand is not None:
                mode = "repair_greedy"
                attempt_arg = (best_cand["sql"], best_cand["fb"])
                src_label = "lora_repair"
            elif "scratch_greedy" not in self.llm_modes_done:
                mode = "scratch_greedy"
                attempt_arg = None
                src_label = "lora_scratch"
            elif "multi_turn_repair" not in self.llm_modes_done and latest_lora is not None:
                mode = "multi_turn_repair"
                attempt_arg = (latest_lora["sql"], latest_lora["fb"])
                temp = 0.7
                src_label = "lora_repair"
            elif "scratch_sample" not in self.llm_modes_done:
                mode = "scratch_sample"
                attempt_arg = None
                temp = 0.8
                src_label = "lora_scratch"
            elif "repair_sample2" not in self.llm_modes_done and best_cand is not None:
                mode = "repair_sample2"
                attempt_arg = (best_cand["sql"], best_cand["fb"])
                temp = 0.85
                src_label = "lora_repair"
            elif "scratch_sample2" not in self.llm_modes_done:
                mode = "scratch_sample2"
                attempt_arg = None
                temp = 0.9
                src_label = "lora_scratch"
        elif ex_rc > 0:
            # Non-empty FP alarm -> 1 targeted clean repair!
            if "nonempty_fp_repair" not in self.llm_modes_done and best_cand is not None:
                mode = "nonempty_fp_repair"
                attempt_arg = None  # Clean from-scratch avoids anchoring on the alarmed FP!
                src_label = "lora_scratch"
        else:
            # ex_rc == 0 and matched: run 1-token VERIFY_SQL critic first to detect semantic FPs!
            best_health = inspect_structural_health(best_cand["sql"], self.schema, question=question) if best_cand else {}
            cnt_ok, pos_r, _ = column_alignment_score(best_cand["sql"], ex_cols) if best_cand else (False, 0.0, 0.0)
            self._update_literal_verification(observation)
            p_yes = self._verify_candidate(best_cand, observation, mode="verify_empty") if best_cand else 0.0
            critic_flagged = (p_yes is not None and p_yes < self.verify_empty_thresh)
            suspicious_empty = (
                best_cand is None
                or critic_flagged
                or best_cand["source"] == "draft"
                or best_cand.get("unverified_literals", 0) > 0
                or not cnt_ok
                or pos_r < 0.8
                or best_health.get("invalid_joins", 0) > 0
                or best_health.get("unreferenced_joins", 0) > 0
                or best_health.get("contradictory_where", False)
            )
            if suspicious_empty and self.llm_calls < self.max_llm_calls:
                if "empty_scratch" not in self.llm_modes_done:
                    mode = "empty_scratch"
                    attempt_arg = None
                    src_label = "lora_scratch"
                elif "empty_repair" not in self.llm_modes_done and best_cand is not None:
                    mode = "empty_repair"
                    attempt_arg = (best_cand["sql"], best_cand["fb"])
                    src_label = "lora_repair"

        if mode is None:
            return False

        self.llm_modes_done.add(mode)
        self.llm_calls += 1

        prompt = build_user_prompt(
            question=question,
            schema_list=self.schema_raw,
            example=ex,
            ordered=ordered,
            db_vals=self.probed_cols,
            retrieved=self.retrieved,
            attempt=attempt_arg,
        )
        raw_sql = self.llm.generate_sql(
            task_id=tid,
            call_index=self.llm_calls,
            mode=mode,
            user_prompt=prompt,
            max_new_tokens=max_tok,
            temperature=temp,
            use_thinking=False,
        )
        polished = self._postprocess_llm_sql(raw_sql, ex_cols)
        if polished and polished not in self.checked_exact and _canon_key(polished) not in self.queued_keys:
            self._enqueue_check(200.0, polished, src_label, hint_votes=0, tag=f"lora_{mode}", lora_votes=1)
            return True
        # Even if already queued/checked, boost vote if it matches an existing candidate
        if polished:
            self._enqueue_check(200.0, polished, src_label, hint_votes=0, tag=f"lora_{mode}", lora_votes=1)
        return False

    def _best_submission_sql(self, observation):
        self._update_literal_verification(observation)
        if not self.candidates:
            return observation["issue_sql"]
        # If multiple distinct candidates match the public example, use 1-token VERIFY_SQL
        # to semantically rank the top 3 tied candidates (respecting <= 6 LLM calls budget)!
        if self.use_verify_critic and self.llm is not None and self.llm_calls < self.max_llm_calls:
            matching = [c for c in self.candidates.values() if (c.get("fb") or {}).get("matches_example")]
            # Deduplicate by canonical SQL; sort by base score (without verify_p_yes) so all top-3 get verified fairly
            w_no_ver = dict(self.weights)
            w_no_ver["verify_weight_empty"] = 0.0
            w_no_ver["verify_weight_nonempty"] = 0.0
            uniq_m = []
            seen_m = set()
            matching.sort(key=lambda c: score_candidate(c, observation, self.schema, w_no_ver), reverse=True)
            for c in matching:
                k = _canon_key(c["sql"]).lower()
                if k not in seen_m:
                    seen_m.add(k)
                    uniq_m.append(c)
            if len(uniq_m) >= 2:
                for c in uniq_m[:3]:
                    if self.llm_calls < self.max_llm_calls:
                        self._verify_candidate(c, observation, mode="verify_tiebreak")
        scored = []
        for cand in self.candidates.values():
            if cand.get("fb") is None:
                continue
            sc = score_candidate(cand, observation, self.schema, self.weights)
            scored.append((sc, cand["sql"]))
        if not scored:
            return observation["issue_sql"]
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1]

    def act(self, observation):
        self._ingest_history(observation)
        remaining = observation["remaining"]

        if remaining <= 0:
            return {"tool": "submit", "sql": self._best_submission_sql(observation)}

        draft = observation["issue_sql"]
        if draft not in self.checked_exact:
            self._record_candidate(draft, "draft", 0, None)
            return {"tool": "check", "sql": draft}

        if self.schema is None:
            return {"tool": "schema"}

        if self.hints_raw is None:
            return {"tool": "repair_hint"}

        if not self.seed_initialized:
            self._seed_candidates_from_hints(observation)

        self._plan_from_feedback(observation)

        if self._has_high_confidence_match(observation):
            return {"tool": "submit", "sql": self._best_submission_sql(observation)}

        # Check if we should invoke live LoRA (reserving budget for LoRA on hard/empty tasks!)
        ex_rc = observation["example"].get("row_count", 0)
        any_match = self._has_any_public_match()
        has_checked_hint = self._has_checked_any_hint()

        # Check high-priority deterministic probes & repairs first,
        # but once remaining <= 3 (or no high-prio deterministic check >= 130), bring in LoRA!
        best_probe = None
        if remaining >= 2 and self.probe_queue:
            self.probe_queue = [p for p in self.probe_queue if (p[1], p[2]) not in self.probed_cols]
            if self.probe_queue:
                self.probe_queue.sort(key=lambda x: -x[0])
                best_probe = self.probe_queue[0]

        best_check = None
        while self.pending_checks:
            self.pending_checks.sort(key=lambda x: (-x[0], x[1]))
            cand_item = self.pending_checks[0]
            if cand_item[2] in self.checked_exact:
                self.pending_checks.pop(0)
                continue
            best_check = cand_item
            break

        # Check if non-empty FP alarm was raised by critic
        nonempty_alarmed = (
            any_match
            and ex_rc > 0
            and self.use_verify_critic
            and "nonempty_fp_repair" not in self.llm_modes_done
            and any(
                (c.get("fb") or {}).get("matches_example")
                and c.get("verify_p_yes") is not None
                and c["verify_p_yes"] < self.verify_nonempty_alarm
                for c in self.candidates.values()
            )
        )

        # NEVER preempt a high-priority DB value probe or high-priority deterministic repair (>= 130),
        # EXCEPT when not any_match and remaining <= 2 and LoRA hasn't even had 1 generation shot yet!
        starved_no_match = (not any_match and remaining <= 2 and len(self.llm_modes_done) == 0)
        need_lora = (
            self.llm is not None
            and has_checked_hint
            and (best_probe is None or starved_no_match)
            and self.llm_calls < self.max_llm_calls
            and (
                starved_no_match
                or (not any_match and (best_check is None or best_check[0] < 130.0))
                or (any_match and ex_rc == 0 and self.llm_on_empty and (best_check is None or best_check[0] < 130.0))
                or nonempty_alarmed
            )
            and (best_check is None or not best_check[5].startswith("lora_"))
        )

        if need_lora:
            # Fetch retrieved training examples only when sufficient tool budget remains
            if not self.retrieve_called and remaining >= self.retrieve_min_remaining:
                self.retrieve_called = True
                return {"tool": "retrieve", "query": observation["task"]["question"][:500]}
            # Generate until we obtain a genuinely new candidate SQL (up to remaining LLM budget)
            while self.llm_calls < self.max_llm_calls:
                prev_calls = self.llm_calls
                if self._maybe_run_lora_step(observation):
                    break
                if self.llm_calls == prev_calls:
                    break
            # Re-fetch best check (now should be the priority-200 LoRA candidate!)
            best_check = None
            while self.pending_checks:
                self.pending_checks.sort(key=lambda x: (-x[0], x[1]))
                cand_item = self.pending_checks[0]
                if cand_item[2] in self.checked_exact:
                    self.pending_checks.pop(0)
                    continue
                best_check = cand_item
                break

        if best_probe is not None and (best_check is None or best_probe[0] > best_check[0]):
            _, tc, cc, lit, base_sql, src, votes = self.probe_queue.pop(0)
            probe_sql = build_value_probe_sql(tc, cc, limit=25)
            if probe_sql not in self.executed_exact and parse_safe_sql(probe_sql) is not None:
                self._last_probe_meta = {"probe_sql": probe_sql, "table": tc, "col": cc}
                return {"tool": "execute", "sql": probe_sql}

        if best_check is not None:
            _, _, sql, src, votes, _, lora_v = self.pending_checks.pop(0)
            # If we already probed DB values, refresh any stale literal in queued SQL before burning a check call!
            if self.probed_cols and self.schema is not None:
                preds = extract_string_predicates(sql, self.schema)
                repl = {}
                like_pats = {}
                for tc, cc, lit, op in preds:
                    if op == "Like":
                        continue
                    vals = self.probed_cols.get((tc, cc))
                    if vals is not None:
                        mode, matched = match_literal_to_db_values(lit, vals, observation["task"]["question"])
                        if mode == "exact" and matched != lit:
                            repl[lit] = matched
                        elif mode == "like" and matched:
                            like_pats[lit] = matched
                if repl or like_pats:
                    fixed_sql = replace_string_literals(sql, repl, like_pats)
                    if fixed_sql and fixed_sql not in self.checked_exact and parse_safe_sql(fixed_sql) is not None:
                        sql = fixed_sql
                        if src == "hint":
                            src = "repaired_hint"
            self._record_candidate(sql, src, votes, None, lora_votes=lora_v)
            return {"tool": "check", "sql": sql}

        return {"tool": "submit", "sql": self._best_submission_sql(observation)}
