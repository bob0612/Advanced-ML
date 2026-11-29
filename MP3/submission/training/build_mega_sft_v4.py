"""Build Mega Multi-Task SFT v4 dataset strictly from the train split (480 original train tasks
+ verified synthetic tasks generated strictly on the 118 train databases).

Trains ONE unified Qwen/Qwen3-0.6B LoRA adapter on 3 synergistic skills:
  1. Clean from-scratch Spider SQLite generation
  2. Execution-feedback SQL repair (real drafts, real hints, and realistic AST bugs)
  3. VERIFY_SQL semantic critic (YES / NO) distinguishing 3-DB-correct SQL from public-subset false positives!
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import random
import re
from pathlib import Path

from sqlglot import exp

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "submission"))

from mp3_sql.common import load_bank, read_jsonl, result_fingerprint
from mp3_sql.environment import Tools
from mp3_sql.sqlite_tool import execute_sql
from sql_repair.ast_ops import (
    extract_string_predicates,
    parse_safe_sql,
    toggle_distinct,
    to_sql,
)
from sql_repair.llm_engine import (
    SYSTEM_PROMPT,
    VERIFY_SYSTEM_PROMPT,
    build_user_prompt,
    build_verify_prompt,
)
from sql_repair.schema_graph import SchemaGraph
from sql_repair.value_probe import build_value_probe_sql


def make_sql_record(task_id, view, user_prompt, gold_sql):
    return {
        "task_id": task_id,
        "view": view,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": f"```sql\n{gold_sql.strip()}\n```"},
        ],
    }


def make_verify_record(task_id, view, user_prompt, label_yes):
    return {
        "task_id": task_id,
        "view": view,
        "messages": [
            {"role": "system", "content": VERIFY_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": "YES" if label_yes else "NO"},
        ],
    }


def generate_realistic_corruptions(gold_sql, rng):
    """Generate realistic buggy SQL mutations for repair SFT and hard-negative critic training."""
    ast = parse_safe_sql(gold_sql)
    if ast is None:
        return []
    bugs = []

    if isinstance(ast, exp.Select):
        if ast.args.get("where") is not None:
            # Drop WHERE
            a = copy.deepcopy(ast)
            a.set("where", None)
            s = to_sql(a)
            if s and s != gold_sql:
                bugs.append(("drop_where", s))

            # Flip comparator (> <-> <, = <-> !=, >= <-> >)
            a2 = copy.deepcopy(ast)
            flipped = False
            for node in a2.args["where"].walk():
                if isinstance(node, exp.GT):
                    node.replace(exp.LT(this=copy.deepcopy(node.this), expression=copy.deepcopy(node.expression)))
                    flipped = True
                    break
                elif isinstance(node, exp.LT):
                    node.replace(exp.GT(this=copy.deepcopy(node.this), expression=copy.deepcopy(node.expression)))
                    flipped = True
                    break
                elif isinstance(node, exp.GTE):
                    node.replace(exp.EQ(this=copy.deepcopy(node.this), expression=copy.deepcopy(node.expression)))
                    flipped = True
                    break
                elif isinstance(node, exp.EQ) and isinstance(node.expression, exp.Literal) and node.expression.is_number:
                    node.replace(exp.GTE(this=copy.deepcopy(node.this), expression=copy.deepcopy(node.expression)))
                    flipped = True
                    break
            if flipped:
                s2 = to_sql(a2)
                if s2 and s2 != gold_sql:
                    bugs.append(("flip_cmp", s2))

        # Flip HAVING (= <-> >=, > <-> >=)
        having = ast.args.get("having")
        if having is not None:
            a = copy.deepcopy(ast)
            changed = False
            for node in a.args["having"].walk():
                if isinstance(node, exp.EQ):
                    node.replace(exp.GTE(this=copy.deepcopy(node.this), expression=copy.deepcopy(node.expression)))
                    changed = True
                    break
                elif isinstance(node, exp.GTE):
                    node.replace(exp.EQ(this=copy.deepcopy(node.this), expression=copy.deepcopy(node.expression)))
                    changed = True
                    break
            if changed:
                s = to_sql(a)
                if s and s != gold_sql:
                    bugs.append(("flip_having", s))

        # Flip DISTINCT
        has_d = bool(ast.args.get("distinct"))
        d_sql = toggle_distinct(gold_sql, add=not has_d)
        if d_sql and d_sql != gold_sql:
            bugs.append(("flip_distinct", d_sql))

        # Drop GROUP BY
        if ast.args.get("group") is not None:
            a = copy.deepcopy(ast)
            a.set("group", None)
            a.set("having", None)
            s = to_sql(a)
            if s and s != gold_sql:
                bugs.append(("drop_group", s))

        # Flip ORDER BY direction
        order = ast.args.get("order")
        if order and order.expressions:
            a = copy.deepcopy(ast)
            o0 = a.args["order"].expressions[0]
            if isinstance(o0, exp.Ordered):
                o0.set("desc", not bool(o0.args.get("desc")))
                s = to_sql(a)
                if s and s != gold_sql:
                    bugs.append(("flip_order", s))

        # Swap 2 SELECT columns
        if len(ast.expressions) >= 2:
            a = copy.deepcopy(ast)
            ex = list(a.expressions)
            ex[0], ex[1] = ex[1], ex[0]
            a.set("expressions", ex)
            s = to_sql(a)
            if s and s != gold_sql:
                bugs.append(("swap_cols", s))

    elif isinstance(ast, exp.Except):
        s = to_sql(ast.this)
        if s and s != gold_sql:
            bugs.append(("drop_except", s))

    rng.shuffle(bugs)
    return bugs


def eval_all3_train(sql, ordered, case_specs, case_root, tables):
    """Evaluate a SQL on all 3 train DB instances. Returns (pub_ok, pub_match, all3_pass, pub_fb)."""
    pub_fb = None
    all_ok = True
    for idx, c in enumerate(case_specs):
        res = execute_sql(case_root / c["path"], sql, tables)
        matched = bool(res["ok"] and result_fingerprint(res, ordered) == c["expected"])
        if idx == 0:
            pub_fb = {
                "ok": res["ok"],
                "columns": res["columns"],
                "rows": res["rows"][:8],
                "row_count": len(res["rows"]),
                "truncated": len(res["rows"]) > 8,
                "error": res["error"],
                "matches_example": matched,
            }
        if not matched:
            all_ok = False
    return pub_fb["ok"], pub_fb["matches_example"], all_ok, pub_fb


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--synth", type=Path, default=REPO_ROOT / "training" / "synth_train_tasks.jsonl")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "training" / "sft_mega_v4.jsonl")
    args = parser.parse_args()

    rng = random.Random(75064)
    train_rows, manifest, folder = load_bank("train")
    tools = Tools(folder, manifest)
    gold_map = {item["id"]: item["gold_sql"] for item in read_jsonl(folder / "train_memory.jsonl")}
    train_refs = json.loads((folder / "train_references.json").read_text())

    train_dbs = {r["db_id"] for r in train_rows}
    db_cases = {}
    for r in train_rows:
        if r["db_id"] not in db_cases:
            db_cases[r["db_id"]] = [folder / c["path"] for c in train_refs["tasks"][r["id"]]]

    # 1. Process all 480 original train tasks (high weight: core distribution!)
    def process_orig(row):
        lrng = random.Random(hash(row["id"]) & 0xFFFFFFFF)
        tid = row["id"]
        db_id = row["db_id"]
        gold = gold_map[tid]
        schema_list = tools.schema(row)
        sg = SchemaGraph(schema_list)
        tables = [t["name"] for t in schema_list]
        retrieved = tools.retrieve(row, row["question"])
        hints = tools.repair_hint(row)
        h0 = hints[0] if hints else row["issue_sql"]
        ex = row["example"]
        ordered = row["ordered"]
        is_empty = ex.get("row_count", 0) == 0
        case_specs = train_refs["tasks"][tid]

        # Probe up to 3 string columns from train public DB
        probe_cols = []
        seen_pc = set()
        for src_sql in (h0, row["issue_sql"], gold):
            for tc, cc, _, _ in extract_string_predicates(src_sql, sg):
                if (tc, cc) not in seen_pc:
                    seen_pc.add((tc, cc))
                    probe_cols.append((tc, cc))
        db_vals = {}
        for tc, cc in probe_cols[:3]:
            psql = build_value_probe_sql(tc, cc, limit=15)
            pfb = tools.query(row, psql, check=False)
            if pfb.get("ok") and pfb.get("rows"):
                db_vals[(tc, cc)] = [r[0] for r in pfb["rows"] if r]

        recs = []

        # A. From-scratch SQL generation (x2 on empty or failed-hint tasks!)
        p_scratch = build_user_prompt(row["question"], schema_list, ex, ordered, db_vals=db_vals, retrieved=retrieved, attempt=None)
        recs.append(make_sql_record(tid, "orig_from_scratch", p_scratch, gold))

        # B. Draft repair + Critic training on draft
        _, d_pub, d_all3, d_fb = eval_all3_train(row["issue_sql"], ordered, case_specs, folder, tables)
        p_draft = build_user_prompt(row["question"], schema_list, ex, ordered, db_vals=db_vals, retrieved=retrieved, attempt=(row["issue_sql"], d_fb))
        recs.append(make_sql_record(tid, "orig_draft_repair", p_draft, gold))

        # C. Hint repair + Critic training on hints
        _, h_pub, h_all3, h_fb = eval_all3_train(h0, ordered, case_specs, folder, tables)
        p_hint = build_user_prompt(row["question"], schema_list, ex, ordered, db_vals=db_vals, retrieved=retrieved, attempt=(h0, h_fb))
        recs.append(make_sql_record(tid, "orig_hint_repair", p_hint, gold))
        if not h_all3:
            # Oversample hard tasks where Qwen3-8B's hint failed!
            recs.append(make_sql_record(tid, "orig_hint_repair_hard_os", p_hint, gold))
            recs.append(make_sql_record(tid, "orig_from_scratch_hard_os", p_scratch, gold))
        elif is_empty:
            recs.append(make_sql_record(tid, "orig_from_scratch_empty_os", p_scratch, gold))

        # D. VERIFY_SQL Critic examples (Positive = gold + passing hints; Negative = REAL false positives!)
        v_gold = build_verify_prompt(row["question"], schema_list, ex, ordered, gold, db_vals=db_vals)
        recs.append(make_verify_record(tid, "verify_orig_gold_yes", v_gold, True))
        if h_all3 and h0.strip().lower() != gold.strip().lower():
            v_h_yes = build_verify_prompt(row["question"], schema_list, ex, ordered, h0, db_vals=db_vals)
            recs.append(make_verify_record(tid, "verify_orig_hint_yes", v_h_yes, True))

        # Hard false-positive negatives from real draft & hints!
        neg_added = 0
        if not h_all3 and h_fb["ok"]:
            v_h_no = build_verify_prompt(row["question"], schema_list, ex, ordered, h0, db_vals=db_vals)
            recs.append(make_verify_record(tid, "verify_orig_hint_fp_no" if h_pub else "verify_orig_hint_no", v_h_no, False))
            neg_added += 1
            if h_pub:
                # Extra weight for true public-subset false positives!
                recs.append(make_verify_record(tid, "verify_orig_hint_fp_no_os", v_h_no, False))
        if not d_all3 and d_fb["ok"] and row["issue_sql"].strip() != h0.strip():
            v_d_no = build_verify_prompt(row["question"], schema_list, ex, ordered, row["issue_sql"], db_vals=db_vals)
            recs.append(make_verify_record(tid, "verify_orig_draft_fp_no" if d_pub else "verify_orig_draft_no", v_d_no, False))
            neg_added += 1

        # Add 1 synthetic bug negative for critic + repair if needed
        for bname, bsql in generate_realistic_corruptions(gold, lrng)[:2]:
            b_ok, b_pub, b_all3, b_fb = eval_all3_train(bsql, ordered, case_specs, folder, tables)
            if not b_all3 and b_ok:
                if neg_added < 2:
                    v_b_no = build_verify_prompt(row["question"], schema_list, ex, ordered, bsql, db_vals=db_vals)
                    recs.append(make_verify_record(tid, f"verify_syn_{bname}_no", v_b_no, False))
                    neg_added += 1
                if not b_pub or is_empty:
                    p_b = build_user_prompt(row["question"], schema_list, ex, ordered, db_vals=db_vals, retrieved=retrieved[:1], attempt=(bsql, b_fb))
                    recs.append(make_sql_record(tid, f"orig_syn_{bname}_repair", p_b, gold))
                    break

        return recs

    with ThreadPoolExecutor(max_workers=8) as pool:
        orig_nested = list(pool.map(process_orig, train_rows))
    all_recs = [r for sub in orig_nested for r in sub]
    print(f"Original 480 train tasks -> {len(all_recs)} multi-task SFT examples")

    # 2. Process synthetic train-DB tasks (if generated!)
    synth_count = 0
    if args.synth.is_file():
        synth_rows = read_jsonl(args.synth)
        print(f"Processing {len(synth_rows)} verified synthetic train-DB tasks...")

        def process_synth(srow):
            lrng = random.Random(hash(srow["id"]) & 0xFFFFFFFF)
            tid = srow["id"]
            db_id = srow["db_id"]
            assert db_id in train_dbs, f"Leakage detected: {db_id} not in train_dbs!"
            gold = srow["gold_sql"]
            meta = manifest["databases"][db_id]
            schema_list = meta["schema"]
            sg = SchemaGraph(schema_list)
            tables = [t["name"] for t in schema_list]
            ex = srow["example"]
            ordered = srow["ordered"]
            case_paths = db_cases[db_id]
            fps = srow["all3_fingerprints"]

            # Probe up to 2 string columns on train public DB
            db_vals = {}
            pub_path = folder / meta["public_path"]
            for tc, cc, _, _ in extract_string_predicates(gold, sg)[:2]:
                psql = build_value_probe_sql(tc, cc, limit=15)
                pfb = execute_sql(pub_path, psql, tables)
                if pfb["ok"] and pfb["rows"]:
                    db_vals[(tc, cc)] = [r[0] for r in pfb["rows"] if r]

            recs = []
            # A. From-scratch generation
            p_sc = build_user_prompt(srow["question"], schema_list, ex, ordered, db_vals=db_vals, retrieved=None, attempt=None)
            recs.append(make_sql_record(tid, "synth_from_scratch", p_sc, gold))

            # B. Synthetic bug repair + VERIFY_SQL YES/NO pair
            bugs = generate_realistic_corruptions(gold, lrng)
            added_repair = False
            added_neg_v = False
            for bname, bsql in bugs[:3]:
                res_pub = execute_sql(pub_path, bsql, tables)
                b_pub = bool(res_pub["ok"] and result_fingerprint(res_pub, ordered) == fps[0])
                # Check full DB (index 1)
                b_all3 = b_pub
                if b_pub and len(case_paths) > 1:
                    res_full = execute_sql(case_paths[1], bsql, tables)
                    if not (res_full["ok"] and result_fingerprint(res_full, ordered) == fps[1]):
                        b_all3 = False
                if not b_all3:
                    b_fb = {
                        "ok": res_pub["ok"],
                        "columns": res_pub["columns"],
                        "rows": res_pub["rows"][:8],
                        "row_count": len(res_pub["rows"]),
                        "truncated": len(res_pub["rows"]) > 8,
                        "error": res_pub["error"],
                        "matches_example": b_pub,
                    }
                    if not added_repair:
                        p_rep = build_user_prompt(srow["question"], schema_list, ex, ordered, db_vals=db_vals, retrieved=None, attempt=(bsql, b_fb))
                        recs.append(make_sql_record(tid, f"synth_repair_{bname}", p_rep, gold))
                        added_repair = True
                    if not added_neg_v and res_pub["ok"] and (b_pub or lrng.random() < 0.35):
                        v_yes = build_verify_prompt(srow["question"], schema_list, ex, ordered, gold, db_vals=db_vals)
                        v_no = build_verify_prompt(srow["question"], schema_list, ex, ordered, bsql, db_vals=db_vals)
                        recs.append(make_verify_record(tid, "verify_synth_yes", v_yes, True))
                        recs.append(make_verify_record(tid, "verify_synth_fp_no" if b_pub else "verify_synth_no", v_no, False))
                        added_neg_v = True
                if added_repair and added_neg_v:
                    break

            return recs

        with ThreadPoolExecutor(max_workers=8) as pool:
            synth_nested = list(pool.map(process_synth, synth_rows))
        synth_recs = [r for sub in synth_nested for r in sub]
        synth_count = len(synth_rows)
        all_recs.extend(synth_recs)
        print(f"Synthetic {synth_count} train-DB tasks -> {len(synth_recs)} additional SFT examples")

    rng.shuffle(all_recs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_recs),
        encoding="utf-8",
    )

    vc = Counter(r["view"] for r in all_recs)
    verify_yes = sum(1 for r in all_recs if r["view"].startswith("verify_") and r["messages"][-1]["content"] == "YES")
    verify_no = sum(1 for r in all_recs if r["view"].startswith("verify_") and r["messages"][-1]["content"] == "NO")
    prov = {
        "source_split": "train_only",
        "orig_train_tasks": len(train_rows),
        "synth_train_db_tasks": synth_count,
        "train_databases_only": len(train_dbs),
        "total_sft_examples": len(all_recs),
        "verify_yes": verify_yes,
        "verify_no": verify_no,
        "view_counts": dict(vc),
        "sft_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "validation_or_test_used": False,
    }
    (args.output.parent / "data_provenance_v4.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(prov, indent=2))


if __name__ == "__main__":
    main()
