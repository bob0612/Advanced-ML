"""Generate execution-verified synthetic Spider-style SQL tasks STRICTLY from the 118 train databases
using Qwen/Qwen2.5-Coder-14B-Instruct as an offline training-data teacher.

Strict DASE7506 MP3 compliance:
  - Reads ONLY train.jsonl, train_references.json, and databases belonging to train schemas.
  - Explicitly asserts every db_id is in train_db_ids and disjoint from validation/test.
  - All generated queries are executed and verified against the train databases.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import random
import re
import sqlite3
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "submission"))

from mp3_sql.common import load_bank, result_fingerprint
from mp3_sql.sqlite_tool import execute_sql
from sql_repair.ast_ops import parse_safe_sql
from sql_repair.llm_engine import format_schema


TEACHER_REPO = "Qwen/Qwen2.5-Coder-14B-Instruct"

GEN_SYSTEM = (
    "You are an expert Spider SQLite dataset author. Given a SQLite database schema and sample rows, "
    "write diverse, natural English questions paired with exact, idiomatic Spider SQLite SELECT queries. "
    "Return ONLY a valid JSON array of objects, each with keys: \"question\" and \"sql\"."
)


def sample_db_preview(db_path, schema_list, max_tables=10):
    """Read up to 3 sample rows per table from a TRAIN database for grounded question synthesis."""
    lines = []
    try:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        for tbl in schema_list[:max_tables]:
            tname = tbl["name"]
            try:
                cur = conn.execute(f'SELECT * FROM "{tname}" LIMIT 3')
                cols = [d[0] for d in cur.description]
                rows = cur.fetchall()
                if rows:
                    short_rows = [[str(v)[:35] if v is not None else None for v in r] for r in rows]
                    lines.append(f"{tname}({', '.join(cols)}): {json.dumps(short_rows, ensure_ascii=False)}")
            except Exception:
                continue
        conn.close()
    except Exception:
        pass
    return "\n".join(lines)


def build_synth_prompt(db_id, schema_list, preview_text, batch_idx):
    if batch_idx == 0:
        focus = (
            "Generate 12 diverse Spider-style (question, sql) pairs focusing on:\n"
            "1. Multi-table FK JOINs with exact string/numeric WHERE filters using real values from the sample rows\n"
            "2. GROUP BY + HAVING COUNT(*) >= 2 or = 1 or > N\n"
            "3. Top-1 / Top-3 aggregations: GROUP BY ... ORDER BY COUNT(*) DESC LIMIT 1 (or SUM/AVG)\n"
            "4. Multi-column SELECT projections with natural order (e.g. count(*), col; avg(col), name; max(col), min(col))\n"
            "5. Avoid unnecessary SELECT DISTINCT unless the question explicitly asks for distinct/different/unique values.\n"
        )
    else:
        focus = (
            "Generate 12 challenging Spider-style (question, sql) pairs focusing on:\n"
            "1. Negation / anti-joins using EXCEPT or NOT IN (e.g. 'never', 'do not have', 'not in')\n"
            "2. INTERSECT or compound conditions ('both X and Y')\n"
            "3. Scalar subqueries: WHERE col > (SELECT AVG(col) FROM ...), WHERE col = (SELECT MAX(col) FROM ...)\n"
            "4. Filtered aggregations (e.g. count per group where condition holds, or sum/avg after join)\n"
            "5. Ordering results alphabetically or numerically by a joined table's text/numeric column (ORDER BY ... ASC/DESC).\n"
        )
    return (
        f"Database: {db_id}\n\n"
        f"[SCHEMA]\n{format_schema(schema_list)}\n[/SCHEMA]\n\n"
        f"[SAMPLE_ROWS]\n{preview_text[:2200]}\n[/SAMPLE_ROWS]\n\n"
        f"{focus}\n"
        "Rules:\n"
        "- Every SQL MUST be a single valid SQLite SELECT/WITH/UNION/INTERSECT/EXCEPT query.\n"
        "- Use ONLY tables and columns from [SCHEMA] and realistic literal values from [SAMPLE_ROWS].\n"
        "- Output ONLY a JSON array: [{\"question\": \"...\", \"sql\": \"...\"}, ...]."
    )


def parse_json_array(text):
    if not text:
        return []
    m = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if not m:
        return []
    try:
        data = json.loads(m.group(0))
        if isinstance(data, list):
            out = []
            for item in data:
                if isinstance(item, dict) and isinstance(item.get("question"), str) and isinstance(item.get("sql"), str):
                    q = item["question"].strip()
                    s = item["sql"].strip().rstrip(";")
                    if len(q) >= 10 and parse_safe_sql(s) is not None:
                        out.append({"question": q, "sql": s})
            return out
    except Exception:
        pass
    return []


def has_top_level_order_by(sql):
    ast = parse_safe_sql(sql)
    if ast is None:
        return False
    return bool(ast.args.get("order"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher-model", type=str, default=TEACHER_REPO)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "training" / "synth_train_tasks.jsonl")
    parser.add_argument("--max-dbs", type=int, default=118)
    args = parser.parse_args()

    t0 = time.time()
    train_rows, manifest, folder = load_bank("train")
    val_rows, _, _ = load_bank("validation")
    test_rows, _, _ = load_bank("test")

    train_dbs = sorted({r["db_id"] for r in train_rows})
    val_dbs = {r["db_id"] for r in val_rows}
    test_dbs = {r["db_id"] for r in test_rows}
    assert not (set(train_dbs) & val_dbs) and not (set(train_dbs) & test_dbs), "DB split leakage!"

    train_refs = json.loads((folder / "train_references.json").read_text())
    # Map each train db_id to its 3 grading DB paths (public, original, resampled)
    db_cases = {}
    for r in train_rows:
        db_id = r["db_id"]
        if db_id not in db_cases:
            db_cases[db_id] = [folder / c["path"] for c in train_refs["tasks"][r["id"]]]

    train_dbs = train_dbs[:args.max_dbs]
    print(f"Synthesizing verified SQL tasks across {len(train_dbs)} train-only databases using {args.teacher_model}...")

    tokenizer = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=False)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )
    model.eval()

    # Build prompts (2 focused batches per train DB = 236 prompts)
    jobs = []
    for db_id in train_dbs:
        meta = manifest["databases"][db_id]
        schema_list = meta["schema"]
        full_db_path = db_cases[db_id][1] if len(db_cases[db_id]) > 1 else (folder / meta["public_path"])
        preview = sample_db_preview(full_db_path, schema_list)
        for b_idx in (0, 1):
            user_msg = build_synth_prompt(db_id, schema_list, preview, b_idx)
            msgs = [
                {"role": "system", "content": GEN_SYSTEM},
                {"role": "user", "content": user_msg},
            ]
            prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            jobs.append((db_id, b_idx, prompt_text))

    raw_candidates = []
    for start in range(0, len(jobs), args.batch_size):
        chunk = jobs[start:start + args.batch_size]
        texts = [x[2] for x in chunk]
        enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=2560).to(model.device)
        in_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            out_ids = model.generate(
                **enc,
                max_new_tokens=1400,
                do_sample=True,
                temperature=0.65,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for i, (db_id, b_idx, _) in enumerate(chunk):
            gen = tokenizer.decode(out_ids[i][in_len:], skip_special_tokens=True)
            parsed = parse_json_array(gen)
            for item in parsed:
                raw_candidates.append((db_id, item["question"], item["sql"]))
        if (start // args.batch_size) % 5 == 0 or start + args.batch_size >= len(jobs):
            print(f"Batch {start + len(chunk)}/{len(jobs)} | raw_candidates={len(raw_candidates)} | {time.time()-t0:.1f}s", flush=True)

    # Free teacher GPU memory immediately
    del model
    torch.cuda.empty_cache()

    # Execution-verify every synthetic candidate on the train public DB + train full DB!
    existing_qs = {r["question"].strip().lower() for r in train_rows}

    def verify_one(item):
        db_id, question, sql = item
        if question.lower() in existing_qs:
            return None
        meta = manifest["databases"][db_id]
        tables = [t["name"] for t in meta["schema"]]
        pub_path = folder / meta["public_path"]
        case_paths = db_cases[db_id]
        full_path = case_paths[1] if len(case_paths) > 1 else pub_path

        res_pub = execute_sql(pub_path, sql, tables)
        if not res_pub["ok"] or len(res_pub["rows"]) > 500:
            return None
        res_full = execute_sql(full_path, sql, tables)
        if not res_full["ok"] or len(res_full["rows"]) == 0 or len(res_full["rows"]) > 2000:
            return None
        # Reject degenerate all-null or single-zero-count-on-full-db queries
        if len(res_full["rows"]) == 1 and res_full["rows"][0] in ([0], [None]):
            return None

        ordered = has_top_level_order_by(sql)
        # Compute fingerprints on all 3 train DB instances
        fps = []
        for cp in case_paths:
            rc = execute_sql(cp, sql, tables)
            if not rc["ok"]:
                return None
            fps.append(result_fingerprint(rc, ordered))

        tid = "synth-" + hashlib.sha256(f"{db_id}|{question}|{sql}".encode()).hexdigest()[:16]
        return {
            "id": tid,
            "db_id": db_id,
            "question": question,
            "gold_sql": sql,
            "ordered": ordered,
            "example": {
                "columns": res_pub["columns"],
                "rows": res_pub["rows"][:8],
                "row_count": len(res_pub["rows"]),
                "truncated": len(res_pub["rows"]) > 8,
            },
            "all3_fingerprints": fps,
        }

    with ThreadPoolExecutor(max_workers=8) as pool:
        verified = [x for x in pool.map(verify_one, raw_candidates) if x is not None]

    # Deduplicate by (db_id, canonical_sql)
    dedup = []
    seen = set()
    for item in verified:
        key = (item["db_id"], re.sub(r"\s+", " ", item["gold_sql"].lower().strip()))
        if key not in seen:
            seen.add(key)
            dedup.append(item)

    empty_cnt = sum(1 for x in dedup if x["example"]["row_count"] == 0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in dedup),
        encoding="utf-8",
    )
    print(f"DONE! Verified {len(dedup)} unique synthetic train-DB tasks ({empty_cnt} with empty public subset) in {time.time()-t0:.1f}s -> {args.output}")


if __name__ == "__main__":
    main()
