"""Multi-criteria candidate SQL scoring for selecting the best generalizable query."""
import re

from sql_repair.ast_ops import column_alignment_score, inspect_structural_health

DISTINCT_CUES = re.compile(r"\b(distinct|different|unique)\b", re.IGNORECASE)
COUNT_CUES = re.compile(r"\b(how many|number of|count)\b", re.IGNORECASE)


def question_asks_distinct(question):
    return bool(DISTINCT_CUES.search(question or ""))


def score_candidate(cand, observation, schema, weights=None):
    """Score an evaluated candidate dict:
      cand = {
        'sql': str,
        'source': 'draft' | 'hint' | 'repaired_hint' | 'repaired_draft',
        'hint_votes': int,
        'fb': tool check observation dict (or None),
        'verified_literals': int,
        'unverified_literals': int,
      }
    Higher is better.
    """
    w = weights or {}
    sql = cand["sql"]
    fb = cand.get("fb")
    ex = observation["example"]
    ex_cols = ex.get("columns", [])
    ex_rc = ex.get("row_count", 0)
    question = observation["task"]["question"]

    score = 0.0
    health = inspect_structural_health(sql, schema, question=question)
    if not health.get("valid"):
        return -1e6

    # 1. Execution & public example match
    if fb is not None:
        if fb.get("ok"):
            score += w.get("exec_ok", 10.0)
        else:
            return -500.0 - health["invalid_joins"] * 10.0

        if fb.get("matches_example"):
            # Stronger signal when public example is non-empty!
            if ex_rc > 0:
                score += w.get("match_nonempty", 100.0)
            else:
                score += w.get("match_empty", 55.0)
        else:
            # Partial credit when not matching example
            if fb.get("row_count") == ex_rc:
                score += 6.0
            if len(fb.get("columns", [])) == len(ex_cols):
                score += 4.0
            # Check row overlap if non-empty
            if ex_rc > 0 and fb.get("rows") and ex.get("rows"):
                ex_set = {tuple(str(c) for c in r) for r in ex["rows"]}
                fb_set = {tuple(str(c) for c in r) for r in fb["rows"]}
                if ex_set & fb_set:
                    score += 8.0 * len(ex_set & fb_set) / max(len(ex_set), 1)
                else:
                    # Check swapped-column cell overlap
                    ex_cells = {str(c) for r in ex["rows"] for c in r}
                    fb_cells = {str(c) for r in fb["rows"] for c in r}
                    if ex_cells & fb_cells:
                        score += 3.0 * len(ex_cells & fb_cells) / max(len(ex_cells), 1)

    # 2. Example column alignment (CRITICAL even when ex_rc == 0!)
    cnt_ok, pos_ratio, agg_ratio = column_alignment_score(sql, ex_cols)
    if cnt_ok:
        score += w.get("col_count_ok", 8.0)
    else:
        score -= w.get("col_count_bad", 20.0)
    score += w.get("col_pos_weight", 12.0) * pos_ratio
    score += w.get("col_agg_weight", 4.0) * agg_ratio

    # 3. Provenance & consensus (Qwen3-8B hints & fine-tuned LoRA >> 0.6B draft)
    src = cand.get("source", "")
    if src == "hint":
        score += w.get("src_hint", 8.0) + min(cand.get("hint_votes", 1), 4) * w.get("hint_vote_bonus", 1.2)
    elif src == "repaired_hint":
        score += w.get("src_repaired_hint", 7.8) + min(cand.get("hint_votes", 1), 4) * w.get("hint_vote_bonus", 1.0)
    elif src in ("lora_repair", "lora_scratch"):
        if ex_rc > 0:
            score += w.get("src_lora_nonempty", 9.0)
        else:
            score += w.get("src_lora_empty", 10.5)
        score += cand.get("lora_votes", 0) * w.get("lora_vote_bonus", 2.0)
    elif src == "repaired_draft":
        score += w.get("src_repaired_draft", 2.0)
    elif src == "draft":
        score += w.get("src_draft", 0.0)

    # 4. Structural health & FK validity
    score -= health["invalid_joins"] * w.get("invalid_join_pen", 15.0)
    score += health["explicit_fk_joins"] * w.get("explicit_fk_bonus", 1.5)
    score -= health["unreferenced_joins"] * w.get("unref_join_pen", 5.0)
    if health["contradictory_where"]:
        score -= w.get("contradictory_where_pen", 30.0)

    # 5. DISTINCT alignment with question (helps avoid FP on unseen DB instances)
    asks_dist = question_asks_distinct(question)
    if health["has_distinct"]:
        if asks_dist:
            score += w.get("distinct_asked_bonus", 2.0)
        elif health["total_joins"] == 0:
            # Single-table SELECT DISTINCT when question didn't ask for distinct is often FP in Spider!
            score -= w.get("distinct_unasked_single_pen", 3.5)
        else:
            score -= w.get("distinct_unasked_join_pen", 0.8)
    else:
        if asks_dist:
            score -= w.get("distinct_missing_pen", 2.0)

    # 6. COUNT(*) vs COUNT(DISTINCT ...) alignment with example['columns']
    ex_col_str = " ".join(ex_cols).lower()
    if "count(*)" in ex_col_str and health["has_count_distinct"]:
        score -= 1.5

    # 7. DB literal verification bonus/penalty & quoted question-literal retention check
    score += cand.get("verified_literals", 0) * w.get("verified_lit_bonus", 5.0)
    score -= cand.get("unverified_literals", 0) * w.get("unverified_lit_pen", 10.0)
    # Penalize dropping explicit quoted string literals mentioned in the question (e.g. 'China', "Subway")
    quoted_lits = re.findall(r"['\"]([^'\"]{2,40})['\"]", question or "")
    sql_low = sql.lower()
    for ql in quoted_lits:
        if ql.lower() not in sql_low:
            # Check if individual words of a quoted full name are present
            parts = [p for p in re.findall(r"[a-z0-9]{2,}", ql.lower())]
            if not parts or not all(p in sql_low for p in parts):
                score -= w.get("missing_q_lit_pen", 12.0)

    # 8. Semantic VERIFY_SQL critic score (centered at 0.5 so YES boosts and NO penalizes)
    p_yes = cand.get("verify_p_yes")
    if p_yes is not None:
        vw = w.get("verify_weight_empty", 24.0) if ex_rc == 0 else w.get("verify_weight_nonempty", 18.0)
        score += vw * (p_yes - 0.5)

    # 9. Gentle preference for cleaner/shorter SQL when tied
    score -= min(health["sql_len"], 2000) * 0.0005

    return score
