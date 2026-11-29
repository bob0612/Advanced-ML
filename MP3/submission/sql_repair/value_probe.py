"""Database value probing and fuzzy string literal matching."""
import re
from sqlglot import exp


def build_value_probe_sql(table_name, col_name, limit=25):
    """Build a safe read-only SQL query to inspect distinct values of a column."""
    sel = exp.Select(
        expressions=[exp.column(col_name)],
        distinct=exp.Distinct(),
    ).from_(exp.Table(this=exp.to_identifier(table_name))).where(
        exp.Not(this=exp.Is(this=exp.column(col_name), expression=exp.Null()))
    ).limit(limit)
    return sel.sql(dialect="sqlite")


def _norm_val(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def match_literal_to_db_values(target_val, db_values, question=""):
    """Match a literal string from SQL against actual distinct values observed in the DB.
    Returns tuple (mode, value) where mode is 'exact' or 'like', or (None, None) if already exact or no match.
    """
    str_vals = [str(v) for v in db_values if v is not None]
    if not str_vals:
        return (None, None)
    if target_val in str_vals:
        return (None, None)

    t_low = target_val.lower().strip()
    t_norm = _norm_val(target_val)
    q_low = (question or "").lower()

    # 1. Exact case-insensitive / whitespace-stripped match
    for v in str_vals:
        if v.lower() == t_low:
            return ("exact", v)
    for v in str_vals:
        if v.strip().lower() == t_low:
            return ("exact", v)

    # 2. Pure numeric literal (e.g. '4' for "4 minute duration"):
    #    ONLY match duration/time patterns (never arbitrary ranges like '2:30-4'!).
    if re.fullmatch(r"\d+", t_low):
        colon_matches = [v for v in str_vals if re.fullmatch(rf"{re.escape(t_low)}:\d{{2}}", v.strip())]
        if len(colon_matches) >= 2:
            return ("like", f"{t_low}:%")
        if len(colon_matches) == 1:
            # If question says "4 minute", prefer LIKE '4:%' so all 4:xx songs match on unseen DBs too!
            if "minute" in q_low or "min" in q_low or "duration" in q_low:
                return ("like", f"{t_low}:%")
            return ("exact", colon_matches[0])
        unit_matches = [v for v in str_vals if re.match(rf"^{re.escape(t_low)}\s*(min|minute|minutes|sec|hr|hour)", v.strip().lower())]
        if len(unit_matches) == 1:
            return ("exact", unit_matches[0])
        elif len(unit_matches) > 1:
            return ("like", f"{t_low}%")
        return (None, None)

    # 3. Clock-time to time-of-day mapping (e.g. '07:00' -> 'Morning', '19:00' -> 'Night')
    clock_m = re.fullmatch(r"(\d{1,2}):\d{2}", t_low)
    if clock_m:
        hr = int(clock_m.group(1))
        for v in str_vals:
            vl = v.lower().strip()
            if 5 <= hr < 12 and vl == "morning":
                return ("exact", v)
            if 12 <= hr < 18 and vl in ("afternoon", "noon"):
                return ("exact", v)
            if (hr >= 18 or hr < 5) and vl in ("night", "evening"):
                return ("exact", v)

    # 4. Semantic / substring / stem / abbreviation matching
    scored = []
    abbrev_map = {
        "masters": ("ma", "ms", "m.s.", "m.a.", "msc"),
        "master": ("ma", "ms", "m.s.", "m.a.", "msc"),
        "bachelor": ("ba", "bs", "b.s.", "b.a.", "bsc"),
        "bachelors": ("ba", "bs", "b.s.", "b.a.", "bsc"),
        "doctorate": ("ph.d.", "phd"),
        "phd": ("ph.d.", "phd"),
        "female": ("f", "female"),
        "male": ("m", "male"),
        "yes": ("y", "yes", "t", "true", "1"),
        "no": ("n", "no", "f", "false", "0"),
        "united states": ("usa", "us", "united states"),
        "usa": ("usa", "us", "united states"),
        "credit card": ("credit card", "cc", "visa", "mastercard"),
    }

    for v in str_vals:
        v_low = v.lower().strip()
        v_norm = _norm_val(v)
        if not v_norm:
            continue
        score = 0.0
        if v_norm == t_norm:
            score = 0.95
        elif len(t_norm) >= 3 and re.search(rf"\b{re.escape(t_norm)}\b", v_norm):
            score = 0.80
            if v_low in q_low:
                score += 0.15
        elif len(v_norm) >= 3 and re.search(rf"\b{re.escape(v_norm)}\b", t_norm):
            score = 0.72
            if v_low in q_low:
                score += 0.10
        else:
            for k, aliases in abbrev_map.items():
                if t_low == k and v_low in aliases:
                    score = 0.88
                elif v_low == k and t_low in aliases:
                    score = 0.88
            # Common stem match (e.g. 'Nomination' <-> 'Nominated', 'Win' <-> 'Won')
            if score == 0.0 and len(t_norm) >= 5 and len(v_norm) >= 5:
                common_pref = 0
                for a, b in zip(t_norm, v_norm):
                    if a == b:
                        common_pref += 1
                    else:
                        break
                if common_pref >= 5 and common_pref / max(len(t_norm), len(v_norm)) >= 0.65:
                    score = 0.82

        if score > 0:
            scored.append((score, v))

    if scored:
        scored.sort(key=lambda x: (-x[0], len(x[1])))
        if scored[0][0] >= 0.72:
            return ("exact", scored[0][1])
    return (None, None)
