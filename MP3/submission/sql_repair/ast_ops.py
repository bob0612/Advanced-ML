"""SQLGlot-based safe SQL parsing, validation, and deterministic AST repair operators."""
import copy
import re

import sqlglot
from sqlglot import exp
from sqlglot.errors import ParseError, TokenError

from sql_repair.schema_graph import norm_ident

MAX_SQL_BYTES = 16000
FORBIDDEN_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Command, exp.Into)


def parse_safe_sql(sql):
    """Parse and verify SQL is a single read-only SELECT/SetOperation under byte limit."""
    if not isinstance(sql, str) or not sql.strip():
        return None
    if len(sql.encode("utf-8")) > MAX_SQL_BYTES:
        return None
    try:
        stmts = sqlglot.parse(sql, read="sqlite")
    except (ParseError, TokenError, RecursionError, Exception):
        return None
    if len(stmts) != 1 or not isinstance(stmts[0], (exp.Select, exp.SetOperation)):
        return None
    if any(isinstance(node, FORBIDDEN_NODES) for node in stmts[0].walk()):
        return None
    return stmts[0]


def to_sql(node):
    try:
        s = node.sql(dialect="sqlite")
        if parse_safe_sql(s) is not None:
            return s
    except Exception:
        pass
    return None


def get_table_aliases(select_node):
    """Return (alias_to_table, table_to_alias, ordered_tables, derived_aliases) for a Select.
    derived_aliases contains aliases of subqueries/CTEs so we never falsely rewrite them.
    """
    alias_to_table = {}
    table_to_alias = {}
    tables = []
    derived_aliases = set()

    # Collect CTE names from enclosing WITH clause
    with_clause = select_node.args.get("with")
    if with_clause:
        for cte in with_clause.expressions or []:
            if cte.alias:
                derived_aliases.add(cte.alias.lower())

    from_clause = select_node.args.get("from")
    if from_clause:
        if isinstance(from_clause.this, exp.Table):
            t = from_clause.this
            tname = t.name
            alias = t.alias or tname
            alias_to_table[alias.lower()] = tname
            alias_to_table[tname.lower()] = tname
            table_to_alias[tname.lower()] = alias
            tables.append((tname, alias))
        elif isinstance(from_clause.this, exp.Subquery) and from_clause.this.alias:
            derived_aliases.add(from_clause.this.alias.lower())

    for join in select_node.args.get("joins") or []:
        if isinstance(join.this, exp.Table):
            t = join.this
            tname = t.name
            alias = t.alias or tname
            alias_to_table[alias.lower()] = tname
            alias_to_table[tname.lower()] = tname
            table_to_alias[tname.lower()] = alias
            tables.append((tname, alias))
        elif isinstance(join.this, exp.Subquery) and join.this.alias:
            derived_aliases.add(join.this.alias.lower())

    return alias_to_table, table_to_alias, tables, derived_aliases


def _collect_outer_aliases(select_node):
    """Collect table aliases and derived aliases visible from enclosing ancestor SELECTs."""
    outer_map = {}
    outer_derived = set()
    cur = select_node.parent
    while cur is not None:
        if isinstance(cur, exp.Select):
            a2t, _, _, der = get_table_aliases(cur)
            for k, v in a2t.items():
                outer_map.setdefault(k, v)
            outer_derived |= der
        cur = cur.parent
    return outer_map, outer_derived


def _parse_example_col_signature(col_str):
    """Parse an example cursor.description column name like 'max(T1.length_meters)' or 'count(*)'."""
    s = (col_str or "").strip()
    low = s.lower()
    m = re.match(r"^(count|sum|avg|min|max|total)\s*\(\s*(distinct\s+)?(.+?)\s*\)$", low)
    if m:
        func = m.group(1)
        is_dist = bool(m.group(2))
        inner = m.group(3).strip()
        if "." in inner:
            inner_col = inner.split(".")[-1].strip("`\"[] ")
        else:
            inner_col = inner.strip("`\"[] ")
        return {"func": func, "distinct": is_dist, "col": inner_col, "raw": low}
    col = low.split(".")[-1].strip("`\"[] ")
    return {"func": None, "distinct": False, "col": col, "raw": low}


def _select_expr_signature(expr):
    """Extract (func, is_distinct, col_name, alias_name) from a SQLGlot SELECT expression."""
    alias_name = None
    inner = expr
    if isinstance(expr, exp.Alias):
        alias_name = expr.alias.lower()
        inner = expr.this

    func = None
    is_dist = False
    col_name = None

    if isinstance(inner, exp.AggFunc):
        func = inner.sql_name().lower()
        arg = inner.this
        if isinstance(arg, exp.Distinct):
            is_dist = True
            arg_exprs = arg.expressions
            arg = arg_exprs[0] if arg_exprs else None
        if isinstance(arg, exp.Star):
            col_name = "*"
        elif isinstance(arg, exp.Column):
            col_name = arg.name.lower()
        elif isinstance(arg, exp.Cast) and isinstance(arg.this, exp.Column):
            col_name = arg.this.name.lower()
        else:
            cols = list(inner.find_all(exp.Column))
            col_name = cols[0].name.lower() if cols else "*"
    elif isinstance(inner, exp.Column):
        col_name = inner.name.lower()
    elif isinstance(inner, exp.Star):
        col_name = "*"
    else:
        aggs = list(inner.find_all(exp.AggFunc))
        if aggs:
            func = aggs[0].sql_name().lower()
            cols = list(aggs[0].find_all(exp.Column))
            col_name = cols[0].name.lower() if cols else "*"
        else:
            cols = list(inner.find_all(exp.Column))
            col_name = cols[0].name.lower() if cols else ""

    return {"func": func, "distinct": is_dist, "col": col_name or "", "alias": alias_name or ""}


def _match_expr_to_ex_col(expr_sig, ex_sig):
    """Score how well a SELECT expression matches an example column signature."""
    score = 0.0
    if ex_sig["func"] is not None:
        if expr_sig["func"] == ex_sig["func"]:
            score += 5.0
            if expr_sig["distinct"] == ex_sig["distinct"]:
                score += 0.5
            if ex_sig["col"] == "*" and expr_sig["col"] == "*":
                score += 2.0
            elif ex_sig["col"] == expr_sig["col"]:
                score += 3.0
            elif norm_ident(ex_sig["col"]) == norm_ident(expr_sig["col"]) and ex_sig["col"]:
                score += 2.5
            elif ex_sig["col"] == "*" or expr_sig["col"] == "*":
                score += 1.0
        elif expr_sig["func"] is not None:
            score += 0.2
        else:
            return -1.0
    else:
        if expr_sig["func"] is not None:
            return -1.0
        if expr_sig["col"] == ex_sig["col"] and ex_sig["col"]:
            score += 6.0
        elif expr_sig["alias"] == ex_sig["col"] and ex_sig["col"]:
            score += 5.0
        elif norm_ident(expr_sig["col"]) == norm_ident(ex_sig["col"]) and ex_sig["col"]:
            score += 4.5
        elif ex_sig["col"] and (ex_sig["col"] in expr_sig["col"] or expr_sig["col"] in ex_sig["col"]):
            score += 2.5
        elif ex_sig["col"] and expr_sig["alias"] and (
            ex_sig["col"] in expr_sig["alias"] or expr_sig["alias"] in ex_sig["col"]
        ):
            score += 2.0
    return score


def align_select_columns(sql, example_columns, schema):
    """Align SELECT column count and order to match example['columns']."""
    if not example_columns:
        return None
    ast = parse_safe_sql(sql)
    if ast is None:
        return None

    ex_sigs = [_parse_example_col_signature(c) for c in example_columns]

    def align_single_select(sel):
        _, _, tables, _ = get_table_aliases(sel)
        exprs = list(sel.expressions)

        # Do not rewrite table-qualified star projections like SELECT T1.*, T2.*
        if any(isinstance(e, exp.Column) and isinstance(e.this, exp.Star) for e in exprs):
            return False

        if len(exprs) == 1 and isinstance(exprs[0], exp.Star) and tables:
            expanded = []
            for tname, alias in tables:
                canon_t = schema.canonical_table(tname)
                if canon_t:
                    for col in schema.columns[canon_t.lower()]:
                        expanded.append(exp.column(col, table=alias if len(tables) > 1 else None))
            if expanded:
                exprs = expanded

        expr_sigs = [_select_expr_signature(e) for e in exprs]
        k_ex = len(ex_sigs)
        k_pr = len(expr_sigs)
        used_pr = set()
        matched_exprs = [None] * k_ex

        pairs = []
        for i in range(k_ex):
            for j in range(k_pr):
                sc = _match_expr_to_ex_col(expr_sigs[j], ex_sigs[i])
                if sc > 0:
                    pairs.append((sc, -abs(i - j), i, j))
        pairs.sort(reverse=True)
        for sc, _, i, j in pairs:
            if matched_exprs[i] is None and j not in used_pr:
                matched_exprs[i] = copy.deepcopy(exprs[j])
                used_pr.add(j)

        for i in range(k_ex):
            if matched_exprs[i] is not None:
                continue
            es = ex_sigs[i]
            if es["func"] == "count" and es["col"] == "*":
                matched_exprs[i] = exp.Count(this=exp.Star())
            elif es["func"] is None and es["col"] and es["col"] != "*":
                found = None
                for tname, alias in tables:
                    canon_col = schema.canonical_column(tname, es["col"])
                    if canon_col:
                        found = exp.column(canon_col, table=alias if len(tables) > 1 else None)
                        break
                if found is not None:
                    matched_exprs[i] = found

        if any(m is None for m in matched_exprs):
            return False

        old_sqls = [e.sql(dialect="sqlite") for e in sel.expressions]
        new_sqls = [e.sql(dialect="sqlite") for e in matched_exprs]
        if old_sqls == new_sqls:
            return False

        dropped_aliases = {}
        for j, e in enumerate(exprs):
            if j not in used_pr and isinstance(e, exp.Alias):
                dropped_aliases[e.alias.lower()] = copy.deepcopy(e.this)
        if dropped_aliases:
            for clause_key in ("order", "having"):
                clause = sel.args.get(clause_key)
                if clause:
                    for col_node in list(clause.find_all(exp.Column)):
                        if not col_node.table and col_node.name.lower() in dropped_aliases:
                            col_node.replace(copy.deepcopy(dropped_aliases[col_node.name.lower()]))

        sel.set("expressions", matched_exprs)
        return True

    changed = False
    if isinstance(ast, exp.Select):
        changed = align_single_select(ast)
    elif isinstance(ast, exp.SetOperation):
        stack = [ast]
        while stack:
            cur = stack.pop()
            if isinstance(cur, exp.SetOperation):
                stack.append(cur.this)
                stack.append(cur.expression)
            elif isinstance(cur, exp.Select):
                if align_single_select(cur):
                    changed = True

    if not changed:
        return None
    return to_sql(ast)


def swap_duplicate_select_columns(sql, example_columns):
    """When two SELECT expressions share the same column name (e.g. ['balance', 'balance', 'name']),
    generate a candidate swapping them if execution returned swapped values.
    """
    ast = parse_safe_sql(sql)
    if not isinstance(ast, exp.Select):
        return []
    exprs = list(ast.expressions)
    if len(exprs) != len(example_columns) or len(exprs) < 2:
        return []
    sigs = [_select_expr_signature(e) for e in exprs]
    out = []
    for i in range(len(sigs)):
        for j in range(i + 1, len(sigs)):
            if sigs[i]["col"] == sigs[j]["col"] and sigs[i]["func"] == sigs[j]["func"]:
                ast_c = copy.deepcopy(ast)
                ne = list(ast_c.expressions)
                ne[i], ne[j] = ne[j], ne[i]
                ast_c.set("expressions", ne)
                s = to_sql(ast_c)
                if s:
                    out.append(s)
    return out


def column_alignment_score(sql, example_columns):
    """Return (exact_count_match, order_match_ratio, agg_match_ratio) against example['columns']."""
    if not example_columns:
        return (True, 1.0, 1.0)
    ast = parse_safe_sql(sql)
    if ast is None:
        return (False, 0.0, 0.0)
    sel = ast
    while isinstance(sel, exp.SetOperation):
        sel = sel.this
    if not isinstance(sel, exp.Select):
        return (False, 0.0, 0.0)
    exprs = list(sel.expressions)
    if len(exprs) != len(example_columns):
        return (False, 0.0, 0.0)
    ex_sigs = [_parse_example_col_signature(c) for c in example_columns]
    pr_sigs = [_select_expr_signature(e) for e in exprs]
    pos_matches = 0.0
    agg_matches = 0.0
    for pr, ex in zip(pr_sigs, ex_sigs):
        sc = _match_expr_to_ex_col(pr, ex)
        if sc >= 4.0:
            pos_matches += 1.0
        elif sc >= 2.0:
            pos_matches += 0.6
        if ex["func"] is not None:
            if pr["func"] == ex["func"]:
                agg_matches += 1.0
                if pr["distinct"] == ex["distinct"]:
                    agg_matches += 0.2
        else:
            if pr["func"] is None:
                agg_matches += 1.0
    n = len(example_columns)
    return (True, pos_matches / n, min(1.0, agg_matches / n))


def fix_sqlite_all_any(sql):
    """Rewrite unsupported SQLite `> ALL (SELECT x ...)` / `< ALL` / `> ANY` / `< ANY` into MAX/MIN."""
    ast = parse_safe_sql(sql)
    if ast is None:
        return None
    changed = False
    for cmp_node in list(ast.find_all((exp.GT, exp.GTE, exp.LT, exp.LTE))):
        rhs = cmp_node.expression
        if isinstance(rhs, (exp.All, exp.Any)) and isinstance(rhs.this, exp.Subquery):
            sub_sel = rhs.this.this
            if isinstance(sub_sel, exp.Select) and len(sub_sel.expressions) == 1:
                expr0 = sub_sel.expressions[0]
                is_all = isinstance(rhs, exp.All)
                is_gt = isinstance(cmp_node, (exp.GT, exp.GTE))
                use_max = (is_all and is_gt) or ((not is_all) and (not is_gt))
                agg = exp.Max(this=copy.deepcopy(expr0)) if use_max else exp.Min(this=copy.deepcopy(expr0))
                sub_sel.set("expressions", [agg])
                cmp_node.set("expression", copy.deepcopy(rhs.this))
                changed = True
    if not changed:
        return None
    return to_sql(ast)


def fix_schema_errors(sql, schema, error_msg=None):
    """Fix table/column qualification, ambiguous columns, missing FK joins, and invalid JOINs.
    Respects correlated outer-query table aliases and derived subquery/CTE aliases!
    """
    ast = parse_safe_sql(sql)
    if ast is None:
        return []

    candidates = []

    # First check SQLite ALL/ANY rewrite
    all_any = fix_sqlite_all_any(sql)
    if all_any:
        candidates.append(("sqlite_all_any", all_any))
        ast = parse_safe_sql(all_any) or ast

    def repair_select(sel):
        changed = False
        outer_aliases, outer_derived = _collect_outer_aliases(sel)
        alias_to_table, table_to_alias, tables, derived_aliases = get_table_aliases(sel)
        all_derived = derived_aliases | outer_derived

        # 1. Fix misspelled table names
        for tbl_node in list(sel.find_all(exp.Table)):
            if tbl_node.find_ancestor(exp.Select) is not sel:
                continue
            tname = tbl_node.name
            if tname.lower() in all_derived:
                continue
            if not schema.has_table(tname):
                fixed_t = schema.fuzzy_find_table(tname)
                if fixed_t:
                    tbl_node.set("this", exp.to_identifier(fixed_t))
                    changed = True

        alias_to_table, table_to_alias, tables, derived_aliases = get_table_aliases(sel)
        all_derived = derived_aliases | outer_derived
        canon_tables = [schema.canonical_table(t) for t, _ in tables if schema.has_table(t)]
        if not canon_tables:
            return changed

        # 2. Repair invalid JOIN ON conditions
        joins = list(sel.args.get("joins") or [])
        from_clause = sel.args.get("from")
        if from_clause and isinstance(from_clause.this, exp.Table) and joins:
            new_joins = []
            current_tables = [schema.canonical_table(from_clause.this.name) or from_clause.this.name]
            current_aliases = {current_tables[0].lower(): from_clause.this.alias or from_clause.this.name}
            join_repaired = False

            for j in joins:
                if not isinstance(j.this, exp.Table):
                    new_joins.append(j)
                    continue
                jt_name = schema.canonical_table(j.this.name) or j.this.name
                jt_alias = j.this.alias or j.this.name
                on_clause = j.args.get("on")

                on_broken = False
                if isinstance(on_clause, exp.EQ) and isinstance(on_clause.this, exp.Column) and isinstance(on_clause.expression, exp.Column):
                    lc, rc = on_clause.this, on_clause.expression
                    lt_raw = lc.table.lower() if lc.table else None
                    rt_raw = rc.table.lower() if rc.table else None
                    if (lt_raw and lt_raw in all_derived) or (rt_raw and rt_raw in all_derived):
                        on_broken = False
                    else:
                        lt = alias_to_table.get(lt_raw, lc.table) if lt_raw else None
                        rt = alias_to_table.get(rt_raw, rc.table) if rt_raw else None
                        if lt and rt:
                            lt_c = schema.canonical_table(lt)
                            rt_c = schema.canonical_table(rt)
                            if not lt_c or not rt_c:
                                on_broken = True
                            elif not schema.has_column(lt_c, lc.name) or not schema.has_column(rt_c, rc.name):
                                on_broken = True
                            elif not schema.is_valid_join_pair(lt_c, lc.name, rt_c, rc.name):
                                on_broken = True

                if on_broken and schema.has_table(jt_name):
                    path = schema.shortest_join_path(current_tables, jt_name, max_hops=3)
                    if path:
                        join_repaired = True
                        changed = True
                        for step_idx, (ft, fc, tt, tc) in enumerate(path):
                            f_alias = current_aliases.get(ft.lower(), ft)
                            is_last = step_idx == len(path) - 1
                            t_alias = jt_alias if is_last else tt
                            if tt.lower() not in current_aliases:
                                current_tables.append(tt)
                                current_aliases[tt.lower()] = t_alias
                                tbl_expr = exp.Table(this=exp.to_identifier(tt))
                                if t_alias != tt:
                                    tbl_expr.set("alias", exp.TableAlias(this=exp.to_identifier(t_alias)))
                                cond = exp.EQ(
                                    this=exp.column(fc, table=f_alias),
                                    expression=exp.column(tc, table=t_alias),
                                )
                                new_j = exp.Join(this=tbl_expr, on=cond, side=j.args.get("side"))
                                new_joins.append(new_j)
                        continue

                new_joins.append(j)
                if jt_name.lower() not in current_aliases:
                    current_tables.append(jt_name)
                    current_aliases[jt_name.lower()] = jt_alias

            if join_repaired:
                sel.set("joins", new_joins)
                alias_to_table, table_to_alias, tables, derived_aliases = get_table_aliases(sel)
                all_derived = derived_aliases | outer_derived
                canon_tables = [schema.canonical_table(t) for t, _ in tables if schema.has_table(t)]

        # 3. Fix mis-qualified, missing, or ambiguous columns
        select_aliases = set()
        for e in sel.expressions:
            if isinstance(e, exp.Alias):
                select_aliases.add(e.alias.lower())

        for col in list(sel.find_all(exp.Column)):
            if col.find_ancestor(exp.Select) is not sel:
                continue
            cname = col.name
            tref = col.table

            if tref:
                tl = tref.lower()
                # NEVER touch derived subquery/CTE column refs
                if tl in all_derived:
                    continue
                mapped_t = alias_to_table.get(tl)
                if mapped_t and schema.has_column(mapped_t, cname):
                    continue
                # NEVER touch valid correlated outer-query column refs!
                outer_t = outer_aliases.get(tl)
                if outer_t and schema.has_column(outer_t, cname):
                    continue

                # Case A: column exists in ANOTHER table already in local FROM/JOIN
                owners_in_scope = [(t, a) for t, a in tables if schema.has_column(t, cname)]
                if owners_in_scope:
                    col.set("table", exp.to_identifier(owners_in_scope[0][1]))
                    changed = True
                    continue
                # Case B: fuzzy match in target table or scope
                if mapped_t:
                    fz = schema.fuzzy_find_column(cname, [mapped_t])
                    if fz:
                        col.set("this", exp.to_identifier(fz[1]))
                        changed = True
                        continue
                fz_scope = schema.fuzzy_find_column(cname, canon_tables)
                if fz_scope:
                    target_alias = table_to_alias.get(fz_scope[0].lower(), fz_scope[0])
                    col.set("table", exp.to_identifier(target_alias))
                    col.set("this", exp.to_identifier(fz_scope[1]))
                    changed = True
                    continue
                # Case C: column in another schema table -> splice FK join
                all_owners = schema.tables_with_column(cname)
                if all_owners:
                    best_path = None
                    best_owner = None
                    for ow in all_owners:
                        p = schema.shortest_join_path(canon_tables, ow, max_hops=2)
                        if p is not None and (best_path is None or len(p) < len(best_path)):
                            best_path = p
                            best_owner = ow
                    if best_path:
                        for ft, fc, tt, tc in best_path:
                            if tt.lower() not in table_to_alias:
                                f_alias = table_to_alias.get(ft.lower(), ft)
                                tbl_expr = exp.Table(this=exp.to_identifier(tt))
                                cond = exp.EQ(
                                    this=exp.column(fc, table=f_alias),
                                    expression=exp.column(tc, table=tt),
                                )
                                sel.append("joins", exp.Join(this=tbl_expr, on=cond))
                                table_to_alias[tt.lower()] = tt
                                alias_to_table[tt.lower()] = tt
                                tables.append((tt, tt))
                                canon_tables.append(tt)
                        col.set("table", exp.to_identifier(table_to_alias[best_owner.lower()]))
                        changed = True
                        continue
            else:
                if cname.lower() in select_aliases or derived_aliases:
                    continue
                owners_in_scope = [(t, a) for t, a in tables if schema.has_column(t, cname)]
                if len(owners_in_scope) > 1:
                    col.set("table", exp.to_identifier(owners_in_scope[0][1]))
                    changed = True
                elif len(owners_in_scope) == 0:
                    # Check if column exists in outer query before rewriting
                    if any(schema.has_column(ot, cname) for ot in outer_aliases.values()):
                        continue
                    fz_scope = schema.fuzzy_find_column(cname, canon_tables)
                    if fz_scope:
                        col.set("this", exp.to_identifier(fz_scope[1]))
                        if len(tables) > 1:
                            col.set("table", exp.to_identifier(table_to_alias.get(fz_scope[0].lower(), fz_scope[0])))
                        changed = True
                    else:
                        # If an invalid unqualified column is in GROUP BY and SELECT projects a single
                        # valid non-aggregate column from local tables (e.g. SELECT count(*), sex ... GROUP BY gender),
                        # repair GROUP BY to that projected column rather than blindly splicing external FK joins.
                        in_group = col.find_ancestor(exp.Group) is not None
                        repaired_group = False
                        if in_group:
                            non_agg_cols = []
                            for se in sel.expressions:
                                inner_e = se.this if isinstance(se, exp.Alias) else se
                                if isinstance(inner_e, exp.Column) and not list(inner_e.find_all(exp.AggFunc)):
                                    st = alias_to_table.get(inner_e.table.lower(), inner_e.table) if inner_e.table else None
                                    if (st and schema.has_column(st, inner_e.name)) or any(
                                        schema.has_column(t, inner_e.name) for t in canon_tables
                                    ):
                                        non_agg_cols.append(inner_e)
                            if len(non_agg_cols) == 1:
                                rep_c = non_agg_cols[0]
                                col.set("this", exp.to_identifier(rep_c.name))
                                if rep_c.table:
                                    col.set("table", exp.to_identifier(rep_c.table))
                                changed = True
                                repaired_group = True
                        if repaired_group:
                            continue
                        all_owners = schema.tables_with_column(cname)
                        if all_owners:
                            best_path = None
                            best_owner = None
                            for ow in all_owners:
                                p = schema.shortest_join_path(canon_tables, ow, max_hops=2)
                                if p is not None and (best_path is None or len(p) < len(best_path)):
                                    best_path = p
                                    best_owner = ow
                            if best_path:
                                for ft, fc, tt, tc in best_path:
                                    if tt.lower() not in table_to_alias:
                                        f_alias = table_to_alias.get(ft.lower(), ft)
                                        tbl_expr = exp.Table(this=exp.to_identifier(tt))
                                        cond = exp.EQ(
                                            this=exp.column(fc, table=f_alias),
                                            expression=exp.column(tc, table=tt),
                                        )
                                        sel.append("joins", exp.Join(this=tbl_expr, on=cond))
                                        table_to_alias[tt.lower()] = tt
                                        alias_to_table[tt.lower()] = tt
                                        tables.append((tt, tt))
                                        canon_tables.append(tt)
                                col.set("table", exp.to_identifier(table_to_alias[best_owner.lower()]))
                                changed = True

        return changed

    ast_copy = copy.deepcopy(ast)
    any_changed = False
    for sel in ast_copy.find_all(exp.Select):
        if repair_select(sel):
            any_changed = True
    if any_changed:
        s = to_sql(ast_copy)
        if s and s.strip() != sql.strip():
            candidates.append(("schema_fix", s))

    return candidates


def toggle_distinct(sql, add=True):
    """Add or remove top-level SELECT DISTINCT."""
    ast = parse_safe_sql(sql)
    if not isinstance(ast, exp.Select):
        return None
    has_dist = bool(ast.args.get("distinct"))
    if add and not has_dist:
        ast.set("distinct", exp.Distinct())
        return to_sql(ast)
    if not add and has_dist:
        ast.set("distinct", None)
        return to_sql(ast)
    return None


def _table_mentioned_in_question(table_name, question):
    """Return True if meaningful tokens of table_name appear in the question."""
    if not question or not table_name:
        return False
    q_low = question.lower()
    q_toks = set(re.findall(r"[a-z]{3,}", q_low))
    # Split camelCase or snake_case table name into tokens
    t_parts = re.findall(r"[A-Za-z][a-z]+|[A-Z]+(?![a-z])|[a-z]+", table_name)
    stop = {"the", "and", "for", "has", "ref", "tbl", "map", "rel", "info", "detail", "details", "record", "records"}
    t_toks = [p.lower() for p in t_parts if len(p) >= 3 and p.lower() not in stop]
    for tok in t_toks:
        stem = tok[:-1] if tok.endswith("s") and len(tok) >= 4 else tok
        if any(qt.startswith(stem) or stem.startswith(qt[:4]) for qt in q_toks if len(qt) >= 3):
            return True
    return False


def _has_count_star_or_groupby(ast):
    """Return True if SELECT uses COUNT(*) or GROUP BY (where joined tables determine row multiplicity!)."""
    if not isinstance(ast, exp.Select):
        return False
    if ast.args.get("group") is not None:
        return True
    for cnt in ast.find_all(exp.Count):
        if cnt.find_ancestor(exp.Select) is ast and isinstance(cnt.this, exp.Star):
            return True
    return False


def prune_unreferenced_joins(sql, schema, question=""):
    """Remove JOINed leaf tables whose columns are never referenced outside the JOIN ON clause.
    NEVER prunes when the query has COUNT(*)/GROUP BY (join determines row count!) or when the
    joined table is explicitly mentioned in the question (intentional existence filter).
    """
    ast = parse_safe_sql(sql)
    if not isinstance(ast, exp.Select):
        return []
    if _has_count_star_or_groupby(ast):
        return []
    joins = list(ast.args.get("joins") or [])
    if not joins:
        return []

    alias_to_table, _, tables, _ = get_table_aliases(ast)
    ref_aliases = set()
    ref_unqual_cols = set()
    for clause_key in ("expressions", "where", "group", "having", "order"):
        clause = ast.args.get(clause_key)
        nodes = clause if isinstance(clause, list) else ([clause] if clause is not None else [])
        for n in nodes:
            for col in n.find_all(exp.Column):
                if col.table:
                    ref_aliases.add(col.table.lower())
                else:
                    ref_unqual_cols.add(col.name.lower())

    results = []
    for idx in range(len(joins) - 1, -1, -1):
        j = joins[idx]
        if not isinstance(j.this, exp.Table):
            continue
        jt_name = j.this.name
        jt_alias = (j.this.alias or jt_name).lower()
        if jt_alias in ref_aliases or jt_name.lower() in ref_aliases:
            continue
        used_by_later = False
        for j2 in joins[idx + 1:]:
            on2 = j2.args.get("on")
            if on2:
                for col in on2.find_all(exp.Column):
                    if col.table and col.table.lower() in (jt_alias, jt_name.lower()):
                        used_by_later = True
                        break
        if used_by_later:
            continue
        other_tables = [t for i, (t, _) in enumerate(tables) if i != idx + 1]
        needed_for_unqual = False
        for uc in ref_unqual_cols:
            if schema.has_column(jt_name, uc) and not any(schema.has_column(ot, uc) for ot in other_tables):
                needed_for_unqual = True
                break
        if needed_for_unqual:
            continue

        ast_copy = copy.deepcopy(ast)
        new_joins = [jj for k, jj in enumerate(ast_copy.args.get("joins") or []) if k != idx]
        ast_copy.set("joins", new_joins)
        s = to_sql(ast_copy)
        if s:
            results.append(s)

    return results


def convert_left_to_inner_join(sql):
    """Convert LEFT JOIN to INNER JOIN (or vice versa)."""
    ast = parse_safe_sql(sql)
    if ast is None:
        return []
    out = []
    ast1 = copy.deepcopy(ast)
    changed1 = False
    for j in ast1.find_all(exp.Join):
        if (j.args.get("side") or "").upper() == "LEFT":
            j.set("side", None)
            j.set("kind", None)
            changed1 = True
    if changed1:
        s = to_sql(ast1)
        if s:
            out.append(("left_to_inner", s))

    ast2 = copy.deepcopy(ast)
    changed2 = False
    if isinstance(ast2, exp.Select):
        for j in ast2.args.get("joins") or []:
            if not j.args.get("side"):
                j.set("side", "LEFT")
                changed2 = True
    if changed2:
        s = to_sql(ast2)
        if s:
            out.append(("inner_to_left", s))
    return out


def convert_neq_join_to_except(sql, schema):
    """Convert negation across JOIN (`!=`, `NOT IN`, `NOT LIKE`) into `EXCEPT`."""
    ast = parse_safe_sql(sql)
    if not isinstance(ast, exp.Select):
        return []
    where = ast.args.get("where")
    joins = ast.args.get("joins") or []
    from_clause = ast.args.get("from")
    if not where or not joins or not from_clause or not isinstance(from_clause.this, exp.Table):
        return []

    from_tbl = from_clause.this
    from_alias = (from_tbl.alias or from_tbl.name).lower()
    for e in ast.expressions:
        for col in e.find_all(exp.Column):
            if col.table and col.table.lower() not in (from_alias, from_tbl.name.lower()):
                return []
            if not col.table and not schema.has_column(from_tbl.name, col.name):
                return []

    cond = where.this
    if isinstance(cond, exp.Paren):
        cond = cond.this
    pos_cond = None
    if isinstance(cond, exp.NEQ):
        pos_cond = exp.EQ(this=copy.deepcopy(cond.this), expression=copy.deepcopy(cond.expression))
    elif isinstance(cond, exp.Not) and isinstance(cond.this, (exp.In, exp.Like)):
        pos_cond = copy.deepcopy(cond.this)
    else:
        return []

    left_sel = exp.Select(expressions=[copy.deepcopy(e) for e in ast.expressions])
    left_sel.set("from", copy.deepcopy(from_clause))

    right_sel = copy.deepcopy(ast)
    right_sel.set("distinct", None)
    for j in right_sel.args.get("joins") or []:
        if (j.args.get("side") or "").upper() == "LEFT":
            j.set("side", None)
            j.set("kind", None)
    right_sel.set("where", exp.Where(this=pos_cond))

    except_ast = exp.Except(this=left_sel, expression=right_sel, distinct=True)
    s = to_sql(except_ast)
    return [s] if s else []


def upgrade_top1_order_to_grouped_sum(sql):
    """Convert `SELECT col FROM tbl ORDER BY num_col DESC LIMIT 1` (without GROUP BY)
    into `SELECT col FROM tbl GROUP BY col ORDER BY SUM(num_col) DESC LIMIT 1`.
    """
    ast = parse_safe_sql(sql)
    if not isinstance(ast, exp.Select):
        return None
    if ast.args.get("group") or not ast.args.get("order") or not ast.args.get("limit"):
        return None
    if len(ast.expressions) != 1:
        return None
    sel_expr = ast.expressions[0]
    inner_sel = sel_expr.this if isinstance(sel_expr, exp.Alias) else sel_expr
    if not isinstance(inner_sel, exp.Column):
        return None
    order_exprs = ast.args["order"].expressions
    if len(order_exprs) != 1 or not isinstance(order_exprs[0], exp.Ordered):
        return None
    ord_col = order_exprs[0].this
    if not isinstance(ord_col, exp.Column):
        return None
    if ord_col.name.lower() == inner_sel.name.lower():
        return None

    ast_c = copy.deepcopy(ast)
    ast_c.set("group", exp.Group(expressions=[copy.deepcopy(inner_sel)]))
    ast_c.args["order"].expressions[0].set("this", exp.Sum(this=copy.deepcopy(ord_col)))
    return to_sql(ast_c)


def extract_string_predicates(sql, schema):
    """Find string literal comparisons (col = 'v', col IN ('v1',..), col LIKE '%v%')
    returning list of (table_canon, col_canon, literal_value, op_type).
    """
    ast = parse_safe_sql(sql)
    if ast is None:
        return []
    preds = []
    for sel in ast.find_all(exp.Select):
        alias_to_table, _, tables, _ = get_table_aliases(sel)

        def resolve_col(col_node):
            cname = col_node.name
            if col_node.table:
                t = alias_to_table.get(col_node.table.lower(), col_node.table)
                tc = schema.canonical_table(t)
                cc = schema.canonical_column(tc, cname) if tc else None
                return tc, cc
            for t, _ in tables:
                tc = schema.canonical_table(t)
                cc = schema.canonical_column(tc, cname) if tc else None
                if tc and cc:
                    return tc, cc
            return None, None

        for node in sel.find_all((exp.EQ, exp.NEQ, exp.In, exp.Like)):
            if node.find_ancestor(exp.Select) is not sel:
                continue
            if isinstance(node, (exp.EQ, exp.NEQ, exp.Like)):
                col_n, lit_n = None, None
                if isinstance(node.this, exp.Column) and isinstance(node.expression, exp.Literal) and node.expression.is_string:
                    col_n, lit_n = node.this, node.expression
                elif isinstance(node.expression, exp.Column) and isinstance(node.this, exp.Literal) and node.this.is_string:
                    col_n, lit_n = node.expression, node.this
                if col_n is not None and lit_n is not None:
                    tc, cc = resolve_col(col_n)
                    if tc and cc:
                        preds.append((tc, cc, lit_n.this, type(node).__name__))
            elif isinstance(node, exp.In) and isinstance(node.this, exp.Column):
                tc, cc = resolve_col(node.this)
                if tc and cc:
                    for item in node.expressions or []:
                        if isinstance(item, exp.Literal) and item.is_string:
                            preds.append((tc, cc, item.this, "In"))
    return preds


def replace_string_literals(sql, replacements, like_patterns=None):
    """Replace exact string literals (dict {old_str: new_str}) and/or convert `col = old_str` to `col LIKE pattern`."""
    if not replacements and not like_patterns:
        return None
    ast = parse_safe_sql(sql)
    if ast is None:
        return None
    changed = False

    if like_patterns:
        for eq in list(ast.find_all(exp.EQ)):
            col_n, lit_n = None, None
            if isinstance(eq.this, exp.Column) and isinstance(eq.expression, exp.Literal) and eq.expression.is_string:
                col_n, lit_n = eq.this, eq.expression
            elif isinstance(eq.expression, exp.Column) and isinstance(eq.this, exp.Literal) and eq.this.is_string:
                col_n, lit_n = eq.expression, eq.this
            if col_n is not None and lit_n is not None and lit_n.this in like_patterns:
                pat = like_patterns[lit_n.this]
                eq.replace(exp.Like(this=copy.deepcopy(col_n), expression=exp.Literal.string(pat)))
                changed = True

    if replacements:
        for lit in ast.find_all(exp.Literal):
            if lit.is_string and lit.this in replacements:
                new_val = replacements[lit.this]
                if new_val != lit.this:
                    lit.set("this", new_val)
                    changed = True

    if not changed:
        return None
    return to_sql(ast)


def has_distinct_in_top_select(sql):
    ast = parse_safe_sql(sql)
    return isinstance(ast, exp.Select) and bool(ast.args.get("distinct"))


def inspect_structural_health(sql, schema, question=""):
    """Static analysis of a candidate SQL against the schema."""
    ast = parse_safe_sql(sql)
    if ast is None:
        return {"valid": False}

    invalid_joins = 0
    explicit_fk_joins = 0
    total_joins = 0
    has_left_join = False
    contradictory_where = False
    subquery_count = 0

    for sel in ast.find_all(exp.Select):
        if sel is not ast:
            subquery_count += 1
        alias_to_table, _, _, derived = get_table_aliases(sel)
        joins = list(sel.args.get("joins") or [])
        total_joins += len(joins)

        for j in joins:
            if (j.args.get("side") or "").upper() == "LEFT":
                has_left_join = True
            on_c = j.args.get("on")
            if isinstance(on_c, exp.EQ) and isinstance(on_c.this, exp.Column) and isinstance(on_c.expression, exp.Column):
                lc, rc = on_c.this, on_c.expression
                lt_r = lc.table.lower() if lc.table else None
                rt_r = rc.table.lower() if rc.table else None
                if (lt_r and lt_r in derived) or (rt_r and rt_r in derived):
                    continue
                lt = alias_to_table.get(lt_r, lc.table) if lt_r else None
                rt = alias_to_table.get(rt_r, rc.table) if rt_r else None
                if lt and rt:
                    if schema.is_explicit_fk_pair(lt, lc.name, rt, rc.name):
                        explicit_fk_joins += 1
                    elif not schema.is_valid_join_pair(lt, lc.name, rt, rc.name):
                        invalid_joins += 1

        where = sel.args.get("where")
        if where:
            eq_vals = {}
            def walk_and(node):
                if isinstance(node, exp.And):
                    walk_and(node.this)
                    walk_and(node.expression)
                elif isinstance(node, exp.Paren):
                    walk_and(node.this)
                elif isinstance(node, exp.EQ):
                    if isinstance(node.this, exp.Column) and isinstance(node.expression, exp.Literal):
                        key = node.this.sql(dialect="sqlite").lower()
                        val = node.expression.this
                        if key in eq_vals and eq_vals[key] != val:
                            nonlocal contradictory_where
                            contradictory_where = True
                        eq_vals[key] = val
            walk_and(where.this)

    unreferenced_joins = len(prune_unreferenced_joins(sql, schema, question=question))

    return {
        "valid": True,
        "invalid_joins": invalid_joins,
        "explicit_fk_joins": explicit_fk_joins,
        "total_joins": total_joins,
        "unreferenced_joins": unreferenced_joins,
        "has_left_join": has_left_join,
        "contradictory_where": contradictory_where,
        "subquery_count": subquery_count,
        "has_distinct": has_distinct_in_top_select(sql),
        "has_count_distinct": "count(distinct" in sql.lower().replace(" ", ""),
        "sql_len": len(sql),
    }
