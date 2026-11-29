"""Schema representation, column lookup, and foreign-key join path graph."""
from collections import defaultdict, deque
import re


def norm_ident(name):
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


class SchemaGraph:
    """Indexes tables, columns, primary keys, and foreign-key relationships."""

    def __init__(self, schema_list):
        self.raw = schema_list or []
        self.tables = {}           # lower_name -> canonical_name
        self.columns = {}          # lower_table -> list of canonical col names
        self.col_map = {}          # lower_table -> {lower_col: canonical_col}
        self.col_types = {}        # (lower_table, lower_col) -> type str
        self.pks = defaultdict(list)
        self.col_to_tables = defaultdict(list)  # lower_col -> [canonical_table]
        self.fk_edges = defaultdict(list)       # lower_t1 -> [(lower_t2, col1, col2, is_explicit_fk)]
        self.explicit_fk_pairs = set()          # {(lower_t1, lower_c1, lower_t2, lower_c2)}

        for tbl in self.raw:
            tname = tbl["name"]
            tl = tname.lower()
            self.tables[tl] = tname
            self.columns[tl] = []
            self.col_map[tl] = {}
            for col in tbl.get("columns", []):
                cname = col["name"]
                cl = cname.lower()
                self.columns[tl].append(cname)
                self.col_map[tl][cl] = cname
                self.col_types[(tl, cl)] = (col.get("type") or "").upper()
                self.col_to_tables[cl].append(tname)
                if col.get("pk"):
                    self.pks[tl].append(cname)

        # Explicit foreign keys (bidirectional for join traversal)
        for tbl in self.raw:
            t1 = tbl["name"]
            t1l = t1.lower()
            for fk in tbl.get("foreign_keys", []):
                t2_raw = fk.get("table", "")
                t2l = t2_raw.lower()
                if t2l not in self.tables:
                    continue
                c1 = self.col_map[t1l].get((fk.get("from") or "").lower(), fk.get("from"))
                c2 = self.col_map[t2l].get((fk.get("to") or "").lower(), fk.get("to"))
                if not c1 or not c2:
                    continue
                self.fk_edges[t1l].append((t2l, c1, c2, True))
                self.fk_edges[t2l].append((t1l, c2, c1, True))
                self.explicit_fk_pairs.add((t1l, c1.lower(), t2l, c2.lower()))
                self.explicit_fk_pairs.add((t2l, c2.lower(), t1l, c1.lower()))

        # Implicit join edges: shared column names ending in _id / id or matching PKs
        for cl, tlist in self.col_to_tables.items():
            if len(tlist) < 2:
                continue
            is_keyish = cl.endswith("id") or cl.endswith("_code") or cl.endswith("_num") or cl.endswith("_name")
            for i in range(len(tlist)):
                for j in range(i + 1, len(tlist)):
                    t1l, t2l = tlist[i].lower(), tlist[j].lower()
                    c1 = self.col_map[t1l][cl]
                    c2 = self.col_map[t2l][cl]
                    if (t1l, cl, t2l, cl) in self.explicit_fk_pairs:
                        continue
                    is_pk = (c1 in self.pks[t1l]) or (c2 in self.pks[t2l])
                    if is_pk or is_keyish:
                        self.fk_edges[t1l].append((t2l, c1, c2, False))
                        self.fk_edges[t2l].append((t1l, c2, c1, False))

    def has_table(self, name):
        return (name or "").lower() in self.tables

    def canonical_table(self, name):
        return self.tables.get((name or "").lower())

    def has_column(self, table_name, col_name):
        tl = (table_name or "").lower()
        cl = (col_name or "").lower()
        return tl in self.col_map and cl in self.col_map[tl]

    def canonical_column(self, table_name, col_name):
        tl = (table_name or "").lower()
        cl = (col_name or "").lower()
        return self.col_map.get(tl, {}).get(cl)

    def tables_with_column(self, col_name):
        return list(self.col_to_tables.get((col_name or "").lower(), []))

    def is_valid_join_pair(self, t1, c1, t2, c2):
        t1l, c1l = (t1 or "").lower(), (c1 or "").lower()
        t2l, c2l = (t2 or "").lower(), (c2 or "").lower()
        if t1l not in self.tables or t2l not in self.tables:
            return False
        if not self.has_column(t1l, c1l) or not self.has_column(t2l, c2l):
            return False
        if (t1l, c1l, t2l, c2l) in self.explicit_fk_pairs:
            return True
        if c1l == c2l:
            return True
        if norm_ident(c1l) == norm_ident(c2l):
            return True
        # Check if one column name contains the other table name + id (e.g., author_id <-> id)
        if (c1l == "id" and norm_ident(t1l) in norm_ident(c2l)) or (
            c2l == "id" and norm_ident(t2l) in norm_ident(c1l)
        ):
            return True
        # If explicit FKs exist between t1 and t2, a completely unrelated pair is suspicious
        return False

    def is_explicit_fk_pair(self, t1, c1, t2, c2):
        return ((t1 or "").lower(), (c1 or "").lower(),
                (t2 or "").lower(), (c2 or "").lower()) in self.explicit_fk_pairs

    def shortest_join_path(self, src_tables, target_table, max_hops=3):
        """BFS shortest path from any table in src_tables to target_table.
        Prefers explicit FK edges over implicit edges.
        Returns list of (from_table_canon, from_col, to_table_canon, to_col) or None.
        """
        tgt = (target_table or "").lower()
        if tgt not in self.tables:
            return None
        srcs = {(t or "").lower() for t in src_tables if (t or "").lower() in self.tables}
        if tgt in srcs:
            return []

        # Two-pass BFS: first explicit FKs only, then all edges
        for explicit_only in (True, False):
            queue = deque()
            visited = set(srcs)
            for s in sorted(srcs):
                queue.append((s, []))
            while queue:
                curr, path = queue.popleft()
                if len(path) >= max_hops:
                    continue
                for nxt, c1, c2, is_exp in self.fk_edges.get(curr, []):
                    if explicit_only and not is_exp:
                        continue
                    if nxt in visited:
                        continue
                    new_path = path + [(self.tables[curr], c1, self.tables[nxt], c2)]
                    if nxt == tgt:
                        return new_path
                    visited.add(nxt)
                    queue.append((nxt, new_path))
        return None

    def fuzzy_find_column(self, col_name, candidate_tables=None):
        """Find best matching (table, column) for an unknown column name."""
        target_norm = norm_ident(col_name)
        if not target_norm:
            return None
        tables_to_search = (
            [t.lower() for t in candidate_tables if t.lower() in self.tables]
            if candidate_tables
            else list(self.tables.keys())
        )
        best = None
        best_score = 0.0
        for tl in tables_to_search:
            for cname in self.columns[tl]:
                cnorm = norm_ident(cname)
                if cnorm == target_norm:
                    return (self.tables[tl], cname, 1.0)
                score = 0.0
                if target_norm in cnorm or cnorm in target_norm:
                    shorter = min(len(target_norm), len(cnorm))
                    longer = max(len(target_norm), len(cnorm))
                    if shorter >= 3:
                        score = 0.75 * (shorter / longer)
                else:
                    # Token overlap
                    t_toks = set(re.findall(r"[a-z]+", col_name.lower()))
                    c_toks = set(re.findall(r"[a-z]+", cname.lower()))
                    if t_toks and c_toks:
                        inter = len(t_toks & c_toks)
                        if inter:
                            score = 0.7 * inter / max(len(t_toks), len(c_toks))
                if score > best_score:
                    best_score = score
                    best = (self.tables[tl], cname, score)
        if best and best[2] >= 0.55:
            return best
        return None

    def fuzzy_find_table(self, table_name):
        target_norm = norm_ident(table_name)
        if not target_norm:
            return None
        best = None
        best_score = 0.0
        for tl, canon in self.tables.items():
            tnorm = norm_ident(canon)
            if tnorm == target_norm:
                return canon
            # singular/plural check
            if tnorm.rstrip("s") == target_norm.rstrip("s"):
                return canon
            if target_norm in tnorm or tnorm in target_norm:
                score = min(len(target_norm), len(tnorm)) / max(len(target_norm), len(tnorm))
                if score > best_score:
                    best_score = score
                    best = canon
        return best if best_score >= 0.6 else None
