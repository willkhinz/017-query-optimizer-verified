from __future__ import annotations
import math
from ..sql import ast as A
from ..opt.logical import LNode, Rel, LFilter, LJoin, LAgg, LOutput, LExists, LCmpSubq
from ..stats.stats import (_bucket_of, PAIR_BINS)

EPS = 1e-6


class Estimator:
    def __init__(self, tstats: dict, use_correlation=True):
        self.tstats = tstats
        self.use_correlation = use_correlation

    # ---------- single-table predicate selectivity ----------

    def filter_sel(self, ts, preds, schema):
        """preds: list of Expr conjuncts whose columns live in `schema`
        (single table). Returns combined selectivity."""
        # 1) exact hot-pair lookups for eq-eq on detected correlated pairs
        remaining = []
        hot_sel = None
        pair_lookup = {}
        if self.use_correlation:
            for ps in ts.pairs.values():
                if ps.hot:
                    pair_lookup[frozenset((ps.a, ps.b))] = ps
        lit_preds = []
        for p in preds:
            col, val = _eq_col_val(p)
            if col is not None:
                lit_preds.append((col, val, p))
            else:
                remaining.append(p)
        consumed = set()
        used_keys = set()
        for i in range(len(lit_preds)):
            if id(lit_preds[i][2]) in consumed:
                continue
            for j in range(i + 1, len(lit_preds)):
                if id(lit_preds[j][2]) in consumed:
                    continue
                ca, va, pa_ = lit_preds[i]
                cb, vb, pb_ = lit_preds[j]
                key = frozenset((ca, cb))
                ps = pair_lookup.get(key)
                if ps is None or key in used_keys:
                    continue
                hitv = (va, vb) if ps.a == ca else (vb, va)
                c = ps.hot.get(hitv)
                if c is not None:
                    s = c / max(1, ts.nrows - max(ts.cols[ps.a].nulls,
                                                  ts.cols[ps.b].nulls))
                    hot_sel = s if hot_sel is None else hot_sel * s
                    consumed.add(id(pa_))
                    consumed.add(id(pb_))
                    used_keys.add(key)
        for col, val, p in lit_preds:
            if id(p) not in consumed:
                remaining.append(p)

        per_col = {}          # colname -> (sel, bucketset or None)
        prod = 1.0
        for p in remaining:
            r = self._one_pred(ts, p, schema)
            if r is None:
                prod *= 0.25
                continue
            sel, colname, bset = r
            if colname is not None and colname in per_col:
                old = per_col[colname]
                per_col[colname] = (old[0] * sel,
                                    _intersect(old[1], bset))
            else:
                per_col[colname] = (sel, bset)
            prod *= sel
            prod = min(1.0, max(EPS, prod))
        corr = 1.0
        if self.use_correlation and len(per_col) >= 2:
            names = list(per_col)
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    ps = ts.pairs.get(frozenset((names[i], names[j])))
                    if ps is None or not ps.joint or ps.hot:
                        continue
                    if names[i] == ps.a:
                        pa, set_a = per_col[ps.a]
                        pb, set_b = per_col[ps.b]
                    else:
                        pa, set_a = per_col[ps.b]
                        pb, set_b = per_col[ps.a]
                    pj = self._pair_prob(ps, set_a, set_b)
                    denom = pa * pb
                    if denom > EPS and pj is not None and pj > 0:
                        corr *= min(1e4, max(1e-4, pj / denom))
        total = min(1.0, max(EPS, prod * corr))
        if hot_sel is not None:
            total = min(1.0, max(EPS, hot_sel)) * total
        return total

    def _pair_prob(self, ps, set_a, set_b):
        """P(bucket_a in set_a AND bucket_b in set_b) from joint matrix."""
        if not ps.joint:
            return None
        total = sum(sum(r) for r in ps.joint)
        if total == 0:
            return None
        if set_a is None or set_b is None:
            return None
        s = 0
        for i in set_a:
            row = ps.joint[i] if i < len(ps.joint) else ()
            for j in set_b:
                if j < len(row):
                    s += row[j]
        return s / total

    def _one_pred(self, ts, e, schema):
        if isinstance(e, A.Un):
            inner = self._one_pred(ts, e.e, schema)
            if e.op == "ISNULL":
                col = _col_of(e.e)
                if col:
                    cstats = self._cstats(ts, col, schema)
                    if cstats:
                        frac = (cstats.nulls / cstats.n) if cstats.n else 0.0
                        return (max(EPS, frac), col[1], None)
                return (0.01, None, None)
            if e.op == "ISNOTNULL":
                col = _col_of(e.e)
                if col:
                    cstats = self._cstats(ts, col, schema)
                    if cstats:
                        frac = 1 - (cstats.nulls / cstats.n if cstats.n else 0)
                        return (frac, col[1], None)
                return (0.99, None, None)
            if e.op == "NOT" and inner is not None:
                return (max(EPS, 1 - inner[0]), inner[1],
                        _complement(inner[2]))
            return None
        if isinstance(e, A.Bin) and e.op in ("=", "<", "<=", ">", ">=", "<>"):
            lit = e.r if isinstance(e.r, A.Lit) else \
                (e.l if isinstance(e.l, A.Lit) else None)
            if lit is None or lit.val is None:
                return (0.25 if e.op != "=" else EPS, None, None)
            col = e.l if isinstance(e.l, A.Col) else \
                (e.r if isinstance(e.r, A.Col) else None)
            if col is None:
                return (0.25, None, None)
            cs = self._cstats(ts, (col.qual, col.name), schema)
            if cs is None:
                return (0.25, None, None)
            v = lit.val
            op = e.op if isinstance(e.l, A.Col) else _flip(e.op)
            return self._sel_on_stats(cs, op, v)
        if isinstance(e, A.Like):
            return (0.1, None, None)
        return None

    def _cstats(self, ts, colref, schema):
        qual, name = colref
        hits = [(a, c) for (a, c) in schema if c == name and
                (qual is None or a == qual)]
        if len(hits) != 1:
            return None
        return ts.cols.get(name)

    def _sel_on_stats(self, cs, op, v):
        if cs.kind == "cat":
            n = max(1, sum(cs.freq.values()))
            if op == "=":
                f = cs.freq.get(v, 0) / n
                return (max(EPS, f), cs.name, {v})
            if op == "<>":
                f = 1 - cs.freq.get(v, 0) / n
                return (min(1 - EPS, f), cs.name, None)
            keys = sorted(k for k in cs.freq if isinstance(k, (int, float)) ==
                          isinstance(v, (int, float)))
            sat = [k for k in keys if _cmp_ok(k, op, v)]
            f = sum(cs.freq[k] for k in sat) / n
            return (min(1 - EPS, max(EPS, f)), cs.name, set(sat))
        if cs.kind == "hist":
            b = _bucket_of(cs.edges, v)
            total = max(1, sum(cs.counts))
            if b is None:
                below = v < cs.edges[0]
                if op == "=":
                    return (EPS, cs.name, None)
                if op in ("<", "<="):
                    return ((1.0 if below else EPS), cs.name, None)
                return ((EPS if below else 1.0), cs.name, None)
            if op == "=":
                per_bin_ndv = max(1.0, cs.ndv / max(1, len(cs.counts)))
                f = (cs.counts[b] / total) / per_bin_ndv
                return (max(EPS, min(1 - EPS, f)), cs.name, {b})
            lo_frac = sum(cs.counts[:b]) / total
            hi_frac = sum(cs.counts[:b + 1]) / total
            mid = (lo_frac + hi_frac) / 2
            if op in ("<", "<="):
                return (min(1 - EPS, max(EPS, mid)), cs.name,
                        set(range(b)) | ({b} if op == "<=" else set()))
            f = 1 - mid
            return (min(1 - EPS, max(EPS, f)), cs.name,
                    set(range(b + 1, PAIR_BINS)) |
                    ({b} if op == ">=" else set()))
        return (1.0 / max(2, cs.ndv), cs.name, None)

    # ---------- whole-tree estimation ----------

    def estimate(self, node: LNode, alias_map=None):
        """Annotate est_rows bottom-up. Returns est of root."""
        if alias_map is None:
            alias_map = {}
        t = type(node)
        if t is Rel:
            ts = self.tstats[node.table]
            node.est_rows = float(ts.nrows)
            newmap = dict(alias_map)
            newmap[node.alias] = node.table
            node.est_rows_ts = ts
            return node.est_rows, newmap
        if t is LFilter:
            card, amap = self.estimate(node.children[0], alias_map)
            # attribute single-table preds when all cols belong to one alias
            singles = {}
            multi = []
            for c in _conj(node.pred):
                al = _sole_alias(c, node.children[0].schema)
                if al is None:
                    multi.append(c)
                else:
                    singles.setdefault(al, []).append(c)
            est = card
            for al, preds in singles.items():
                tbl = amap.get(al)
                if tbl is None:
                    continue
                ts = self.tstats[tbl]
                sub_schema = [(a, c) for (a, c) in node.children[0].schema if a == al]
                est *= self.filter_sel(ts, preds, sub_schema)
            for c in multi:
                est *= 0.25
            node.est_rows = max(0.0, est)
            return node.est_rows, amap
        if t is LJoin:
            lc, lam = self.estimate(node.children[0], alias_map)
            rc, ram = self.estimate(node.children[1], alias_map)
            amap = dict(lam)
            amap.update(ram)
            equi, resid = _split_join_cond(node.cond, node.schema)
            inner = lc * rc
            semi_key_ndv = None
            seen_pairs = set()
            for (la, ln_, ra, rn_) in equi:
                key = frozenset(((la, ln_), (ra, rn_)))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                tl = self.tstats.get(amap.get(la))
                tr = self.tstats.get(amap.get(ra))
                ndl = float(tl.cols[ln_].ndv) if tl and ln_ in tl.cols else max(2.0, lc)
                ndr = float(tr.cols[rn_].ndv) if tr and rn_ in tr.cols else max(2.0, rc)
                sel = 1.0 / max(ndl, ndr)
                inner *= min(1.0, max(EPS, sel))
                semi_key_ndv = (ndl, ndr)
            inner *= 0.25 ** len(resid)
            if node.kind == "INNER":
                inner = min(inner, max(lc, rc))
                node.est_rows = max(1.0, inner)
            elif node.kind == "LEFT":
                node.est_rows = max(lc, inner)
            elif node.kind == "SEMI":
                if semi_key_ndv:
                    ndl, ndr = semi_key_ndv
                    node.est_rows = lc * min(1.0, ndr / max(1.0, ndl))
                else:
                    node.est_rows = lc * 0.5
            elif node.kind == "ANTI":
                if semi_key_ndv:
                    ndl, ndr = semi_key_ndv
                    node.est_rows = lc * max(EPS, 1 - min(1.0, ndr / max(1.0, ndl)))
                else:
                    node.est_rows = lc * 0.5
            else:
                node.est_rows = max(1.0, inner)
            return node.est_rows, amap
        if t is LAgg:
            card, amap = self.estimate(node.children[0], alias_map)
            if not node.group_exprs:
                node.est_rows = 1.0
                return 1.0, amap
            g = 1.0
            for ge in node.group_exprs:
                col = ge if isinstance(ge, A.Col) else None
                ndv = None
                if col is not None:
                    tbl = amap.get(col.qual)
                    ts = self.tstats.get(tbl) if tbl else None
                    if ts and col.name in ts.cols:
                        ndv = ts.cols[col.name].ndv
                g *= max(2.0, float(ndv)) if ndv else 10.0
            node.est_rows = max(1.0, min(card, g))
            return node.est_rows, amap
        if t in (LOutput,):
            card, amap = self.estimate(node.children[0], alias_map)
            node.est_rows = card
            return card, amap
        if t in (LExists, LCmpSubq):
            card, amap = self.estimate(node.children[0], alias_map)
            if type(node) is LExists:
                if node.kind == "exists":
                    card *= 0.5 if node.negated is False else 1.0
                elif node.kind == "notin":
                    card *= 0.9
                else:
                    card *= 0.5
            else:
                card *= 0.33
            node.est_rows = card
            return card, amap
        raise ValueError(f"cannot estimate {node!r}")


def _conj(e):
    if isinstance(e, A.Bin) and e.op == "AND":
        return _conj(e.l) + _conj(e.r)
    return [] if e is None else [e]


def _eq_col_val(e):
    """Return (colname, litval) for `col = literal` preds, else (None, None)."""
    if isinstance(e, A.Bin) and e.op == "=":
        if isinstance(e.l, A.Col) and isinstance(e.r, A.Lit) and e.r.val is not None:
            return e.l.name, e.r.val
        if isinstance(e.r, A.Col) and isinstance(e.l, A.Lit) and e.l.val is not None:
            return e.r.name, e.l.val
    return None, None


def _col_of(e):
    if isinstance(e, A.Col):
        return (e.qual, e.name)
    return None


def _flip(op):
    return {"<": ">", "<=": ">=", ">": "<", ">=": "<="}.get(op, op)


def _cmp_ok(a, op, b):
    return {"=": a == b, "<": a < b, "<=": a <= b, ">": a > b,
            ">=": a >= b, "<>": a != b}[op]


def _intersect(s1, s2):
    if s1 is None or s2 is None:
        return None if (s1 is None and s2 is None) else (s1 or s2)
    return s1 & s2


def _complement(s):
    if s is None:
        return None
    return set(range(PAIR_BINS)) - s


def _sole_alias(e, schema):
    refs = set()

    def w(x):
        if isinstance(x, A.Col):
            refs.add(x.qual or next((a for a, c in schema if c == x.name), None))
        elif isinstance(x, A.Bin):
            w(x.l)
            w(x.r)
        elif isinstance(x, A.Un):
            w(x.e)
        elif isinstance(x, A.Like):
            w(x.e)
    w(e)
    if None in refs or len(refs) != 1:
        return None
    return next(iter(refs))


def _split_join_cond(cond, schema):
    """-> (equi pairs [(lalias,lcol,ralias,rcol)], residuals[])"""
    equi, resid = [], []
    for c in _conj(cond):
        if isinstance(c, A.Bin) and c.op == "=" and \
                isinstance(c.l, A.Col) and isinstance(c.r, A.Col):
            la = c.l.qual or _alias_for(c.l.name, schema)
            ra = c.r.qual or _alias_for(c.r.name, schema)
            if la and ra and la != ra:
                equi.append((la, c.l.name, ra, c.r.name))
                continue
        equi_is = False
        if isinstance(c, A.Bin) and c.op == "=":
            for x, y in ((c.l, c.r), (c.r, c.l)):
                if isinstance(x, A.Col) and isinstance(y, A.Col):
                    equi.append((x.qual or _alias_for(x.name, schema), x.name,
                                 y.qual or _alias_for(y.name, schema), y.name))
                    equi_is = True
                    break
        if not equi_is:
            resid.append(c)
    return equi, resid


def _alias_for(name, schema):
    hits = [a for a, c in schema if c == name]
    return hits[0] if len(hits) == 1 else None
