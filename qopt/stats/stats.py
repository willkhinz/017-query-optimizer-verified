from __future__ import annotations
import math
from dataclasses import dataclass, field

HIST_BINS = 64
PAIR_BINS = 16


@dataclass
class ColumnStats:
    name: str
    n: int = 0
    nulls: int = 0
    ndv: int = 0
    min_v: object = None
    max_v: object = None
    kind: str = "flat"            # 'cat' | 'hist' | 'flat'
    freq: dict = field(default_factory=dict)   # cat: value -> count
    edges: list = field(default_factory=list)  # hist: HIST_BINS+1 boundaries
    counts: list = field(default_factory=list) # hist: per-bin row counts


@dataclass
class PairStats:
    a: str
    b: str
    edges_a: list = field(default_factory=list)
    edges_b: list = field(default_factory=list)
    joint: list = field(default_factory=list)   # PAIR_BINS x PAIR_BINS counts
    hot: dict = field(default_factory=dict)     # (val_a,val_b) -> count (exact joint)
    nmi: float = 0.0


@dataclass
class TableStats:
    name: str
    nrows: int = 0
    cols: dict = field(default_factory=dict)
    pairs: dict = field(default_factory=dict)  # frozenset(colA,colB) -> PairStats


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _col_stats(name, vals) -> ColumnStats:
    cs = ColumnStats(name=name)
    nonnull = [v for v in vals if v is not None]
    cs.n = len(vals)
    cs.nulls = len(vals) - len(nonnull)
    cs.ndv = len(set(nonnull))
    if not nonnull:
        return cs
    if _is_num(nonnull[0]):
        vs = sorted(nonnull)
        cs.min_v, cs.max_v = vs[0], vs[-1]
        if cs.ndv <= 32:
            cs.kind = "cat"
            for v in nonnull:
                cs.freq[v] = cs.freq.get(v, 0) + 1
        elif _all_num(vs):
            cs.kind = "hist"
            cs.edges = _quantile_edges(vs, HIST_BINS)
            cs.counts = _bin_counts(vs, cs.edges)
        return cs
    # strings / other
    if cs.ndv <= 32:
        cs.kind = "cat"
        for v in nonnull:
            cs.freq[v] = cs.freq.get(v, 0) + 1
    return cs


def _all_num(vs):
    return all(_is_num(v) for v in vs)


def _quantile_edges(sorted_vals, bins):
    n = len(sorted_vals)
    edges = []
    for k in range(bins + 1):
        i = min(n - 1, k * n // bins)
        edges.append(sorted_vals[i])
    edges[-1] = math.nextafter(edges[-1], math.inf)
    return edges


def _bucket_of(edges, v):
    lo, hi = 0, len(edges) - 2
    if v < edges[0] or v >= edges[-1]:
        return None
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if edges[mid] <= v:
            lo = mid
        else:
            hi = mid - 1
    return lo


def _bin_counts(sorted_vals, edges):
    counts = [0] * (len(edges) - 1)
    for v in sorted_vals:
        b = _bucket_of(edges, v)
        if b is not None:
            counts[b] += 1
    return counts


def _bin_col(values, edges):
    out = []
    for v in values:
        out.append(_bucket_of(edges, v) if v is not None else None)
    return out


def _nmi(ba, bb):
    """Normalized mutual information over paired bucket labels (None skipped)."""
    pairs = [(a, b) for a, b in zip(ba, bb) if a is not None and b is not None]
    n = len(pairs)
    if n == 0:
        return 0.0
    ja, jb = {}, {}
    jnt = {}
    for a, b in pairs:
        ja[a] = ja.get(a, 0) + 1
        jb[b] = jb.get(b, 0) + 1
        jnt[(a, b)] = jnt.get((a, b), 0) + 1
    mi = 0.0
    for (a, b), c in jnt.items():
        p = c / n
        mi += p * math.log(p / ((ja[a] / n) * (jb[b] / n)))
    ha = -sum((c / n) * math.log(c / n) for c in ja.values())
    hb = -sum((c / n) * math.log(c / n) for c in jb.values())
    denom = min(ha, hb)
    return mi / denom if denom > 1e-12 else 0.0


def analyze_table(table, max_pairs=6, nmi_threshold=0.20) -> TableStats:
    ts = TableStats(name=table.name, nrows=len(table.rows))
    for ci, cname in enumerate(table.cols):
        ts.cols[cname] = _col_stats(cname, [r[ci] for r in table.rows])
    # candidate numeric-ish columns for pair detection
    cand = [c for c in ts.cols.values()
            if c.kind in ("hist", "cat") and 1 < c.ndv < max(8, ts.nrows)]
    scored = []
    cache = {}
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            a, b = cand[i], cand[j]
            ia = table.cols.index(a.name)
            ib = table.cols.index(b.name)
            va = [r[ia] for r in table.rows]
            vb = [r[ib] for r in table.rows]
            if a.kind == "hist":
                ea = _quantile_edges(sorted(x for x in va if x is not None), PAIR_BINS)
            else:
                ea = None
            if b.kind == "hist":
                eb = _quantile_edges(sorted(x for x in vb if x is not None), PAIR_BINS)
            else:
                eb = None
            ba = _bin_col(va, ea) if ea is not None else \
                [None if x is None else x for x in va]
            bb = _bin_col(vb, eb) if eb is not None else \
                [None if x is None else x for x in vb]
            score = _nmi(ba, bb)
            if score >= nmi_threshold:
                scored.append((score, a.name, b.name, ea, eb, ba, bb))
    scored.sort(reverse=True, key=lambda t: t[0])
    kept = 0
    for score, an, bn, ea, eb, ba, bb in scored:
        if kept >= max_pairs:
            break
        ka = ts.cols[an].kind
        kb = ts.cols[bn].kind
        if ka != kb:
            continue  # mixed granularity joints are unreliable; skip
        kept += 1
        ps = PairStats(a=an, b=bn, nmi=score)
        if ea is not None:
            ps.edges_a = ea
        if eb is not None:
            ps.edges_b = eb
        joint = [[0] * PAIR_BINS for _ in range(PAIR_BINS)]
        idx_a = {v: k for k, v in enumerate(sorted({x for x in ba if x is not None}))} \
            if ea is None else None
        idx_b = {v: k for k, v in enumerate(sorted({x for x in bb if x is not None}))} \
            if eb is None else None
        ka = PAIR_BINS if ea is None else PAIR_BINS
        for xa, xb in zip(ba, bb):
            if xa is None or xb is None:
                continue
            ii = xa if ea is not None else idx_a[xa]
            jj = xb if eb is not None else idx_b[xb]
            if ii < PAIR_BINS and jj < PAIR_BINS:
                joint[ii][jj] += 1
        ps.joint = joint
        # exact hot-pair table for strongly dependent, low-cardinality-domain pairs
        if score >= 0.45:
            ia = table.cols.index(an)
            ib = table.cols.index(bn)
            from collections import Counter
            cnt = Counter((r[ia], r[ib]) for r in table.rows
                          if r[ia] is not None and r[ib] is not None)
            cap = 20000
            for (va, vb), c in cnt.most_common(cap):
                ps.hot[(va, vb)] = c
        ts.pairs[frozenset((an, bn))] = ps
    return ts


def analyze_db(db, **kw) -> dict:
    return {name: analyze_table(t, **kw) for name, t in db.tables.items()}
