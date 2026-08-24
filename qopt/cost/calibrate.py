from __future__ import annotations
import math
import random
import time

from ..exec.engine import Database, Scan, Filter, HashJoin, NestedLoopJoin, \
    SortOp, Aggregate, Project, MergeJoin, IndexScan, Table, execute
from ..exec import expr as X
from ..sql import ast as A
from .model import CostConsts


def _run_excl(build):
    op = build()
    execute(None, op)
    return _excl(op), op.n_out


def _excl(op):
    op.finalize_times()
    return op.t_excl


def _mk_table(name, n, rnd, unique_key=False, dom=16):
    if unique_key:
        keys = list(range(n))
        rnd.shuffle(keys)
        rows = [(keys[i], i % 97) for i in range(n)]
    else:
        rows = [(rnd.randrange(dom), rnd.randrange(dom)) for _ in range(n)]
    return Table(name, ["c0", "c1"], rows)


def _fit_through_origin(pairs):
    num = sum(x * y for x, y in pairs)
    den = sum(x * x for x, _ in pairs)
    return num / den if den > 0 else 1e-7


def _solve2(rows):
    """least squares for t = a*x + b*y"""
    XtX = [[0.0, 0.0], [0.0, 0.0]]
    Xty = [0.0, 0.0]
    for x, y, t in rows:
        XtX[0][0] += x * x
        XtX[0][1] += x * y
        XtX[1][0] += y * x
        XtX[1][1] += y * y
        Xty[0] += x * t
        Xty[1] += y * t
    det = XtX[0][0] * XtX[1][1] - XtX[0][1] * XtX[1][0]
    if abs(det) < 1e-40:
        return 1e-7, 1e-7
    a = (Xty[0] * XtX[1][1] - Xty[1] * XtX[0][1]) / det
    b = (XtX[0][0] * Xty[1] - XtX[1][0] * Xty[0]) / det
    return max(1e-9, a), max(1e-9, b)


def calibrate(verbose=True) -> tuple[CostConsts, dict]:
    rnd = random.Random(42)
    db = Database()
    consts = {}

    def add(name, tbl):
        db.tables[name] = tbl
        return name

    sizes = [2000, 8000, 20000, 50000]
    for n in sizes:
        add(f"t{n}", _mk_table(f"t{n}", n, rnd, unique_key=False, dom=max(16, n // 2)))

    # ---- scan ----
    obs = []
    for n in sizes:
        t, _ = _run_excl(lambda n=n: Scan(db.get(f"t{n}"), "t"))
        obs.append((n, t))
    consts["scan_row"] = _fit_through_origin(obs)

    # ---- filter ----
    obs = []
    for n in sizes:
        sch = [("t", "c0"), ("t", "c1")]
        pred = X.compile_expr(A.Bin("<", A.Col("c0"), A.Lit(n // 2)), sch)

        def build(n=n, pred=pred):
            return Filter(Scan(db.get(f"t{n}"), "t"), pred)
        t, _ = _run_excl(build)
        obs.append((n, t))
    resid = [(n, max(0.0, t - consts["scan_row"] * n)) for n, t in obs]
    consts["filter_row"] = _fit_through_origin(resid)

    # ---- sort ----
    obs = []
    for n in [1000, 4000, 12000, 30000]:
        srcname = max((k for k in ("t1000", "t4000", "t20000", "t50000")),
                      key=lambda k: min(int(k[1:]), n)) if False else None
        src = db.get("t50000") if n > 20000 else db.get("t20000")
        srt = SortOp(Scan(src, "t"), [(lambda r: r[0], False)])
        # measure on exact-size tables for linearity
        add(f"srt{n}", _mk_table(f"srt{n}", n, rnd, unique_key=True))
        srt = SortOp(Scan(db.get(f"srt{n}"), "t"), [(lambda r: r[0], False)])
        t, _ = _run_excl(lambda s=srt: s)
        obs.append((n * math.log2(max(2, n)), t))
    consts["sort_elem_log"] = _fit_through_origin(obs)

    # ---- project/out row ----
    add("projT", _mk_table("projT", 30000, rnd, unique_key=True))
    sch = [("t", "c0"), ("t", "c1")]

    def build_pr():
        return Project(Scan(db.get("projT"), "t"),
                       [X.compile_expr(A.Col("c0"), sch)], [("o", "c0")])
    t, out = _run_excl(build_pr)
    consts["out_row"] = _fit_through_origin([(30000, t)])

    # ---- hash join: isolate build/probe with unique keys ----
    obs = []
    for nl_, nr_ in [(1000, 1000), (4000, 2000), (2000, 8000), (8000, 8000),
                     (16000, 4000)]:
        L = _mk_table(f"hL{nl_}x{nr_}", nl_, rnd, unique_key=True)
        R = _mk_table(f"hR{nl_}x{nr_}", nr_, rnd, unique_key=True)
        add(L.name, L)
        add(R.name, R)
        hj = HashJoin(Scan(L, "l"), Scan(R, "r"), [0], [0])
        t, out = _run_excl(lambda h=hj: h)
        obs.append((nr_, nl_, t - consts["out_row"] * out))
    hb, hp = _solve2([(x, y, tt) for x, y, tt in obs])
    consts["hash_build_row"], consts["hash_probe_row"] = hb, hp

    # ---- nested loop ----
    obs_nl = []
    for nl_, nr_ in [(60, 60), (150, 90), (90, 180), (200, 200), (120, 240)]:
        L = _mk_table(f"nL{nl_}x{nr_}", nl_, rnd, dom=25)
        R = _mk_table(f"nR{nl_}x{nr_}", nr_, rnd, dom=25)
        add(L.name, L)
        add(R.name, R)
        cond = X.compile_expr(A.Bin("=", A.Col("c0", "l"), A.Col("c0", "r")),
                              [("l", "c0"), ("l", "c1"), ("r", "c0"), ("r", "c1")])
        nj = NestedLoopJoin(Scan(L, "l"), Scan(R, "r"), cond)
        t, out = _run_excl(lambda n=nj: n)
        obs_nl.append((nl_ * nr_, t - consts["out_row"] * out))
    consts["nl_pair"] = _fit_through_origin(obs_nl)

    # ---- merge join (inputs pre-sorted by construction; no Sort nodes) ----
    obs_mj = []

    def mk_sorted(name, n):
        step = max(1, (10 ** 7) // max(1, n))
        return Table(name, ["c0", "c1"], [(i * step + i % 3, 0) for i in range(n)])
    for nl_, nr_ in [(1000, 1000), (4000, 2000), (2000, 6000), (6000, 6000)]:
        La = mk_sorted(f"mA{nl_}x{nr_}", nl_)
        Ra = mk_sorted(f"mB{nl_}x{nr_}", nr_)
        add(La.name, La)
        add(Ra.name, Ra)
        mj = MergeJoin(Scan(La, "l"), Scan(Ra, "r"), [0], [0])
        t, out = _run_excl(lambda m=mj: m)
        obs_mj.append((nl_ + nr_, t - consts["out_row"] * out))
    consts["merge_row"] = _fit_through_origin(obs_mj)

    # ---- aggregate: two unknowns via configs with different group counts ----
    obs_ag = []
    for n, dom in [(8000, 8), (8000, 2000), (24000, 30), (24000, 6000),
                   (12000, 120)]:
        T = _mk_table(f"ag{n}d{dom}", n, rnd, dom=dom)
        add(T.name, T)
        gsch = [("t", "c0"), ("t", "c1")]
        ag = Aggregate(Scan(T, "t"), [X.compile_expr(A.Col("c0"), gsch)], ["g"],
                       [("SUM", X.compile_expr(A.Col("c1"), gsch), False)], ["s"])
        t, groups = _run_excl(lambda a=ag: a)
        obs_ag.append((n, groups, t - consts["out_row"] * groups))
    ai, agc = _solve2(obs_ag)
    consts["agg_in_row"], consts["agg_group_out"] = ai, agc

    # ---- index probe ----
    T = _mk_table("idxT", 20000, rnd, unique_key=True)
    add("idxT", T)
    T.ensure_index("c0", "hash")   # exclude index BUILD from probe timing
    probe_vals = [rnd.randrange(20000) for _ in range(50)]

    def build_idx():
        return IndexScan(T, "t", "c0", lambda: iter(probe_vals))
    t, matches = _run_excl(build_idx)
    per_probe = t / len(probe_vals)
    consts["index_match"] = 1.5e-7
    consts["index_probe"] = max(2e-7, per_probe - consts["index_match"])

    c = CostConsts(**consts)
    if verbose:
        print("calibrated constants:")
        for k, v in consts.items():
            print(f"  {k:18s} {v:.3e}")
    return c, {"samples": len(consts)}
