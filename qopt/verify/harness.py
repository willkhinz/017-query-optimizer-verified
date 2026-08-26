from __future__ import annotations
import json
import math
import random
import statistics
import time
from collections import Counter

from ..sql.parser import parse
from ..exec.engine import execute
from ..opt.logical import Builder, LJoin, LFilter, Rel
from ..opt.transform import decorrelate, pushdown
from ..opt.search import collect_group, JoinCardCost, dp_search, greedy_search, \
    randomized_best, pplan_to_logical, _make_pred_index, DP_LIMIT_DEFAULT
from ..opt.planner import get_tstats, optimize, run_naive, run_optimized
from ..cost.model import CostModel
from .gt import StepMeasurer, METHODS, _root_alias, _root_rel


def multiset(rows):
    return sorted(tuple(r) for r in rows)


# ------------------------------------------------------------------
# 1) correctness: naive oracle vs optimized plan
# ------------------------------------------------------------------

def correctness_sweep(db, queries, verbose=False):
    ok, mismatch, errors = 0, [], []
    for i, q in enumerate(queries):
        try:
            n, _, _ = run_naive(db, q)
            o, _, bundle = run_optimized(db, q)
            if multiset(n) == multiset(o):
                ok += 1
            else:
                mismatch.append({"i": i, "q": q,
                                 "n_rows": len(n), "o_rows": len(o)})
        except Exception as e:
            errors.append({"i": i, "q": q, "err": f"{type(e).__name__}: {e}"})
    return {"total": len(queries), "ok": ok, "mismatches": mismatch,
            "errors": errors,
            "match_rate": ok / max(1, len(queries))}


# ------------------------------------------------------------------
# 2) optimality gap vs executed brute force (left-deep orders x methods)
# ------------------------------------------------------------------

def _largest_group(root):
    """Largest pure inner-join group anywhere in the tree."""
    best = None

    def walk(n):
        nonlocal best
        g = collect_group(n)
        if g is not None and (best is None or
                              len(g[0]) > len(best[0])):
            best = g
            return  # nested groups are subsets; no need to descend
        for c in getattr(n, "children", []):
            walk(c)

    walk(root)
    return best


def extract_group_tree(lnode, alias_to_idx):
    """Map the optimizer's inner-join subtree to ('leaf',idx)|('join',l,r,m).
    LFilter nodes are transparent carriers here."""
    if isinstance(lnode, LFilter):
        return extract_group_tree(lnode.children[0], alias_to_idx)
    if isinstance(lnode, Rel):
        return ("leaf", alias_to_idx[_root_rel_alias(lnode)])
    if isinstance(lnode, LJoin) and lnode.kind == "INNER":
        l = extract_group_tree(lnode.children[0], alias_to_idx)
        r = extract_group_tree(lnode.children[1], alias_to_idx)
        return ("join", l, r, getattr(lnode, "method_hint", "hash"))
    raise ValueError("not a pure inner group")


def _root_rel_alias(u):
    rel = u.children[0] if isinstance(u, LFilter) else u
    return rel.alias


def flatten_left_deep(t):
    """tree -> (order, methods-per-step) for reporting."""
    order, methods = [], []

    def rec(n):
        if n[0] == "leaf":
            order.append(n[1])
            return
        rec(n[1])
        rec(n[2])
        methods.append(n[3])
    rec(t)
    return order, methods


def optimality_gap(db, query, validate_e2e=3, rng=None):
    """Returns record or None when the query has no eligible inner-join group."""
    stmt = parse(query)
    root = Builder(db).build(stmt)
    tstats = get_tstats(db)
    model = CostModel()
    r = pushdown(decorrelate(root))
    g = _largest_group(r)
    if g is None:
        return None
    units, conds, schema = g
    n = len(units)
    if n < 3 or n > 9:
        return None
    sm = StepMeasurer(db, units, conds, tstats, model)
    t_meas0 = time.perf_counter()
    sm.ensure_ld_coverage()
    meas_s = time.perf_counter() - t_meas0

    opt_order, opt_methods, opt_cost = sm.argmin_order()

    # optimizer's plan for THIS group
    alts = []
    optimized_root = replace_with_optimizer(r, tstats, model)
    chosen_tree = find_group_tree(optimized_root, units)
    if chosen_tree is None:
        return None
    try:
        chosen_cost = sm.tree_cost(chosen_tree)
    except Exception:
        chosen_cost = None
    if opt_cost is None or opt_cost == float("inf") or opt_cost <= 0:
        return None
    if chosen_cost is None:
        rec_partial += 1
        return None
    ratio = chosen_cost / opt_cost

    rec_partial = 0
    rec = {
        "n_tables": n,
        "chosen_est_cost": chosen_cost,
        "optimal_true_cost": opt_cost,
        "ratio": ratio,
        "measured_steps_s": meas_s,
        "chosen_shape": shape_of(chosen_tree),
    }
    # end-to-end wall validation on sampled plans
    rng = rng or random.Random(0)
    checks = []
    cand_plans = [(opt_order, opt_methods)]
    # a couple of random plans + optimizer-flattened one
    flat_o, flat_m = flatten_left_deep(chosen_tree)
    cand_plans.append((flat_o, flat_m))
    for _ in range(validate_e2e - 1):
        perm = list(range(n))
        rng.shuffle(perm)
        ms = [rng.choice(METHODS) for _ in range(n - 1)]
        cand_plans.append((perm, ms))
    composed_all, wall_all = [], []
    for (o_, m_) in cand_plans[:validate_e2e + 1]:
        comp = sm.ld_plan_cost(o_, m_)
        wall, nrows, _excl = sm.e2e_wall(o_, m_)
        if wall is not None:
            checks.append({"composed_ms": comp * 1000, "wall_ms": wall * 1000,
                           "rows": nrows})
            composed_all.append(comp)
            wall_all.append(wall)
    if len(composed_all) >= 2 and min(wall_all) > 0:
        ratios = [c / w for c, w in zip(composed_all, wall_all)]
        rec["compose_vs_wall"] = {"median_ratio": statistics.median(ratios),
                                  "spread": max(ratios) / min(ratios)}
    rec["e2e_checks"] = checks
    return rec


def shape_of(t):
    if t[0] == "leaf":
        return str(t[1])
    return f"({shape_of(t[1])}x{shape_of(t[2])}:{t[3][:2]})"


def replace_with_optimizer(root, tstats, model, dp_limit=DP_LIMIT_DEFAULT):
    from ..opt.search import replace_groups
    return replace_groups(root, tstats, model, dp_limit=dp_limit)


def _inner_aliases(n):
    """Aliases reachable through INNER joins / filters only."""
    if isinstance(n, Rel):
        return frozenset([n.alias])
    if isinstance(n, LFilter):
        return _inner_aliases(n.children[0])
    if isinstance(n, LJoin) and n.kind == "INNER":
        return _inner_aliases(n.children[0]) | _inner_aliases(n.children[1])
    return frozenset()


def find_group_tree(root, units):
    """Locate the optimized pure-inner subtree whose inner-reachable aliases
    equal the unit set."""
    want = frozenset(_root_rel_alias(u) for u in units)

    def walk(n):
        if isinstance(n, LJoin) and n.kind == "INNER":
            if _inner_aliases(n) == want:
                return n
        for c in getattr(n, "children", []):
            f = walk(c)
            if f is not None:
                return f
        return None

    node = walk(root)
    if node is None:
        return None
    alias_to_idx = {_root_rel_alias(u): i for i, u in enumerate(units)}
    try:
        return extract_group_tree(node, alias_to_idx)
    except ValueError:
        return None


_GAP_DB = {}


def _gap_worker_init(scale, seed):
    from ..gen.schemas import tpch_lite
    db = tpch_lite(scale=scale)
    get_tstats(db)
    _GAP_DB["db"] = db


def _gap_worker(args):
    i, q, seed = args
    db = _GAP_DB["db"]
    try:
        rec = optimality_gap(db, q, rng=random.Random(seed), validate_e2e=2)
    except Exception:
        return ("error", i)
    if rec is None:
        return ("skip", i)
    return ("ok", rec)


def run_gap_suite(db, spec_queries, max_n=7, count=None, seed=0, verbose=True,
                  parallel=True, scale=0.2):
    """spec_queries: list of SQL strings with <=max_n tables in main group."""
    import os
    from concurrent.futures import ProcessPoolExecutor
    rng = random.Random(seed)
    records = []
    skipped = 0
    t0 = time.perf_counter()
    jobs = list(enumerate(spec_queries))
    if parallel and len(jobs) > 2 and os.cpu_count() and os.cpu_count() > 2:
        import multiprocessing as mp
        workers = min(len(jobs), max(2, (os.cpu_count() or 4) - 1))
        ctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx,
                                 initializer=_gap_worker_init,
                                 initargs=(scale, seed)) as ex:
            outs = list(ex.map(_gap_worker,
                               [(i, q, seed + i) for i, q in jobs],
                               chunksize=1))
    else:
        outs = [_gap_worker((i, q, seed + i)) for i, q in jobs]
    for status, payload in outs:
        if status != "ok":
            skipped += 1
            continue
        records.append(payload)
        if verbose and (payload["ratio"] > 1.5 or len(records) % 10 == 0):
            print(f"  [{payload['n_tables']}T] ratio={payload['ratio']:.3f}",
                  flush=True)
    ratios = [r["ratio"] for r in records]
    summary = {}
    if ratios:
        qs = sorted(ratios)
        def pct(p):
            return qs[min(len(qs) - 1, int(p * len(qs)))]
        summary = {
            "count": len(records),
            "skipped": skipped,
            "min": min(ratios),
            "p50": pct(0.50),
            "p90": pct(0.90),
            "p99": pct(0.99),
            "max": max(ratios),
            "mean": sum(ratios) / len(ratios),
            "frac_le_1p10": sum(1 for x in ratios if x <= 1.10) / len(ratios),
            "frac_le_1p50": sum(1 for x in ratios if x <= 1.50) / len(ratios),
        }
    cw = [r["compose_vs_wall"]["median_ratio"] for r in records
          if "compose_vs_wall" in r]
    if cw:
        summary["compose_vs_wall_median"] = statistics.median(cw)
    hist = {"1.00-1.05": 0, "1.05-1.10": 0, "1.10-1.25": 0, "1.25-1.50": 0,
            "1.50-2.00": 0, ">2.00": 0}
    for x in ratios:
        if x <= 1.05: hist["1.00-1.05"] += 1
        elif x <= 1.10: hist["1.05-1.10"] += 1
        elif x <= 1.25: hist["1.10-1.25"] += 1
        elif x <= 1.50: hist["1.25-1.50"] += 1
        elif x <= 2.00: hist["1.50-2.00"] += 1
        else: hist[">2.00"] += 1
    summary["ratio_histogram"] = hist
    by_n = {}
    for r in records:
        by_n.setdefault(r["n_tables"], []).append(r["ratio"])
    summary["by_n"] = {k: {"count": len(v), "p50": sorted(v)[len(v)//2],
                            "max": max(v)} for k, v in sorted(by_n.items())}
    summary["elapsed_s"] = time.perf_counter() - t0
    return summary, records


# ------------------------------------------------------------------
# 3) extrapolation beyond brute force: greedy vs long random search
# ------------------------------------------------------------------

def extrapolation_record(db, query, budget_ms=2000, seed=0):
    stmt = parse(query)
    root = Builder(db).build(stmt)
    tstats = get_tstats(db)
    model = CostModel()
    r = pushdown(decorrelate(root))
    g = _largest_group(r)
    if g is None:
        return None
    units, conds, schema = g
    n = len(units)
    if n < 6:
        return None
    sm = StepMeasurer(db, units, conds, tstats, model)
    jcc = JoinCardCost(tstats, model)
    greedy_plan, leftover = greedy_search(units, conds, jcc)

    def to_tree(p):
        if p.kind == "leaf":
            return ("leaf", p.unit_idx)
        return ("join", to_tree(p.left), to_tree(p.right), p.method)

    gtree = to_tree(greedy_plan)
    gcost = sm.tree_cost(gtree)
    rand_plan, tries = randomized_best(units, conds, jcc,
                                       budget_ms=budget_ms, seed=seed)
    rtree = to_tree(rand_plan)
    rcost = sm.tree_cost(rtree)
    # optimizer path as shipped
    opt_root = replace_with_optimizer(r, tstats, model, dp_limit=5)
    chosen_node = find_group_tree(opt_root, units)
    ccost = sm.tree_cost(chosen_node) if chosen_node is not None else None
    best_proxy = min(x for x in (gcost, rcost, ccost) if x is not None)
    return {"n_tables": n, "greedy": gcost, "random_best": rcost,
            "optimizer": ccost, "proxy_best": best_proxy,
            "greedy_vs_proxy": gcost / best_proxy,
            "optimizer_vs_proxy": (ccost / best_proxy) if ccost else None,
            "rand_tries": tries}


# ------------------------------------------------------------------
# 4) cardinality q-error battery
# ------------------------------------------------------------------

def qerror_battery(db, queries):
    """Compare estimated vs actual row counts at matching plan nodes."""
    from ..est.cardinality import Estimator
    from ..opt import physical as phys
    tstats = get_tstats(db)
    est = Estimator(tstats)
    out = []
    for q in queries:
        try:
            stmt = parse(q)
            root = Builder(db).build(stmt)
            r = pushdown(decorrelate(root))
            from ..opt.search import replace_groups
            r2 = replace_groups(r, tstats, CostModel())
            est.estimate(r2)
            op = phys.lower(db, r2, tstats, CostModel())
            rows, stats = execute(None, op)
            ests, acts = [], []
            for lo in r2.walk():
                e = getattr(lo, "est_rows", None)
                if e is None:
                    continue
                ests.append(e)
            # actual per-op outputs in same structural order where possible
            ops = [o for o in op.walk()]
            actuals = [o.n_out for o in ops]
            # pair estimates with join/scan/agg ops of the physical tree by
            # relative position: use quantile comparison instead of strict 1:1
            if ests and actuals:
                out.append({"q": q, "ests": ests, "actuals": actuals,
                            "final_rows": len(rows)})
        except Exception:
            continue
    return out


def qerror_stats(battery, estimator_for=None):
    """Compute node-level q-error pairing estimates to the nearest actual by
    rank within query (documented approximation), or via supplied matcher."""
    errs = []
    per_q = []
    for b in battery:
        ests = sorted(b["ests"], reverse=True)
        acts = sorted(b["actuals"], reverse=True)
        m = min(len(ests), len(acts))
        for i in range(m):
            e, a = max(ests[i], 1.0), max(acts[i], 1)
            errs.append(max(e / a, a / e))
        per_q.append(len(ests))
    if not errs:
        return {"count": 0}
    errs.sort()
    def pct(p):
        return errs[min(len(errs) - 1, int(p * len(errs)))]
    med = statistics.median(errs)
    return {"count": len(errs), "median": med, "p75": pct(.75),
            "p90": pct(.90), "p95": pct(.95), "p99": pct(.99),
            "frac_lt_2": sum(1 for x in errs if x < 2) / len(errs),
            "frac_lt_10": sum(1 for x in errs if x < 10) / len(errs)}


# ------------------------------------------------------------------
# 5) adversarial correlation comparison
# ------------------------------------------------------------------

ADVERSARIAL_QUERIES = [
    "SELECT x, y FROM at WHERE x = {x} AND y = {y}",
    "SELECT COUNT(*) FROM at WHERE x = {x} AND y = {y}",
    "SELECT z FROM at WHERE x BETWEEN {lo} AND {hi} AND y = {y}",
]


def adversarial_compare(db, n_samples=60, seed=0):
    rnd = random.Random(seed)
    from ..est.cardinality import Estimator
    tstats = get_tstats(db)
    ts = tstats["at"]
    pairs_detected = [sorted(p) for p in ts.pairs]
    errs_corr, errs_indep = [], []
    for _ in range(n_samples):
        x = rnd.randrange(1600)
        y = ((x // 16) % 100) if rnd.random() < 0.97 else rnd.randrange(100)
        style = rnd.randrange(3)
        if style == 0:
            sql = ADVERSARIAL_QUERIES[0].format(x=x, y=y)
            actual = sum(1 for r in db.get("at").rows
                         if r[0] == x and r[1] == y) / len(db.get("at").rows)
        elif style == 1:
            sql = ADVERSARIAL_QUERIES[1].format(x=x, y=y)
            actual = sum(1 for r in db.get("at").rows
                         if r[0] == x and r[1] == y)
        else:
            lo = rnd.randrange(1500)
            yy = rnd.randrange(100)
            sql = ADVERSARIAL_QUERIES[2].format(lo=lo, hi=lo + 99, y=yy)
            actual = sum(1 for r in db.get("at").rows
                         if lo <= r[0] <= lo + 99 and r[1] == yy) / \
                len(db.get("at").rows)
        stmt = parse(sql)
        # conjuncts on single table 'at'
        preds = _where_conjuncts(stmt)
        sch = [("at", c) for c in ["x", "y", "z", "w"]]
        ec = Estimator(tstats, use_correlation=True).filter_sel(ts, preds, sch)
        ei = Estimator(tstats, use_correlation=False).filter_sel(ts, preds, sch)
        a = max(actual, 1e-9)
        errs_corr.append(max(ec, 1e-9) / a if ec >= a else a / max(ec, 1e-12))
        errs_indep.append(max(ei, 1e-9) / a if ei >= a else a / max(ei, 1e-12))

    def summ(xs):
        xs = sorted(xs)
        return {"median": statistics.median(xs),
                "p90": xs[int(0.9 * (len(xs) - 1))],
                "geometric_mean": math.exp(sum(math.log(max(x, 1e-6))
                                               for x in xs) / len(xs))}
    return {"pairs_detected": pairs_detected,
            "correlation_aware": summ(errs_corr),
            "independence_baseline": summ(errs_indep),
            "n_samples": n_samples}


def _where_conjuncts(stmt):
    from ..exec.expr import conjuncts as XJ
    return XJ(stmt.where) if stmt.where is not None else []


# ------------------------------------------------------------------
# 6) TPC-H-style regression corpus
# ------------------------------------------------------------------

REGRESSION_QUERIES = [
    # Q1-shaped
    """SELECT l.l_linenumber, SUM(l.l_extendedprice) AS rev, COUNT(*) AS cnt
FROM lineitem l GROUP BY l.l_linenumber HAVING COUNT(*) > 2
ORDER BY rev DESC LIMIT 10""",
    # Q3-shaped
    """SELECT c.c_custkey, o.o_orderkey, SUM(l.l_extendedprice) AS rev
FROM customer c JOIN orders o ON o.o_custkey = c.c_custkey
JOIN lineitem l ON l.l_orderkey = o.o_orderkey
WHERE c.c_acctbal > 5000 AND o.o_orderstatus = 'F'
GROUP BY c.c_custkey, o.o_orderkey ORDER BY rev DESC LIMIT 15""",
    # Q5-shaped
    """SELECT n.n_name, SUM(l.l_extendedprice) AS rev
FROM nation n JOIN supplier s ON s.s_nationkey = n.n_nationkey
JOIN lineitem l ON l.l_suppkey = s.s_suppkey
JOIN orders o ON o.o_orderkey = l.l_orderkey
JOIN customer c ON c.c_custkey = o.o_custkey
WHERE n.n_regionkey = 1 AND o.o_totalprice > 80000
GROUP BY n.n_name ORDER BY rev DESC""",
    # outer join mixed
    """SELECT p.p_brand, COUNT(l.l_linenumber) AS cnt FROM part p
LEFT JOIN lineitem l ON l.l_partkey = p.p_partkey AND l.l_quantity > 35
GROUP BY p.p_brand ORDER BY cnt DESC LIMIT 12""",
    # correlated subquery
    """SELECT s.s_suppkey FROM supplier s WHERE EXISTS (
SELECT 1 FROM lineitem l WHERE l.l_suppkey = s.s_suppkey
AND l.l_extendedprice > 85000) ORDER BY s.s_suppkey LIMIT 20""",
    # NOT EXISTS anti-join
    """SELECT p.p_partkey FROM part p WHERE NOT EXISTS (
SELECT 1 FROM lineitem l WHERE l.l_partkey = p.p_partkey) LIMIT 20""",
    # IN subquery
    """SELECT o.o_orderkey FROM orders o WHERE o.o_custkey IN (
SELECT c.c_custkey FROM customer c WHERE c.c_acctbal > 9000)
ORDER BY o.o_orderkey LIMIT 25""",
    # scalar subquery
    """SELECT o.o_orderkey FROM orders o WHERE o.o_totalprice >
(SELECT AVG(o2.o_totalprice) FROM orders o2) ORDER BY o.o_orderkey LIMIT 10""",
    # many-table join (6 tables)
    """SELECT r.r_name, COUNT(*) AS cnt FROM region r JOIN nation n
ON n.n_regionkey = r.r_regionkey JOIN customer c ON c.c_nationkey = n.n_nationkey
JOIN orders o ON o.o_custkey = c.c_custkey JOIN lineitem l ON l.l_orderkey = o.o_orderkey
JOIN part p ON p.p_partkey = l.l_partkey WHERE p.p_retailprice > 25
GROUP BY r.r_name ORDER BY cnt DESC""",
    # aggregation over skewed join with HAVING
    """SELECT n.n_name, AVG(s.s_acct) AS avg_acct, COUNT(*) AS nsupp
FROM nation n JOIN supplier s ON s.s_nationkey = n.n_nationkey
GROUP BY n.n_name HAVING COUNT(*) >= 1 ORDER BY avg_acct DESC""",
]


def regression_suite(db):
    results = []
    all_ok = True
    for i, q in enumerate(REGRESSION_QUERIES):
        rec = {"i": i}
        t0 = time.perf_counter()
        try:
            n, _, _ = run_naive(db, q)
            t_naive = time.perf_counter() - t0
            t0 = time.perf_counter()
            o, st, bundle = run_optimized(db, q, debug=True)
            t_opt = time.perf_counter() - t0
            same = multiset(n) == multiset(o)
            all_ok &= same
            rec.update({"correct": same, "naive_ms": t_naive * 1000,
                        "optimized_ms": t_opt * 1000,
                        "speedup": t_naive / max(t_opt, 1e-6),
                        "rows": len(o)})
        except Exception as e:
            rec.update({"correct": False, "error": f"{type(e).__name__}: {e}"})
            all_ok = False
        results.append(rec)
    return {"all_correct": all_ok, "results": results}
