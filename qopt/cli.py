from __future__ import annotations
import argparse
import json
import os
import sys
import time

from .gen.schemas import tpch_lite, skewed, adversarial, SCHEMA_SPECS
from .gen.queries import gen_corpus
from .opt.planner import run_optimized, optimize
from .cost.calibrate import calibrate
from .cost.model import CostConsts
from .verify import harness as H

RESULTS_DIR = "results"


def _ensure_dir():
    os.makedirs(RESULTS_DIR, exist_ok=True)


def _save(name, obj):
    _ensure_dir()
    path = os.path.join(RESULTS_DIR, name)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=str)
    return path


def cmd_calibrate(args):
    c, rep = calibrate(verbose=True)
    c.save()
    print("saved to qopt/cost/constants.json")
    print(_save("calibration.json", {"constants": c.__dict__, "report": rep}))


def cmd_explain(args):
    db = tpch_lite(scale=args.scale) if args.schema == "tpch" else skewed()
    bundle = optimize(db, args.sql, debug=True)
    print(bundle.explain_text)


def cmd_query(args):
    db = tpch_lite(scale=args.scale)
    rows, stats, bundle = run_optimized(db, args.sql, debug=True)
    for r in rows[:args.limit]:
        print(r)
    print(f"[{len(rows)} rows in {stats['total_s']*1000:.1f} ms]")
    if args.verbose:
        print(bundle.explain_text)


def cmd_correctness(args):
    from .opt.planner import get_tstats
    db = tpch_lite(scale=args.scale)
    get_tstats(db)
    qs = gen_corpus(db, SCHEMA_SPECS["tpch"], args.queries,
                    min_t=args.min_tables, max_t=args.max_tables,
                    seed=args.seed)
    res = H.correctness_sweep(db, qs)
    res["mismatches"] = res["mismatches"][:10]
    res["errors"] = [e for e in res["errors"][:10]]
    print(json.dumps({k: v for k, v in res.items()
                      if k not in ("mismatches", "errors")} | {
                          "n_mismatch_shown": len(res["mismatches"]),
                          "n_errors_shown": len(res["errors"])}, indent=1))
    print(_save("correctness.json", res))


def cmd_gap(args):
    from .opt.planner import get_tstats
    db = tpch_lite(scale=args.scale)
    get_tstats(db)
    qs = gen_corpus(db, SCHEMA_SPECS["tpch"], args.queries,
                    min_t=4, max_t=min(args.max_tables, 8), seed=args.seed)
    summary, records = H.run_gap_suite(db, qs, verbose=True,
                                       parallel=not args.serial,
                                       scale=args.scale)
    print(json.dumps(summary, indent=1))
    print(_save("optimality_gap.json",
                {"summary": summary, "records": records[:400]}))


def cmd_extrapolate(args):
    db = tpch_lite(scale=args.scale)
    from .verify.harness import extrapolation_record
    qs = gen_corpus(db, SCHEMA_SPECS["tpch"], args.queries,
                    min_t=6, max_t=9, seed=args.seed + 1)
    recs = []
    for i, q in enumerate(qs):
        try:
            r = extrapolation_record(db, q, budget_ms=args.budget_ms,
                                     seed=args.seed)
            if r:
                recs.append(r)
                print(f"  [{i}] n={r['n_tables']} greedy/proxy="
                      f"{r['greedy_vs_proxy']:.3f}")
        except Exception as e:
            print("  skip:", type(e).__name__, str(e)[:80])
    if recs:
        import statistics
        g = [r["greedy_vs_proxy"] for r in recs]
        o = [r["optimizer_vs_proxy"] for r in recs
             if r["optimizer_vs_proxy"]]
        summary = {"count": len(recs),
                   "tables_range": [min(r["n_tables"] for r in recs),
                                    max(r["n_tables"] for r in recs)],
                   "greedy_vs_proxy_median": statistics.median(g),
                   "greedy_vs_proxy_max": max(g)}
        if o:
            summary["optimizer_vs_proxy_median"] = statistics.median(o)
            summary["optimizer_vs_proxy_max"] = max(o)
        print(json.dumps(summary, indent=1))
        print(_save("extrapolation.json",
                    {"summary": summary, "records": recs}))
    else:
        print("no eligible queries")


def cmd_qerror(args):
    from .opt.planner import get_tstats
    db = tpch_lite(scale=args.scale)
    get_tstats(db)
    qs = gen_corpus(db, SCHEMA_SPECS["tpch"], args.queries,
                    min_t=3, max_t=7, seed=args.seed + 2)
    battery = H.qerror_battery(db, qs)
    stats = H.qerror_stats(battery)
    print(json.dumps(stats, indent=1))
    slim = [{"ests": b["ests"], "actuals": b["actuals"]} for b in battery]
    print(_save("qerror.json", {"stats": stats, "battery": slim[:200]}))


def cmd_adversarial(args):
    db = adversarial()
    res = H.adversarial_compare(db, n_samples=args.samples, seed=args.seed)
    print(json.dumps(res, indent=1))
    print(_save("adversarial.json", res))


def cmd_regression(args):
    db = tpch_lite(scale=args.scale)
    res = H.regression_suite(db)
    print(json.dumps({"all_correct": res["all_correct"],
                      "queries": len(res["results"]),
                      "median_speedup": sorted(
                          r.get("speedup", 0) for r in res["results"])[
                              len(res["results"]) // 2]}, indent=1))
    for r in res["results"]:
        print(" ", r)
    print(_save("regression.json", res))


def cmd_run_all(args):
    print("== calibrate ==")
    c, _ = calibrate(verbose=False)
    c.save()
    print("== correctness ==")
    cmd_correctness(argparse.Namespace(**{**vars(args)}))
    print("== optimality gap ==")
    ns = argparse.Namespace(**vars(args))
    cmd_gap(ns)
    print("== extrapolation ==")
    cmd_extrapolate(argparse.Namespace(**vars(args)))
    print("== q-error ==")
    cmd_qerror(argparse.Namespace(**vars(args)))
    print("== adversarial ==")
    cmd_adversarial(argparse.Namespace(**vars(args)))
    print("== regression ==")
    cmd_regression(argparse.Namespace(**vars(args)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="qopt")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--scale", type=float, default=0.05)
        sp.add_argument("--seed", type=int, default=42)

    sp = sub.add_parser("calibrate"); common(sp); sp.set_defaults(fn=cmd_calibrate)
    sp = sub.add_parser("explain"); sp.add_argument("sql")
    sp.add_argument("--schema", default="tpch", choices=["tpch", "skewed"])
    common(sp)
    sp.set_defaults(fn=cmd_explain)
    sp = sub.add_parser("query"); sp.add_argument("sql")
    sp.add_argument("--limit", type=int, default=20)
    sp.add_argument("-v", "--verbose", action="store_true")
    common(sp); sp.set_defaults(fn=cmd_query)
    sp = sub.add_parser("verify-correctness"); common(sp)
    sp.add_argument("--queries", type=int, default=100)
    sp.add_argument("--min-tables", type=int, default=3)
    sp.add_argument("--max-tables", type=int, default=8)
    sp.set_defaults(fn=cmd_correctness)
    sp = sub.add_parser("verify-gap"); common(sp)
    sp.add_argument("--queries", type=int, default=50)
    sp.add_argument("--max-tables", type=int, default=6)
    sp.add_argument("--serial", action="store_true")
    sp.set_defaults(fn=cmd_gap)
    sp = sub.add_parser("verify-extrapolate"); common(sp)
    sp.add_argument("--queries", type=int, default=15)
    sp.add_argument("--budget-ms", type=int, default=2000)
    sp.set_defaults(fn=cmd_extrapolate)
    sp = sub.add_parser("verify-qerror"); common(sp)
    sp.add_argument("--queries", type=int, default=60)
    sp.set_defaults(fn=cmd_qerror)
    sp = sub.add_parser("verify-adversarial"); common(sp)
    sp.add_argument("--samples", type=int, default=80)
    sp.set_defaults(fn=cmd_adversarial)
    sp = sub.add_parser("verify-regression"); common(sp)
    sp.set_defaults(fn=cmd_regression)
    sp = sub.add_parser("run-all"); common(sp)
    sp.add_argument("--queries", type=int, default=40)
    sp.add_argument("--max-tables", type=int, default=6)
    sp.add_argument("--budget-ms", type=int, default=1500)
    sp.add_argument("--samples", type=int, default=80)
    sp.add_argument("--min-tables", type=int, default=3)
    sp.add_argument("--serial", action="store_true")
    sp.set_defaults(fn=cmd_run_all)

    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
