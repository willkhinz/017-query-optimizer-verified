# qopt — a verifiable SQL query optimizer testbed in pure Python

qopt is a self-contained relational query engine and cost-based optimizer whose defining property is that every optimization claim is checked against an executable ground truth: a deliberately naive interpreter of the same query acts as a correctness oracle, and a step-level measurer times every possible join order/method combination on cached row sets so the optimizer's chosen plan can be scored against the *measured* optimum rather than a modeled one. It parses a SQL subset, builds logical plans, decorrelates subqueries into semi/anti joins, pushes predicates, searches join orders (exact DP up to 10 relations, greedy beyond), lowers to hash/merge/nested-loop physical plans, executes them on an in-memory vector-of-tuples engine, and ships with generators for TPC-H-lite, Zipf-skewed, and adversarially-correlated data plus a CLI harness that measures correctness match rate, optimality gap, cardinality q-error, and speedup versus the naive baseline.

## Features

- **SQL subset parser** (`qopt/sql`): SELECT/DISTINCT, INNER/LEFT/RIGHT/CROSS JOIN, WHERE, GROUP BY/HAVING, ORDER BY/LIMIT/OFFSET, BETWEEN, LIKE, CASE, IS [NOT] NULL, IN value-lists, and EXISTS / IN / comparison subqueries (precedence-climbing recursive descent; frozen-dataclass AST).
- **Naive correctness oracle**: `lower_naive` lowers every logical tree to nested-loop operators with no rewrites; the harness compares result multisets of naive vs optimized execution row-for-row.
- **Rewrites** (`qopt/opt/transform.py`): EXISTS/IN → SEMI join, NOT EXISTS → ANTI join when correlation is pure equality (falls back to correct correlated loops otherwise); outer-join-safe predicate pushdown (right-side ON conjuncts pushed only when null-rejecting); NOT IN NULL-semantics handled explicitly (`NullAwareAntiJoin`).
- **Join-order search** (`qopt/opt/search.py`): exact subset DP over connected predicate space for ≤ `DP_LIMIT_DEFAULT` (10) relations, greedy cheapest-extension beyond; per-step method choice among hash / sort-merge / nested loop under an analytic cost model; bushy DP splits allowed.
- **Cardinality estimation** (`qopt/stats`, `qopt/est`): per-column equidepth-ish quantile histograms (64 bins) or categorical frequency tables (≤32 NDV); NMI-based pairwise correlation detection with 16×16 joint bucket matrices and *exact* hot-pair joint counts for strongly dependent low-cardinality domains; join cardinality via NDV-based FK-style selectivity; SEMI/ANTI estimation.
- **Calibrated cost model** (`qopt/cost`): linear operator-cost constants fitted through origin / least-squares against measured exclusive engine times by `calibrate`; persisted to `qopt/cost/constants.json`.
- **Execution engine** (`qopt/exec`): materializing iterator-free operators (Scan, IndexScan via hash index, Filter, HashJoin, MergeJoin, NestedLoopJoin incl. SEMI/ANTI/LEFT, Aggregate, Sort with SQL NULL ordering, Distinct, Limit, correlated subplan loops with a `Binder` slot); every operator records exclusive/inclusive wall time and row counts for EXPLAIN-style output.
- **Verification harness** (`qopt/verify`): correctness sweep against the oracle; ground-truth `StepMeasurer` that caches intermediate join results and exhaustively measures left-deep steps (order × method) to compute true optimal cost; optimality-gap suite (parallel across processes); extrapolation suite comparing greedy vs budgeted random search beyond brute-force reach; q-error battery; adversarial correlation comparison; fixed 10-query TPC-H-shaped regression suite.
- **Data generators** (`qopt/gen`): mini TPC-H schema (region→nation→customer→orders→lineitem←part/supplier) with FK-edge-aware random query generation; Zipf-skewed fact/dim; adversarial table where y is a deterministic function of x with 3% noise (designed to break independence assumptions).
- **CLI** (`python3 -m qopt.cli`): `calibrate`, `explain`, `query`, `verify-*` suites, and `run-all`; JSON reports written to `results/`.

## Architecture

```
SQL text ──parse──► SelectStmt AST ──Builder──► logical tree (LNode)
                                                     │
                                     decorrelate()   │  EXISTS/IN → SEMI/ANTI joins
                                     pushdown()      │  filters toward leaves
                                     replace_groups()│  join-order search per inner group
                                                     ▼
                                            annotated logical tree
                                                     │  Estimator.estimate() (est_rows)
                                                     ▼  physical.lower()
                                        engine Op tree ──execute()──► rows + per-op stats
```

Module map:

| Package | Role |
|---|---|
| `qopt/sql` | Tokenizer, recursive-descent parser, frozen-dataclass AST (`Col`, `Bin`, `FuncCall`, `InSubq`, …). |
| `qopt/opt/logical.py` | `Builder`: AST → `Rel/LJoin/LFilter/LAgg/LOutput/LExists/LCmpSubq`. Correlated columns inside subqueries become `PRef(i)` references into the parent row via `substitute_outer`. Also contains `lower_naive`, the no-optimization lowering used as the correctness oracle, and `lower_output`, the shared projection/sort/distinct/limit lowering. |
| `qopt/opt/transform.py` | `decorrelate` (subquery → semi/anti join when correlation is pure equality; abort-and-keep-loop otherwise) and `pushdown` (conjunct splitting by alias; null-rejecting analysis guards LEFT-JOIN right-side pushes; barriers stop movement at aggregates/subquery wrappers). |
| `qopt/opt/search.py` | `collect_group` extracts pure inner-join groups (LFilter treated as transparent carrier); `PredIndex` maps conjuncts to the frozenset of leaf aliases they span; `dp_search` enumerates connected subset splits (Seligman-style submask iteration, canonical split dedup) choosing hash/merge/nl per step; `greedy_search` cheapest-extension; `randomized_best` budgeted random orders; `replace_groups` rewrites groups in place. |
| `qopt/opt/physical.py` | Lowers logical nodes to engine ops: IndexScan when equality predicates hit a sufficiently selective column of a ≥300-row table; MergeJoin when the search hints `merge` (inserting Sorts); HashJoin for equi-joins with residual predicates; NestedLoop fallback. |
| `qopt/exec/engine.py` | Storage (`Table` with lazily built hash/sorted indexes), operator framework with timing instrumentation, all physical operators, correlated-subquery machinery (`Binder`, `SubplanRunner`, `ExistsCorrLoop`, `ScalarCorrCompare`). |
| `qopt/exec/expr.py` | Expression compilation to closures `f(row)->value` with SQL three-valued logic; `PRef` closure reads the binder's current outer row. |
| `qopt/stats/stats.py` | `analyze_db` → per-table `TableStats{cols, pairs}`: quantile-bin histograms, categorical freq tables, NMI-scored column pairs (threshold 0.20, keep top 6, same-kind only) with joint matrices and exact hot-pair counters (NMI ≥ 0.45, capped at 20k entries). |
| `qopt/est/cardinality.py` | `Estimator.filter_sel`: hot-pair exact lookup for eq+eq conjuncts, per-predicate histogram/categorical selectivity with per-column bucket-set tracking, joint-matrix correction factor replacing the independence product for detected pairs. `Estimator.estimate` annotates whole trees bottom-up (FK-clamped join cards, SEMI/ANTI formulas, group-count estimates). |
| `qopt/cost/model.py` | `CostModel` over estimated cardinalities; constants loaded from `constants.json` (defaults compiled in if absent). |
| `qopt/cost/calibrate.py` | Measures scan/filter/sort/project/hash-build/hash-probe/NL-pair/merge/aggregate/index-probe costs on synthetic tables (sizes 2k–50k), fits via origin-through regression and 2-variable least squares. |
| `qopt/verify/gt.py` | `StepMeasurer`: materializes every reachable intermediate result once (cached by unit-set), measures each left-deep join step `(S, k, method)` exclusively, enforces connectivity (only predicate-connected splits enumerable), caps NL measurement at 60k row-pairs and 25s; subset-DP over *measured* steps yields the true optimal left-deep order/methods; arbitrary (bushy) trees priced via generic two-sided steps. |
| `qopt/verify/harness.py` | Suites: `correctness_sweep` (oracle vs optimized multiset equality), `optimality_gap` / `run_gap_suite` (chosen-plan measured cost ÷ true optimum; composed-vs-wall-clock validation), `extrapolation_record` (≥6-table groups: greedy & random-search & shipped optimizer all measured, compared to best proxy), `qerror_battery`/`qerror_stats`, `adversarial_compare`, `regression_suite` (10 fixed queries, naive vs optimized correctness + speedup). |
| `qopt/gen/` | `tpch_lite(scale)` warehouse; `skewed()` Zipf fact/dim; `adversarial()` correlated table; FK-walk query generator emitting joins, filters, occasional LEFT JOIN last hop, correlated EXISTS, aggregation, ORDER BY/LIMIT. |

Key design choices: everything materializes lists (simple, deterministic, easy to cache for ground-truth measurement — this is a research/measurement vehicle, not a streaming engine); the optimizer never changes semantics because the oracle exists at the same abstraction level (same `Builder` output, only lowering differs); ground truth is *measured* per step rather than modeled, so gap ratios are meaningful even where the cost model is wrong.

## Requirements

- Python **≥ 3.9** (uses dict `|` merge and `math.nextafter`; annotations are lazy via `from __future__ import annotations`). Verified here on **Python 3.13.5** (macOS).
- Runtime dependencies: **none** (standard library only).
- Test dependency: `pytest` (verified with 9.1.0).
- No packaging metadata exists (no `pyproject.toml`/`requirements.txt`); run from the repository root so `import qopt` resolves.

## Build & Setup

There is nothing to compile. Verified setup from a fresh clone state:

```bash
# 1. Get the code (already cloned in this example)
cd <repo-root>

# 2. (optional) create a virtualenv
python3 -m venv .venv && source .venv/bin/activate   # verified optional: stdlib-only

# 3. Install the only extra dependency needed for the test suite
python3 -m pip install pytest          # verified: pytest 9.1.0 already present here

# 4. Smoke check: import and list CLI commands
python3 -c "import qopt.opt.planner"   # verified: exits 0
python3 -m qopt.cli --help             # verified: prints command list
```

## Usage

### Run a query end-to-end (executes and prints rows + timing)

```bash
python3 -m qopt.cli query "SELECT c.c_custkey, SUM(l.l_extendedprice) AS rev \
FROM customer c JOIN orders o ON o.o_custkey = c.c_custkey \
JOIN lineitem l ON l.l_orderkey = o.o_orderkey \
WHERE c.c_acctbal > 5000 GROUP BY c.c_custkey ORDER BY rev DESC LIMIT 5"
```
Verified output:
```
(11, 825485.99)
(12, 725608.0000000001)
(13, 710078.2699999999)
[5 rows in 1.5 ms]
```

### Show the chosen plan (no execution)

```bash
python3 -m qopt.cli explain "SELECT n.n_name, COUNT(*) AS cnt FROM nation n \
JOIN supplier s ON s.s_nationkey = n.n_nationkey GROUP BY n.n_name"
```
Verified shape of the printed plan (estimates attached, alternatives listed when debug is on):
```
LimitOp ...
  Project ...
    Sort ...
      Aggregate ...
        HashJoin[INNER] ...
          Scan(supplier as s)
          Scan(nation as n)

alternatives considered (per inner-join group):
  {'tables': ['n', 's'], 'chosen_est_cost': ..., 'strategy': 'dp'}
```

### Python API

```python
from qopt.gen.schemas import tpch_lite
from qopt.opt.planner import run_naive, run_optimized

db = tpch_lite(scale=0.05)
sql = """SELECT c.c_custkey FROM customer c WHERE EXISTS (
         SELECT 1 FROM orders o WHERE o.o_custkey = c.c_custkey
         AND o.o_totalprice > 85000) LIMIT 20"""

naive_rows, _, _     = run_naive(db, sql)       # oracle: nested loops everywhere
opt_rows, stats, bundle = run_optimized(db, sql, debug=True)
assert sorted(map(tuple, naive_rows)) == sorted(map(tuple, opt_rows))
print(bundle.explain_text)                       # plan with est=/t=/rows= per op
```
This naive-vs-optimized equality assertion is exactly what `tests/test_transform.py` parametrizes over 11 hand-written cases, and what `qopt verify-correctness` scales to generated corpora.

## Running Tests & Benchmarks

All commands below were executed from the repo root in this session.

```bash
# Unit/integration tests (parser, executor, logical builder, transforms, stats)
python3 -m pytest tests/ -q
# → 36 passed in 2.05s

# Fit cost-model constants against measured engine times (writes
# qopt/cost/constants.json + results/calibration.json)
python3 -m qopt.cli calibrate

# Correctness sweep: generated queries, naive oracle vs optimized plan
python3 -m qopt.cli verify-correctness --queries 40 --min-tables 3 --max-tables 8 --seed 42
python3 -m qopt.cli verify-correctness --queries 40 --min-tables 3 --max-tables 6 --seed 99

# Fixed 10-query regression suite: correctness + naive-vs-optimized speedup
python3 -m qopt.cli verify-regression --scale 0.05

# Cardinality q-error battery
python3 -m qopt.cli verify-qerror --queries 30 --seed 42

# Correlation-aware vs independence estimator on adversarial data
python3 -m qopt.cli verify-adversarial --samples 60 --seed 42

# Optimality gap vs measured left-deep ground truth (parallel via fork)
python3 -m qopt.cli verify-gap --queries 20 --max-tables 6 --scale 0.05 --seed 42

# Beyond-brute-force comparison (greedy vs random search vs optimizer), ≥6-table groups
python3 -m qopt.cli verify-extrapolate --queries 10 --budget-ms 800 --scale 0.2 --seed 42

# Everything in sequence
python3 -m qopt.cli run-all --queries 30 --max-tables 6 --samples 60 --seed 42   # ~76 s
```

## Measured Results

Environment: macOS (Darwin), Python 3.13.5, pytest 9.1.0, single machine. Every number below was produced by running the corresponding command in this session; anything not measured here is marked **unmeasured**.

| Command (as run) | Result |
|---|---|
| `pytest tests/ -q` | **36 passed** in 2.05 s (re-confirmed after fixes: 36 passed in 2.06 s) |
| `verify-correctness --queries 40 --min-tables 3 --max-tables 8 --seed 42` | 40 total, **39 ok**, match_rate 0.975, 0 errors, 1 mismatch (see Limitations) |
| `verify-correctness --queries 40 --min-tables 3 --max-tables 6 --seed 99` | 40 total, **40 ok**, match_rate 1.0 |
| `run-all` correctness stage (30 queries, 3–6 tables, seed 42) | 30 total, **29 ok**, match_rate 0.967 |
| `verify-regression --scale 0.05` | **all_correct: true** (10/10), median speedup **88.96×**; per-query speedups 1.01× – 182.67× (Q1-shaped agg is *slower* optimized: 0.09× — its naive time is already ~3 ms; the scalar-subquery query is parity at 1.01×) |
| `run-all` regression stage (same suite, second run) | all_correct: true, median speedup **74.18×** |
| `verify-qerror --queries 30 --seed 42` | 357 node pairs: median **1.04**, p75 1.70, p90 4.17, p95 5.00, p99 11.48; 76.8 % of errors < 2, 98.3 % < 10 |
| `verify-adversarial --samples 60 --seed 42` | Detected pair: `[["x","y"]]`. Median q-error: correlation-aware **16 000** vs independence **920 920**; geometric mean **986.9** vs **14 519.9** (≈ 14.7× better); p90 2.11 M vs 2.76 M |
| `verify-gap --queries 20 --max-tables 6 --scale 0.05 --seed 42` (elapsed 7.1 s) | 20 records, 0 skipped. Chosen-vs-measured-optimal cost ratio: min 0.64, **p50 1.20**, mean 1.27, p90 1.82, max 2.16; 35 % ≤ 1.10, **80 % ≤ 1.50**. By size: 4-table p50 1.15, 5-table 1.20, 6-table 1.41. Composed-cost ÷ wall-clock median ratio 1.01 |
| `run-all` gap stage (30 queries, 4–6 tables) | p50 1.22, mean 1.52, max 4.42; 36.7 % ≤ 1.10, 70 % ≤ 1.50; compose_vs_wall median 0.89; elapsed 9.1 s |
| `verify-extrapolate --queries 10 --budget-ms 800 --scale 0.2 --seed 42` | 10 eligible queries (6–7 tables). Measured greedy-plan cost ÷ best-measured-proxy: median **22.7×**, max **366×** (optimizer == greedy here because >5 tables forces the greedy path) |
| `run-all` extrapolate stage (30 queries, 1500 ms random budget) | greedy_vs_proxy median **3.90×**, max 94.5× |
| `calibrate` | Ran successfully; fitted constants e.g. `scan_row 1.98e-09`, `hash_build_row 1.63e-07`, `hash_probe_row 1.80e-07`, `nl_pair 7.14e-08`, `sort_elem_log 3.24e-08`; written to `qopt/cost/constants.json` |
| `run-all` total wall time | ~76 s (93.9 s CPU) with the parameters above |

Unmeasured / not claimed here: performance at larger scales (`--scale` beyond 0.2), bushy-plan optimality gaps (ground truth covers left-deep × methods only), Windows/Linux timings, and any comparison against real DBMS engines.

## Fixed during documentation

While verifying every documented command, five latent crashes surfaced (all in rarely exercised paths — the committed test suite passed both before and after these fixes). Each received the minimal fix; no semantics were redesigned:

1. **`qopt/cli.py` — `explain` crashed** with `AttributeError: 'Namespace' object has no attribute 'schema'`: `cmd_explain` reads `args.schema` but the subparser never declared it. Fix: declared `sp.add_argument("--schema", default="tpch", choices=["tpch", "skewed"])` (matching the documented tpch/skewed schemas).
2. **`qopt/cli.py` — `run-all` crashed** in the gap stage with `'Namespace' object has no attribute 'serial'` (`cmd_gap` reads it; only `verify-gap` declared it). Fix: declared `--serial` on the `run-all` subparser.
3. **`qopt/opt/search.py` — `greedy_search` crashed** with `NameError: _seed_total is not defined` (function never existed; the seed's cost had just been computed as `best_seed[0]` and discarded). Fix: unpack and reuse that computed cost (`seed_cost, i, j, card, meth, cond_ij = best_seed`).
4. **`qopt/opt/search.py` — `randomized_best`/`_eval_order` crashed** with `NameError: leaf_costs is not defined` (`leaf_costs` was local to the caller but referenced inside `_eval_order`) and, after unwrapping, `randomized_best` returned the `(plan, leftover)` tuple as if it were a plan, causing `'tuple' object has no attribute 'kind'` in callers. Fixes: pass `leaf_costs` as a parameter; store `res[0]` (the PPlan) as the best plan.
5. **`qopt/opt/search.py` — `_eval_order` leftover computation crashed** on Python 3 with `NameError: name 'c2' is not defined` (a comprehension condition referenced a name bound only inside a *nested* comprehension — legal in Python 2, a NameError in 3). Fix: flattened into an explicit `all_conds` list then filtered by identity.
6. **`qopt/verify/harness.py` — `verify-extrapolate` could never find an eligible query**: `extrapolation_record` called `collect_group(r)` on the post-transform tree, whose root is an `LOutput` node that `collect_group` treats as a hard boundary, so it always returned `None` ("no eligible queries"). Fix: call the module's existing `_largest_group(r)`, which descends past `LOutput` and is what the sibling `optimality_gap` function already uses.

After fixes: full pytest suite green, and every CLI command listed under *Running Tests & Benchmarks* runs to completion.

## Limitations & Known Issues

- **Correctness is ~97 %, not 100 %, on generated corpora.** With up to 8 tables (seed 42) one query mismatched: a 6-table join + GROUP BY + correlated EXISTS where the optimized plan returned **one extra group (20 vs 19 rows)**. Reproduced twice in-session (seeds 42 / run-all). Root cause not chased down (it lies in the decorrelation/pushdown interaction); left unfixed per scope rules — treat `EXISTS`-over-multi-way-join-with-aggregation results as needing the oracle cross-check.
- **Greedy join search can be far off.** Measured greedy-plan cost was up to **94–366× worse** than the best measured plan found by budgeted random search on some 6–7-table generated queries; the shipped optimizer inherits this beyond `dp_limit=10` (or `dp_limit=5` in the extrapolation harness). The analytic model does not capture key skew well.
- **Ground truth is left-deep only.** The optimality-gap denominator enumerates left-deep orders × {hash, nl, merge}; bushy orderings are priced but never proven optimal. NL steps over 60 000 row-pairs and measurements beyond a 25 s budget are skipped, so "optimal" means "optimal within the measurable space".
- **Estimator tails are heavy.** Node-level q-error p95 = 5, p99 ≈ 11.5; on the adversarial data absolute selectivities near zero still yield huge q-errors (median 16 000) even though correlation awareness beats independence by ~15× geometrically. The q-error pairing itself is rank-based (documented approximation in `qerror_stats`), not strict node-to-node matching.
- **Engine scope:** FULL JOIN unsupported (raises); RIGHT JOIN lowered by swapping to a LEFT nested-loop; scalar subqueries only in comparisons; correlation depth of one level; `SELECT DISTINCT` requires ORDER BY to reference output columns; no views, no UNION, no window functions, no UPDATE/INSERT/DELETE.
- **Performance ceiling:** fully materializing, single-threaded Python lists; no spilling, no vectorization. The engine measures tens-of-ms workloads; large `--scale` values will be slow and memory-hungry (**unmeasured** how slow).
- **Committed `results/*.json` artifacts are stale**: the checked-in `results/optimality_gap.json` contains an empty summary (from a pre-fix run of the broken extrapolation-era code). Regenerate them with the CLI rather than trusting them.
- **No packaging/lint config:** no `pyproject.toml`, lint, or type-check configuration exists; imports resolve only when the repo root is on `sys.path` (run from the root, as all documented commands do).
