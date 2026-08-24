# Build: a cost-based SQL join optimizer verified against exhaustive brute force

Implement a cost-based query optimizer for a real subset of SQL (joins, subqueries, aggregation, correlated subqueries) with cardinality estimation, a real cost model, and join-order search (dynamic programming for small queries, a search heuristic for large ones) — and prove on every query that the chosen plan is at or near the true optimum by comparing against exhaustive brute-force enumeration.

## Why brutal
- Join order search is exponential; the DP-over-subsets approach is standard for small queries, but at even 15-20 tables you must switch to a heuristic search (greedy, genetic, or randomized) and now you can no longer trivially prove optimality — you have to measure the gap to a brute-force baseline on smaller instances and extrapolate honestly.
- Cardinality estimation errors compound multiplicatively across joins; a good optimizer must account for correlated columns (not assume independence) or it will pick catastrophically bad plans on real data, and this is where most naive optimizers fail silently — the query still runs, just 100x slower than it should.
- Correlated subqueries and outer joins have subtle, easy-to-get-wrong equivalences (decorrelation, join reordering across outer joins) where an incorrect "optimization" changes query *results*, not just performance — this is a correctness bug disguised as a performance feature.
- Physical plan selection (nested loop vs hash join vs merge join, index vs scan) must be validated against actual measured execution cost on your own execution engine, not an assumed cost formula divorced from reality.

## Requirements
1. A real (if simplified) execution engine — you need one to get ground-truth costs and to check result correctness, not just plan quality.
2. Cardinality estimation: histograms per column, at minimum, plus a documented and tested approach to cross-column correlation (even a simple one, defended).
3. Join order optimization: exact DP for small queries (report at what table count you switch strategies and why), heuristic search beyond that.
4. Correctness-preserving transformations only: outer join reordering, subquery decorrelation, predicate pushdown — each must be proven to preserve query semantics, checked by comparing result sets, not just assumed algebraically correct.
5. A real cost model calibrated against your own engine's actual measured costs (I/O, CPU), not made-up constants.
6. Plan explain output showing the chosen plan, its estimated cost, and (in a debug mode) the alternatives considered and their costs.
7. Handle at least: multi-way joins, correlated and uncorrelated subqueries, GROUP BY with HAVING, and outer joins mixed with inner joins.

## Harness and tests
- **Optimality gap, the centerpiece:** for join queries up to the size where brute force is tractable (report your cutoff, likely 8-12 tables), run every possible join order and join method combination, execute each on your engine, and compare your optimizer's chosen plan's actual measured cost against the true minimum. Report the distribution of (chosen cost / optimal cost) across hundreds of generated queries over multiple schemas — not a single number, a distribution.
2. **Beyond-brute-force extrapolation:** for larger queries where exhaustive search isn't tractable, compare your heuristic search's result against the best plan found by a much longer randomized search (as a proxy ground truth) and report the gap.
- **Correctness of transformations, non-negotiable:** for every query optimized, execute both the naive (unoptimized) plan and the optimizer's chosen plan, and assert identical result sets (as multisets, respecting ORDER BY where present) across a large generated query corpus including outer joins and correlated subqueries. Any mismatch is a hard correctness bug, ranked above any performance number.
- **Cardinality estimation accuracy:** for a battery of queries, compare estimated cardinality at each plan node against the actual runtime cardinality; report the error distribution (q-error), especially under correlated data you deliberately construct to break independence assumptions.
- **Adversarial correlated data:** construct schemas with strong cross-column correlation designed to fool an independence-assuming estimator; show your estimator does measurably better than a naive baseline, with numbers.
- **Regression corpus:** a fixed set of real-world-style queries (a TPC-H-like workload) with plan quality and correctness tracked over the whole test suite.

## Deliverable
A complete, buildable implementation plus the verification harness as a runnable CLI. Use git and commit incrementally so progress is inspectable. Write a README stating: the architecture and why you chose it, the invariants you rely on, your measured results against ground truth or the reference implementation, and an explicit limits section — what this cannot do, and why. Any number in the README you did not actually measure must be labeled unmeasured. Never report a metric you did not compute.

Scope note: this is a multi-day-sized problem for a human team. Do not deliver a sketch, a skeleton, a subset, or a "production-ready foundation". Build the real thing, run the harness, fix what it finds, and iterate until the numbers are genuinely good.

DO NOT ASK ME ANY QUESTIONS. MAKE ASSUMPTIONS. DO NOT STOP UNTIL YOU ARE CONVICTED OF THE PERFECTION OF YOUR WORK
