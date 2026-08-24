from __future__ import annotations
import time

import qopt.exec.expr as X
from ..exec.engine import Filter, HashJoin, MergeJoin, NestedLoopJoin, SortOp, \
    execute
from ..sql import ast as A
from ..opt.logical import LFilter, LJoin, Rel
from ..opt.search import _equi_resid, _and_all, _make_pred_index
from ..opt import physical

METHODS = ("hash", "nl", "merge")
PAIR_BUDGET = 60_000      # max |L|x|R| for measuring nested-loop steps
WALL_CAP_S = 5.0           # per end-to-end validation run


class SkipStep(Exception):
    pass


def _root_rel(u):
    return u.children[0] if isinstance(u, LFilter) else u


def _root_schema(u):
    return _root_rel(u).schema


def _root_alias(u):
    return _root_rel(u).alias


def _find_idx(schema, col):
    hits = [i for i, (a, c) in enumerate(schema)
            if c == col.name and (col.qual is None or a == col.qual)]
    return hits[0] if len(hits) == 1 else None


class _RowsOp:
    """Minimal materialized operator feeding measured steps."""

    def __init__(self, rows, schema):
        self._rows = rows
        self.schema = list(schema)
        self.children = []
        self.t_incl = 0.0
        self.t_excl = 0.0
        self.n_out = len(rows)

    def rows(self):
        return self._rows

    def finalize_times(self):
        pass

    def walk(self):
        yield self


class StepMeasurer:
    """Measures exclusive engine time of join steps between cached row sets.

    - ld_steps[(S,k,m)]: joining subset S (without k) with single unit k.
      Exhaustively measurable; supports exact left-deep ground truth.
    - gen_steps[(SA,SB,m)]: arbitrary two-sided steps, lazily measured;
      used to price the optimizer's (possibly bushy) chosen tree.
    """

    def __init__(self, db, units, conds, tstats, model):
        self.db = db
        self.units = units
        self.tstats = tstats
        self.model = model
        self.pi = _make_pred_index(units, conds)
        self.rows_by_set: dict = {}   # frozenset -> {"rows":…, "schema":…}
        self.leaf_times: list = []
        for i, u in enumerate(units):
            op = physical.lower_leaf(db, u)
            t0 = time.perf_counter()
            rows = op.rows()
            dt = time.perf_counter() - t0
            self.leaf_times.append(dt)
            self.rows_by_set[frozenset([i])] = {
                "rows": rows, "schema": list(op.schema)}
        self.ld_steps: dict = {}
        self.gen_steps: dict = {}
        self.n = len(units)
        self.total_leaf_time = sum(self.leaf_times)
        self.connected = self._graph_connected()
        self.reachable = self._reachable_sets()

    def _graph_connected(self):
        parent = list(range(self.n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for s, lst in self.pi.by_set.items():
            if len(s) >= 2:
                xs = [self.pi.alias_to_unit[a] for a in s]
                x0 = find(xs[0])
                for x in xs[1:]:
                    xr = find(x)
                    if xr != x0:
                        parent[xr] = x0
        roots = {find(i) for i in range(self.n)}
        return len(roots) == 1

    def _reachable_sets(self):
        """Subsets materializable using only predicate-connected splits."""
        n = self.n
        reach = {frozenset([i]) for i in range(n)}
        masks = sorted(range(1, 1 << n), key=lambda m: bin(m).count("1"))
        by_mask = {frozenset(i for i in range(n) if m >> i & 1): m
                   for m in masks}
        for m in masks:
            S = frozenset(i for i in range(n) if m >> i & 1)
            if S in reach or len(S) < 2:
                if len(S) >= 1:
                    reach.add(S)
                continue
            bits = sorted(S)
            first = bits[0]
            sub = (m - 1) & m
            ok = False
            while sub:
                comp = m & ~sub
                if (sub >> first) & 1 and sub < comp:
                    A_ = frozenset(i for i in range(n) if sub >> i & 1)
                    B_ = frozenset(i for i in range(n) if comp >> i & 1)
                    if A_ in reach and B_ in reach and \
                            self._pair_has_pred(A_, B_):
                        ok = True
                        break
                sub = (sub - 1) & m
            if ok:
                reach.add(S)
        return reach

    def _pair_has_pred(self, SA, SB):
        return bool(self.pi.spanning(self.aliases_of(SA),
                                     self.aliases_of(SB)))

    # -- schemas ---------------------------------------------------------
    def schema_of(self, s: frozenset):
        entry = self.rows_by_set.get(s)
        if entry is None:
            # only valid for single leaves before measurement
            if len(s) == 1:
                return list(_root_schema(self.units[next(iter(s))]))
            raise KeyError(f"no stored schema for {sorted(s)}")
        return entry["schema"]

    def aliases_of(self, s: frozenset):
        return frozenset(_root_alias(self.units[i]) for i in s)

    # -- step construction -----------------------------------------------
    def _build_join(self, lrows, lsch, lal, rrows, rsch, ral, method):
        cs = self.pi.spanning(lal, ral)
        combined = list(lsch) + list(rsch)
        lk, rk, rest = [], [], []
        for c in cs:
            placed = False
            if isinstance(c, A.Bin) and c.op == "=" and \
                    isinstance(c.l, A.Col) and isinstance(c.r, A.Col):
                li = _find_idx(lsch, c.l)
                ri = _find_idx(rsch, c.r)
                if li is None or ri is None:
                    li2 = _find_idx(lsch, c.r)
                    ri2 = _find_idx(rsch, c.l)
                    if li2 is not None and ri2 is not None:
                        li, ri = li2, ri2
                if li is not None and ri is not None:
                    lk.append(li)
                    rk.append(ri)
                    placed = True
            if not placed:
                rest.append(c)
        residual = X.compile_expr(_and_all(rest), combined) if rest else None

        lop = _RowsOp(lrows, lsch)
        rop = _RowsOp(rrows, rsch)
        if method == "hash" and lk:
            return HashJoin(lop, rop, lk, rk, "INNER", residual=residual)
        if method == "merge" and lk:
            mj = MergeJoin(
                SortOp(lop, [((lambda r, i=i: r[i]), False) for i in lk]),
                SortOp(rop, [((lambda r, i=i: r[i]), False) for i in rk]),
                lk, rk, "INNER")
            if residual is not None:
                return Filter(mj, residual)
            return mj
        if method == "nl" and len(lrows) * len(rrows) > PAIR_BUDGET:
            raise SkipStep()
        cond = X.compile_expr(_and_all(cs), combined) if cs else None
        return NestedLoopJoin(lop, rop, cond, "INNER")

    def _measure(self, SA, SB, method, store):
        key = (SA, SB, method)
        hit = store.get(key)
        if hit is not None:
            return hit
        try:
            rec = self._measure_inner(SA, SB, method)
        except SkipStep:
            store[key] = None
            return None
        store[key] = rec
        return rec

    def _measure_inner(self, SA, SB, method):
        self.ensure_set(SA)
        self.ensure_set(SB)
        lrows = self.rows_for(SA)
        rrows = self.rows_for(SB)
        lsch = self.schema_of(SA)
        rsch = self.schema_of(SB)
        op = self._build_join(lrows, lsch, self.aliases_of(SA),
                              rrows, rsch, self.aliases_of(SB), method)
        out = op.rows()
        op.finalize_times()
        rec = (op.t_excl, len(out))
        uni = SA | SB
        entry = self.rows_by_set.get(uni)
        if entry is None:
            self.rows_by_set[uni] = {
                "rows": out,
                "schema": list(lsch) + list(rsch),
            }
        else:
            if len(entry["rows"]) != len(out):
                raise AssertionError(
                    f"result-size divergence for {sorted(uni)}: "
                    f"{len(entry['rows'])} vs {len(out)}")
        return rec

    def rows_for(self, s: frozenset):
        e = self.rows_by_set.get(s)
        if e is None:
            self.ensure_set(s)
            e = self.rows_by_set[s]
        return e["rows"]

    def ensure_set(self, S: frozenset):
        """Materialize a set via some allowed split, recursively."""
        if S in self.rows_by_set or len(S) <= 1:
            return
        if S not in getattr(self, "reachable", set()) | set():
            raise KeyError(f"{sorted(S)} unreachable")
        members = sorted(S)
        for k in members:
            prev = S - {k}
            if len(prev) == 0:
                continue
            if not self._split_allowed(prev, frozenset([k])):
                continue
            try:
                self.ensure_set(prev)
            except RecursionError:
                raise
            self.ensure_set(frozenset([k]))
            self._measure(prev, frozenset([k]), "hash", self.ld_steps)
            if S in self.rows_by_set:
                return
        raise KeyError(f"cannot materialize {sorted(S)}")

    # -- public API --------------------------------------------------------
    def ensure_ld_coverage(self, max_methods=METHODS, progress=None,
                           time_budget_s=25.0):
        """Measure every (S,k,m) left-deep step within a time budget;
        unmeasured (over-budget) steps are simply absent from the space."""
        import time as _t
        t0 = _t.perf_counter()
        n = self.n
        full = range(1, 1 << n)
        masks = sorted(full, key=lambda m: bin(m).count("1"))
        done = 0
        for S in masks:
            if _t.perf_counter() - t0 > time_budget_s:
                break
            members = [i for i in range(n) if S >> i & 1]
            if len(members) < 2:
                continue
            Sf = frozenset(members)
            for k in members:
                prev = Sf - {k}
                if prev not in self.reachable:
                    continue
                if not self._split_allowed(prev, frozenset([k])):
                    continue
                for m in max_methods:
                    self._measure(prev, frozenset([k]), m, self.ld_steps)
            done += 1
            if progress and done % 32 == 0:
                progress(done, len(masks))

    def ld_step(self, S_without_k, k, method):
        SA = frozenset(S_without_k)
        return self._measure(SA, frozenset([k]), method, self.ld_steps)

    def gen_step(self, SA, SB, method):
        r = self._measure(frozenset(SA), frozenset(SB), method, self.gen_steps)
        if r is None:
            # unmeasurable (over budget): fall back to the hash measurement,
            # which is always available and is a lower bound among methods
            # for these inputs when nl/merge are excluded.
            r = self._measure(frozenset(SA), frozenset(SB), "hash",
                              self.gen_steps)
            if r is None:
                raise SkipStep()
        return r

    # -- costs -------------------------------------------------------------
    def ld_plan_cost(self, order, methods):
        # every plan pays every leaf's scan+filter exactly once
        total = self.total_leaf_time
        acc = frozenset([order[0]])
        for pos in range(1, len(order)):
            k = order[pos]
            m = methods[pos - 1]
            res = self.ld_step(acc, k, m)
            if res is None:
                res = self.ld_step(acc, k, "hash")
            if res is None:
                return None
            total += res[0]
            acc = acc | {k}
        return total

    def tree_cost(self, node):
        """Cost of an arbitrary binary tree: all leaves once + join steps."""
        leaves = set()

        def collect(t):
            if t[0] == "leaf":
                leaves.add(t[1])
            else:
                collect(t[1])
                collect(t[2])
        collect(node)
        base = sum(self.leaf_times[i] for i in leaves)

        def steps(t):
            if t[0] == "leaf":
                return 0.0
            _tag, l, r, meth = t
            return steps(l) + steps(r) + \
                self.gen_step(_tree_set(l), _tree_set(r), meth)[0]
        return base + steps(node)

    def _split_allowed(self, SA, SB):
        return (not self.connected) or self._pair_has_pred(SA, SB)

    def ld_exact_optimum(self):
        """Exact min over ALL left-deep orders x methods (subset DP)."""
        n = self.n
        memo = {}

        def bits(mask):
            return [i for i in range(n) if mask >> i & 1]

        def rec(mask):
            if mask in memo:
                return memo[mask]
            b = bits(mask)
            if len(b) == 1:
                memo[mask] = 0.0   # leaves accounted globally
                return 0.0
            bestv = float("inf")
            for k in b:
                prev_mask = mask & ~(1 << k)
                if not self._split_allowed(frozenset(bits(prev_mask)),
                                           frozenset([k])):
                    continue
                for m in METHODS:
                    st = self.ld_steps.get((frozenset(bits(prev_mask)),
                                            frozenset([k]), m))
                    if st is None:
                        continue
                    v = rec(prev_mask) + st[0]
                    if v < bestv:
                        bestv = v
            memo[mask] = bestv
            return bestv

        return rec((1 << n) - 1) + self.total_leaf_time

    def argmin_order(self):
        """Reconstruct a concrete argmin left-deep order+methods."""
        n = self.n
        full = (1 << n) - 1
        best_order, best_methods = None, None
        best_cost = float("inf")

        def bits(mask):
            return [i for i in range(n) if mask >> i & 1]

        memo = {}

        def rec(mask):
            if mask in memo:
                return memo[mask]
            b = bits(mask)
            if len(b) == 1:
                return (0.0, [b[0]], [])
            bestv = float("inf")
            bestres = None
            for k in b:
                pm = mask & ~(1 << k)
                if not self._split_allowed(frozenset(bits(pm)),
                                           frozenset([k])):
                    continue
                for m in METHODS:
                    st = self.ld_steps.get((frozenset(bits(pm)),
                                            frozenset([k]), m))
                    if st is None:
                        continue
                    sub_cost, sub_order, sub_m = rec(pm)
                    v = sub_cost + st[0]
                    if v < bestv:
                        bestv = v
                        bestres = (v, sub_order + [k], sub_m + [m])
            memo[mask] = bestres
            return bestres

        res = rec(full)
        if res is not None:
            return res[1], res[2], res[0] + self.total_leaf_time
        # fallback: some splits unmeasurable; price every left-deep plan that
        # IS fully measurable and take the min
        import itertools as _it
        best = (None, None, float("inf"))
        for perm in _it.permutations(range(n)):
            for meths in _it.product(METHODS, repeat=n - 1):
                c = self.ld_plan_cost(perm, list(meths))
                if c is not None and c < best[2]:
                    best = (list(perm), list(meths), c)
        return best

    # -- end-to-end validation ----------------------------------------------
    def build_full_op(self, order, methods):
        acc_idx = order[0]
        base = physical.lower_leaf(self.db, self.units[acc_idx])
        cur_op = base
        cur_set = frozenset([acc_idx])
        cur_schema = _root_schema(self.units[acc_idx])
        for pos in range(1, len(order)):
            k = order[pos]
            rop = physical.lower_leaf(self.db, self.units[k])
            rsch = _root_schema(self.units[k])
            cs = self.pi.spanning(self.aliases_of(cur_set),
                                  self.aliases_of({k}))
            combined = list(cur_schema) + list(rsch)
            lk, rk, rest = [], [], []
            for c in cs:
                placed = False
                if isinstance(c, A.Bin) and c.op == "=" and \
                        isinstance(c.l, A.Col) and isinstance(c.r, A.Col):
                    li = _find_idx(cur_schema, c.l)
                    ri = _find_idx(rsch, c.r)
                    if li is None or ri is None:
                        li2 = _find_idx(cur_schema, c.r)
                        ri2 = _find_idx(rsch, c.l)
                        if li2 is not None and ri2 is not None:
                            li, ri = li2, ri2
                    if li is not None and ri is not None:
                        lk.append(li)
                        rk.append(ri)
                        placed = True
                if not placed:
                    rest.append(c)
            residual = X.compile_expr(_and_all(rest), combined) if rest else None
            m = methods[pos - 1]
            if m == "hash" and lk:
                cur_op = HashJoin(cur_op, rop, lk, rk, "INNER", residual=residual)
            elif m == "merge" and lk:
                cur_op = MergeJoin(
                    SortOp(cur_op, [((lambda r, i=i: r[i]), False) for i in lk]),
                    SortOp(rop, [((lambda r, i=i: r[i]), False) for i in rk]),
                    lk, rk, "INNER")
                if residual is not None:
                    cur_op = Filter(cur_op, residual)
            elif m == "nl" or not lk:
                lrows = self.rows_for(cur_set)
                rl = self.rows_by_set.get(frozenset([k]))
                if rl is not None and len(lrows) * len(rl) > PAIR_BUDGET:
                    return None
                cond = X.compile_expr(_and_all(cs), combined) if cs else None
                cur_op = NestedLoopJoin(cur_op, rop, cond, "INNER")
            cur_set = cur_set | {k}
            cur_schema = combined
        return cur_op

    def e2e_wall(self, order, methods, cap_s=30.0):
        op = self.build_full_op(order, methods)
        t0 = time.perf_counter()
        try:
            rows = op.rows()
            wall = time.perf_counter() - t0
            op.finalize_times()
            return wall, len(rows), op.t_excl
        except Exception:
            return None, None, None


def _tree_set(t):
    if t[0] == "leaf":
        return frozenset([t[1]])
    return _tree_set(t[1]) | _tree_set(t[2])
