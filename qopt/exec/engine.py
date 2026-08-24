from __future__ import annotations
import time
from dataclasses import dataclass, field


class ExecError(Exception):
    pass


class Binder:
    """Mutable slot holding the current outer row for correlated subplans."""
    __slots__ = ("row",)

    def __init__(self):
        self.row = None


# ---------- Storage ----------

@dataclass
class Table:
    name: str
    cols: list
    rows: list  # list[tuple]
    indexes: dict = field(default_factory=dict)  # col -> ('hash', {v:[rowidx]}) | ('sorted', [rowidx sorted])

    def ensure_index(self, col: str, kind: str):
        if (col, kind) in self.indexes:
            return
        ci = self.cols.index(col)
        if kind == "hash":
            d = {}
            for i, r in enumerate(self.rows):
                v = r[ci]
                if v is not None:
                    d.setdefault(v, []).append(i)
            self.indexes[(col, "hash")] = d
        else:
            order = sorted(range(len(self.rows)), key=lambda i: self._sk(self.rows[i][ci]))
            self.indexes[(col, "sorted")] = order

    @staticmethod
    def _sk(v):
        return (v is None, type(v).__name__, v)


class Database:
    def __init__(self):
        self.tables: dict[str, Table] = {}

    def create_table(self, name, cols, rows):
        self.tables[name] = Table(name, list(cols), [tuple(r) for r in rows])

    def get(self, name) -> Table:
        t = self.tables.get(name)
        if t is None:
            raise ExecError(f"no such table {name}")
        return t


# ---------- Operator framework ----------

class Op:
    def __init__(self, schema, children=()):
        self.schema = schema          # list[(alias,colname)]
        self.children = list(children)
        self.t_incl = 0.0             # seconds, inclusive of children
        self.t_excl = 0.0
        self.n_out = 0
        self.est_rows: float | None = None   # optimizer annotation

    def rows(self) -> list:
        t0 = time.perf_counter()
        out = self._rows()
        dt = time.perf_counter() - t0
        self.t_incl += dt
        self.n_out = len(out)
        return out

    def finalize_times(self):
        self.t_excl = self.t_incl - sum(c.t_incl for c in self.children)
        for c in self.children:
            c.finalize_times()

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    def explain(self, indent=0, show_alt=None):
        pad = "  " * indent
        est = f"  est={self.est_rows:.1f}" if self.est_rows is not None else ""
        s = [f"{pad}{self._label()}  rows={self.n_out}{est}  t={self.t_excl*1000:.2f}ms"]
        for c in self.children:
            s.append(c.explain(indent + 1))
        return "\n".join(s)

    def _label(self):
        return type(self).__name__


def _null_tuple(n):
    return (None,) * n


def make_sort_key(specs):
    """specs: list of (fn(row)->val, desc). SQL ordering: ASC NULLS LAST, DESC NULLS FIRST."""
    def key(row):
        ks = []
        for fn, d in specs:
            v = fn(row)
            if v is None:
                ks.append((0, 0, 0) if d else (1, 1, 0))
            elif d:
                ks.append((1, _NegT(v), 0))
            else:
                ks.append((1, 0, v))
        return tuple(ks)
    return key


class _NegT:
    __slots__ = ("v",)

    def __init__(self, v):
        self.v = v

    def __lt__(self, other):
        if isinstance(other, _NegT):
            return other.v < self.v
        return False

    def __eq__(self, other):
        return isinstance(other, _NegT) and other.v == self.v


# ---------- Scans ----------

class Scan(Op):
    """Full scan of a table with optional pushed-down filter."""

    def __init__(self, table: Table, alias: str, pred=None):
        self.table = table
        self.alias = alias
        self.pred = pred
        super().__init__([(alias, c) for c in table.cols])

    def _rows(self):
        rows = self.table.rows
        p = self.pred
        if p is not None:
            return [r for r in rows if p(r) is True]
        return list(rows)

    def _label(self):
        return f"Scan({self.table.name} as {self.alias})"


class IndexScan(Op):
    """Equality lookup on hash index; residual filter applied to matches."""

    def __init__(self, table: Table, alias: str, col: str, values_provider, pred=None):
        self.table, self.alias, self.col = table, alias, col
        self.values_provider = values_provider  # () -> iterable of probe values
        self.pred = pred
        super().__init__([(alias, c) for c in table.cols])

    def _rows(self):
        idx = self.table.indexes.get((self.col, "hash"))
        if idx is None:
            self.table.ensure_index(self.col, "hash")
            idx = self.table.indexes[(self.col, "hash")]
        ci = self.table.cols.index(self.col)
        out = []
        seen = set()
        for v in self.values_provider():
            if v is None or v in seen:
                continue
            seen.add(v)
            for i in idx.get(v, ()):
                r = self.table.rows[i]
                if self.pred is None or self.pred(r) is True:
                    out.append(r)
        return out

    def _label(self):
        return f"IndexScan({self.table.name}.{self.col})"


# ---------- Simple ops ----------

class Filter(Op):
    def __init__(self, child: Op, pred):
        super().__init__(child.schema, [child])
        self.pred = pred

    def _rows(self):
        p = self.pred
        return [r for r in self.children[0].rows() if p(r) is True]

    def _label(self):
        return "Filter"


class Project(Op):
    def __init__(self, child: Op, exprs, out_schema):
        super().__init__(out_schema, [child])
        self.fns = exprs

    def _rows(self):
        fns = tuple(self.fns)
        return [tuple(fn(r) for fn in fns) for r in self.children[0].rows()]


class LimitOp(Op):
    def __init__(self, child: Op, limit: int, offset: int = 0):
        super().__init__(child.schema, [child])
        self.limit, self.offset = limit, offset

    def _rows(self):
        rs = self.children[0].rows()
        off = self.offset or 0
        return rs[off:] if self.limit is None else rs[off:off + self.limit]


class DistinctOp(Op):
    def __init__(self, child: Op):
        super().__init__(child.schema, [child])

    def _rows(self):
        seen = set()
        out = []
        for r in self.children[0].rows():
            if r not in seen:
                seen.add(r)
                out.append(r)
        return out


class SortOp(Op):
    def __init__(self, child: Op, specs):
        """specs: list of (compiled_fn, desc_bool)"""
        super().__init__(child.schema, [child])
        self.specs = specs

    def _rows(self):
        key = make_sort_key([(fn, d) for fn, d in self.specs])
        return sorted(self.children[0].rows(), key=key)

    def _label(self):
        return "Sort"


# ---------- Joins ----------

class NestedLoopJoin(Op):
    """General-condition join. kind: INNER LEFT SEMI ANTI CROSS"""

    def __init__(self, l: Op, r: Op, cond, kind="INNER"):
        nr = len(r.schema)
        oschema = list(l.schema) + ([] if kind in ("SEMI", "ANTI") else list(r.schema))
        super().__init__(oschema, [l, r])
        self.cond = cond
        self.kind = kind
        self._nr = nr

    def _rows(self):
        L = self.children[0].rows()
        R = self.children[1].rows()
        c = self.cond if self.cond is not None else (lambda _r: True)
        k = self.kind
        nr = self._nr
        nulls = _null_tuple(nr)
        out = []
        append = out.append
        for lr in L:
            matched = False
            for rr in R:
                if c(lr + rr) is True:
                    matched = True
                    if k == "SEMI":
                        append(lr)
                        break
                    if k == "ANTI":
                        break
                    if k == "INNER":
                        append(lr + rr)
                    else:
                        append(lr + rr)
            if not matched:
                if k == "ANTI":
                    append(lr)
                elif k == "LEFT":
                    append(lr + nulls)
        return out

    def _label(self):
        return f"NestedLoop[{self.kind}]"


class HashJoin(Op):
    """Equi-join on key lists + optional residual cond.
    kind: INNER LEFT SEMI ANTI. Build side = right."""

    def __init__(self, l: Op, r: Op, lkeys, rkeys, kind="INNER", residual=None):
        nr = len(r.schema)
        oschema = list(l.schema) + ([] if kind in ("SEMI", "ANTI") else list(r.schema))
        super().__init__(oschema, [l, r])
        self.lkeys, self.rkeys = lkeys, rkeys
        self.kind = kind
        self.residual = residual
        self._nr = nr

    def _rows(self):
        L = self.children[0].rows()
        R = self.children[1].rows()
        lk = tuple(self.lkeys)
        rk = tuple(self.rkeys)
        res = self.residual
        ht = {}
        for rr in R:
            kv = tuple(rr[i] for i in rk)
            if None in kv:
                continue
            b = ht.get(kv)
            if b is None:
                ht[kv] = [rr]
            else:
                b.append(rr)
        out = []
        append = out.append
        nulls = _null_tuple(len(self.children[1].schema))
        semi_anti = self.kind in ("SEMI", "ANTI")
        for lr in L:
            kv = tuple(lr[i] for i in lk)
            bucket = None if None in kv else ht.get(kv)
            if bucket:
                if res is not None:
                    hits = [rr for rr in bucket if res(lr + rr) is True]
                else:
                    hits = bucket
                if hits:
                    if self.kind == "SEMI":
                        append(lr)
                        continue
                    if self.kind == "ANTI":
                        continue
                    for rr in hits:
                        append(lr + rr)
                    continue
            if self.kind == "ANTI":
                append(lr)
            elif self.kind == "LEFT":
                append(lr + nulls)
        return out

    def _label(self):
        return f"HashJoin[{self.kind}]"


class MergeJoin(Op):
    """Inputs must already be sorted ascending by their respective keys.
    Supports INNER and LEFT. NULL keys skipped (never match)."""

    def __init__(self, l: Op, r: Op, lkeys, rkeys, kind="INNER"):
        oschema = list(l.schema) + ([] if kind == "SEMI" else list(r.schema))
        super().__init__(oschema, [l, r])
        assert kind in ("INNER", "LEFT"), "MergeJoin supports INNER/LEFT"
        self.lkeys, self.rkeys, self.kind = lkeys, rkeys, kind

    @staticmethod
    def _key(vals):
        return vals

    def _rows(self):
        L = self.children[0].rows()
        R = self.children[1].rows()
        lk, rk = self.lkeys, self.rkeys
        out = []
        nulls = _null_tuple(len(self.children[1].schema))
        i = j = 0
        nL, nR = len(L), len(R)
        while i < nL and j < nR:
            lr, rr = L[i], R[j]
            a = tuple(lr[k] for k in lk)
            b = tuple(rr[k] for k in rk)
            if None in a:
                i += 1
                continue
            if None in b:
                j += 1
                continue
            if a == b:
                i2 = i
                while i2 < nL:
                    a2 = tuple(L[i2][k] for k in lk)
                    if a2 != a:
                        break
                    j2 = j
                    while j2 < nR:
                        b2 = tuple(R[j2][k] for k in rk)
                        if b2 != b:
                            break
                        out.append(L[i2] + R[j2])
                        j2 += 1
                    i2 += 1
                i = i2
                while j < nR and tuple(R[j][k] for k in rk) == b:
                    j += 1
            elif a < b:
                if self.kind == "LEFT":
                    out.append(L[i] + nulls)
                i += 1
            else:
                j += 1
        if self.kind == "LEFT":
            while i < nL:
                lr = L[i]
                if all(lr[k] is not None for k in lk):
                    out.append(lr + nulls)
                i += 1
        return out

    def _label(self):
        return f"MergeJoin[{self.kind}]"


class NullAwareAntiJoin(Op):
    """x NOT IN (uncorrelated S): emit left iff no match AND S has no NULLs."""

    def __init__(self, l: Op, r: Op, lkey_idx, rkey_idx):
        super().__init__(list(l.schema), [l, r])
        self.lk, self.rk = lkey_idx, rkey_idx

    def _rows(self):
        L = self.children[0].rows()
        R = self.children[1].rows()
        rk = self.rk
        has_null = any(rr[rk] is None for rr in R)
        if has_null:
            return []
        keys = {rr[rk] for rr in R}
        lk = self.lk
        return [lr for lr in L if lr[lk] is None or lr[lk] not in keys]

    def _label(self):
        return "NullAwareAnti"


# ---------- Aggregation ----------

AGG_FUNCS = {"COUNT", "SUM", "AVG", "MIN", "MAX"}


class Aggregate(Op):
    """group_fns: list of compiled exprs. agg_specs: list of (func, compiled_arg|None, distinct?)"""

    def __init__(self, child: Op, group_fns, group_names, agg_specs, agg_names, out_alias_prefix="g"):
        oschema = list(zip([out_alias_prefix] * len(group_names), group_names)) + \
                  list(zip(["agg"] * len(agg_names), agg_names))
        super().__init__(oschema, [child])
        self.group_fns, self.agg_specs = group_fns, agg_specs

    def _rows(self):
        gf = tuple(self.group_fns)
        specs = self.agg_specs
        groups = {}
        order = []
        for r in self.children[0].rows():
            k = tuple(fn(r) for fn in gf)
            g = groups.get(k)
            if g is None:
                g = [[None, None] for _ in specs]
                groups[k] = g
                if not gf:
                    if order:
                        continue
                order.append(k)
            for si, (func, argfn, distinct) in enumerate(specs):
                st = g[si]
                if func == "COUNT" and argfn is None:
                    st[0] = (st[0] or 0) + 1
                    continue
                v = argfn(r)
                if v is None:
                    continue
                if func == "COUNT":
                    st[0] = (st[0] or 0) + 1
                elif func == "SUM" or func == "AVG":
                    st[0] = (st[0] or 0) + v
                    st[1] = (st[1] or 0) + 1
                elif func == "MIN":
                    st[0] = v if st[0] is None else min(st[0], v)
                elif func == "MAX":
                    st[0] = v if st[0] is None else max(st[0], v)
        out = []
        for k in order:
            acc = groups[k]
            row_vals = list(k)
            for si, (func, argfn, distinct) in enumerate(specs):
                s0, s1 = acc[si]
                if func == "COUNT":
                    row_vals.append(s0 or 0)
                elif func == "SUM":
                    row_vals.append(s0)
                elif func == "AVG":
                    row_vals.append(None if not s1 else s0 / s1)
                else:
                    row_vals.append(s0)
            out.append(tuple(row_vals))
        return out

    def _label(self):
        return "Aggregate"


class OrderByOp(Op):
    def __init__(self, child: Op, specs):
        super().__init__(child.schema, [child])
        self.specs = specs

    def _rows(self):
        return sorted(self.children[0].rows(), key=make_sort_key(self.specs))

    def _label(self):
        return "OrderBy"


# ---------- Correlated loops ----------

class SubplanRunner:
    """Executes a parameterized subplan factory once per outer row."""

    def __init__(self, binder: Binder, build):  # build(binder) -> Op
        self.binder = binder
        self.build = build


class ExistsCorrLoop(Op):
    """kind: exists | notexists | in | notin ; lhs_fn extracts probe value for in/notin."""

    def __init__(self, l: Op, runner: SubplanRunner, kind="exists", lhs_fn=None,
                 null_semantics="sql"):
        super().__init__(list(l.schema), [l])
        self.runner, self.kind, self.lhs_fn = runner, kind, lhs_fn

    def _rows(self):
        b = self.runner.binder
        build = self.runner.build
        out = []
        k = self.kind
        for lr in self.children[0].rows():
            b.row = lr
            sub = build().rows()
            if k == "exists":
                hit = len(sub) > 0
                if hit:
                    out.append(lr)
            elif k == "notexists":
                if not sub:
                    out.append(lr)
            elif k == "in":
                x = self.lhs_fn(lr)
                if x is not None and any(x == s[0] for s in sub):
                    out.append(lr)
            elif k == "notin":
                x = self.lhs_fn(lr)
                if x is None:
                    continue
                if any(s[0] is None for s in sub):
                    continue
                if not any(x == s[0] for s in sub):
                    out.append(lr)
        b.row = None
        return out

    def _label(self):
        return f"CorrLoop[{self.kind}]"


class ScalarCorrCompare(Op):
    """Filter comparing expr to a correlated scalar subquery result (first row's first col)."""

    def __init__(self, l: Op, runner: SubplanRunner, cmp_op: str, lhs_fn):
        super().__init__(list(l.schema), [l])
        self.runner, self.cmp_op, self.lhs_fn = runner, cmp_op, lhs_fn

    def _rows(self):
        b = self.runner.binder
        op = self.cmp_op
        out = []
        for lr in self.children[0].rows():
            b.row = lr
            sub = self.runner.build().rows()
            if not sub or sub[0][0] is None:
                continue
            sv = sub[0][0]
            x = self.lhs_fn(lr)
            if x is None:
                continue
            ok = ((op == "=" and x == sv) or (op in ("<>", "!=") and x != sv) or
                  (op == "<" and x < sv) or (op == "<=" and x <= sv) or
                  (op == ">" and x > sv) or (op == ">=" and x >= sv))
            if ok:
                out.append(lr)
        b.row = None
        return out

    def _label(self):
        return "ScalarSubqFilter"


# ---------- Top-level ----------

def collect_stats(root: Op):
    root.finalize_times()
    ops = list(root.walk())
    total = root.t_incl
    return {
        "total_s": total,
        "ops": [
            {
                "op": o._label(),
                "t_excl_ms": o.t_excl * 1000,
                "rows_out": o.n_out,
                "est": o.est_rows,
            }
            for o in ops
        ],
    }


def execute(db_unused, root: Op):
    rows = root.rows()
    stats = collect_stats(root)
    return rows, stats
