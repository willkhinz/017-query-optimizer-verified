from __future__ import annotations
from ..sql import ast as A
from ..exec import expr as X
from ..exec.engine import (Database, Scan, Filter, NestedLoopJoin, Aggregate,
                           Project, SortOp, LimitOp, DistinctOp,
                           ExistsCorrLoop, ScalarCorrCompare,
                           SubplanRunner, Binder)


# ---------------- Logical nodes ----------------

class LNode:
    def __init__(self, schema, children=()):
        self.schema = schema
        self.children = list(children)

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()


class Rel(LNode):
    def __init__(self, db: Database, table: str, alias: str):
        t = db.get(table)
        self.db_table = t
        super().__init__([(alias, c) for c in t.cols])
        self.table, self.alias = table, alias


class LJoin(LNode):
    """kind INNER|LEFT|RIGHT|SEMI|ANTI. For RIGHT, row layout is right+left."""

    def __init__(self, kind, left, right, cond):
        if kind == "RIGHT":
            osch = list(right.schema) + list(left.schema)
        elif kind in ("SEMI", "ANTI"):
            osch = list(left.schema)
        else:
            osch = list(left.schema) + list(right.schema)
        super().__init__(osch, [left, right])
        self.kind, self.cond = kind, cond


class LFilter(LNode):
    def __init__(self, child, pred):
        super().__init__(child.schema, [child])
        self.pred = pred


class LAgg(LNode):
    def __init__(self, child, group_exprs, group_names, aggs, agg_names, having=None):
        osch = [("g", n) for n in group_names] + [("agg", n) for n in agg_names]
        super().__init__(osch, [child])
        self.group_exprs, self.group_names = group_exprs, group_names
        self.aggs, self.agg_names = aggs, agg_names
        self.having = having
        self.slot = {}


class LOutput(LNode):
    def __init__(self, child, items):
        osch = [("out", n) for _, n in items]
        super().__init__(osch, [child])
        self.items = items
        self.order_by = []
        self.limit = None
        self.offset = 0
        self.distinct = False


class LExists(LNode):
    def __init__(self, left, sub_root, binder, kind, negated=False):
        super().__init__(left.schema, [left])
        self.sub_root, self.binder = sub_root, binder
        self.kind = kind          # 'exists' | 'in' | 'notin'
        self.negated = negated
        self.lhs = None


class LCmpSubq(LNode):
    def __init__(self, left, sub_root, cmp_op, lhs, binder):
        super().__init__(left.schema, [left])
        self.sub_root, self.cmp_op, self.lhs, self.binder = sub_root, cmp_op, lhs, binder


# ---------------- expression utilities ----------------

def _walk_expr(e, f):
    f(e)
    if isinstance(e, A.Bin):
        _walk_expr(e.l, f)
        _walk_expr(e.r, f)
    elif isinstance(e, A.Un):
        _walk_expr(e.e, f)
    elif isinstance(e, A.Like):
        _walk_expr(e.e, f)
    elif isinstance(e, A.Case):
        if e.operand is not None:
            _walk_expr(e.operand, f)
        for w, t in e.whens:
            _walk_expr(w, f)
            _walk_expr(t, f)
        if e.els is not None:
            _walk_expr(e.els, f)


def contains_subquery(e) -> bool:
    found = []

    def f(x):
        if isinstance(x, (A.ExistsSubq, A.InSubq, A.CmpSubq)):
            found.append(True)
    _walk_expr(e, f)
    return bool(found)


def _has_agg(e) -> bool:
    found = []
    _walk_expr(e, lambda x: found.append(True) if isinstance(x, A.FuncCall) else None)
    return bool(found)


def _default_name(e) -> str:
    if isinstance(e, A.Col):
        return e.name
    if isinstance(e, A.FuncCall):
        return e.name.lower()
    return "expr"


def collect_from_aliases(item, out):
    if isinstance(item, A.TableRef):
        out.add(item.alt)
    else:
        collect_from_aliases(item.left, out)
        collect_from_aliases(item.right, out)


def substitute_outer(e, inner_aliases: set, inner_colnames: set,
                     outer_alias2idx: dict, outer_schema):
    """Col -> PRef(i) when it cannot resolve in inner scope but matches outer."""
    def rec(x):
        if isinstance(x, A.Col):
            if x.qual is not None:
                if x.qual in inner_aliases:
                    return x
                i = outer_alias2idx.get(x.qual)
                if i is None:
                    raise ValueError(f"unresolved correlated ref {x.qual}.{x.name}")
                # verify column exists in that alias's slice
                return X.PRef(_find_idx(outer_schema, x.qual, x.name))
            if x.name in inner_colnames:
                return x
            hits = [i for i, (a, c) in enumerate(outer_schema) if c == x.name]
            if len(hits) == 1:
                return X.PRef(hits[0])
            if len(hits) > 1:
                raise ValueError(f"ambiguous correlated ref {x.name}")
            return x  # leave; will fail inner resolution with clear error
        if isinstance(x, A.Bin):
            return A.Bin(x.op, rec(x.l), rec(x.r))
        if isinstance(x, A.Un):
            return A.Un(x.op, rec(x.e))
        if isinstance(x, A.Like):
            return A.Like(rec(x.e), x.pat)
        if isinstance(x, A.Case):
            return A.Case(rec(x.operand) if x.operand is not None else None,
                          tuple((rec(w), rec(t)) for w, t in x.whens),
                          rec(x.els) if x.els is not None else None)
        return x
    return rec(e)


def _find_idx(schema, qual, name):
    hits = [i for i, (a, c) in enumerate(schema) if a == qual and c == name]
    if len(hits) != 1:
        raise ValueError(f"correlated ref {qual}.{name} not found")
    return hits[0]


# ---------------- Builder ----------------

class Builder:
    def __init__(self, db: Database):
        self.db = db

    def build(self, stmt: A.SelectStmt) -> LNode:
        return self._stmt(stmt, None)

    # subst: Expr->Expr applied to this statement's own expressions (used when
    # this statement IS a subquery correlated to its parent).
    def _stmt(self, stmt: A.SelectStmt, subst) -> LNode:
        root, amap = self._from(stmt.from_, subst)

        plain = []
        if stmt.where is not None:
            for c in X.conjuncts(self._s(stmt.where, subst)):
                if contains_subquery(c):
                    root = self._subq_pred(root, c, amap, subst)
                else:
                    plain.append(c)
        if plain:
            pred = plain[0]
            for c in plain[1:]:
                pred = A.Bin("AND", pred, c)
            root = LFilter(root, pred)

        raw_items = []
        for e, al in stmt.items:
            e2 = self._s(e, subst)
            if isinstance(e2, A.Star):
                for (qa, cn) in root.schema:
                    if e2.qual is None or qa == e2.qual:
                        raw_items.append((A.Col(cn, qa), cn))
            else:
                raw_items.append((e2, al or _default_name(e2)))

        having_raw = self._s(stmt.having, subst) if stmt.having is not None else None
        order_raw = [(self._s(oe, subst), d) for oe, d in stmt.order_by]
        has_agg = any(_has_agg(e) for e, _ in raw_items) or \
            (having_raw is not None and _has_agg(having_raw)) or bool(stmt.group_by)

        if has_agg:
            root = self._agg(root, stmt.group_by and
                             [self._s(g, subst) for g in stmt.group_by] or [],
                             raw_items, having_raw)
            lagg = root

            def over(x):
                return _rewrite_over_agg(x, lagg)

            out_items = []
            for e, al in raw_items:
                if isinstance(e, A.Star):
                    raise ValueError("SELECT * not allowed with aggregates")
                out_items.append((over(e), al or _default_name(e)))
            having_out = over(having_raw) if having_raw is not None else None
        else:
            out_items = list(raw_items)
            having_out = None

        out = LOutput(root, out_items)
        out.distinct = stmt.distinct
        if stmt.distinct:
            have = {n for _, n in out_items}
            for oe, _d in order_raw:
                nm = oe.name if isinstance(oe, A.Col) and oe.qual is None else None
                ok = (nm is not None and nm in have) or \
                     any(oe == it[0] for it in out_items)
                if not ok:
                    raise ValueError("with SELECT DISTINCT, ORDER BY must reference "
                                     "output columns")
        resolved = []
        for oe, desc in order_raw:
            if isinstance(oe, A.Col) and oe.qual is None:
                hit = [k for k, it in enumerate(out_items) if it[1] == oe.name]
                if hit:
                    oe = out_items[hit[0]][0]
            else:
                for k, (re_, _n) in enumerate(raw_items):
                    if oe == re_:
                        oe = out_items[k][0]
                        break
            resolved.append((oe, desc))
        out.order_by = resolved
        out.limit, out.offset = stmt.limit, stmt.offset
        return out

    @staticmethod
    def _s(e, subst):
        return subst(e) if subst is not None else e

    def _agg(self, root, group_by_list, raw_items, having_raw):
        group_exprs = list(group_by_list)
        group_names = [_default_name(g) for g in group_exprs]
        aggs, agg_names = [], []
        seen_ids, slot = {}, {}

        def collect(e):
            if isinstance(e, A.FuncCall):
                canon = (e.name, e.arg, e.distinct)
                if canon not in seen_ids:
                    seen_ids[canon] = len(aggs)
                    aggs.append((e.name, e.arg))
                    agg_names.append(f"{e.name.lower()}_{len(aggs)}")
                slot[id(e)] = seen_ids[canon]
                return
            if isinstance(e, A.Bin):
                collect(e.l)
                collect(e.r)
            elif isinstance(e, A.Un):
                collect(e.e)
            elif isinstance(e, A.Case):
                for w, t in e.whens:
                    collect(w)
                    collect(t)
                if e.els is not None:
                    collect(e.els)

        for e, _al in raw_items:
            collect(e)
        if having_raw is not None:
            collect(having_raw)
        node = LAgg(root, group_exprs, group_names, aggs, agg_names,
                    having=having_raw)
        node.slot = slot
        return node

    def _from(self, item, subst):
        if isinstance(item, A.TableRef):
            rel = Rel(self.db, item.name, item.alt)
            return rel, {item.alt: rel.schema}
        ln, lm = self._from(item.left, subst)
        rn, rm = self._from(item.right, subst)
        for a in rm:
            if a in lm:
                raise ValueError(f"duplicate alias {a}")
        kind = item.kind
        if kind == "FULL":
            raise ValueError("FULL JOIN unsupported")
        cond = self._s(item.on, subst) if item.on is not None else None
        jn = LJoin("INNER" if kind == "CROSS" else kind, ln, rn, cond)
        merged = dict(lm)
        merged.update(rm)
        return jn, merged

    def _subq_pred(self, root, conjunct, amap, parent_subst):
        if isinstance(conjunct, A.Un) and conjunct.op == "NOT":
            inner = conjunct.e
            if isinstance(inner, A.ExistsSubq):
                return self._mk_loop(root, inner.query, amap, "exists",
                                     not inner.negated, None)
            if isinstance(inner, A.InSubq):
                return self._in_pred(root, inner, amap, not inner.negated)
            raise ValueError("NOT over this subquery form unsupported")
        if isinstance(conjunct, A.ExistsSubq):
            return self._mk_loop(root, conjunct.query, amap, "exists",
                                 conjunct.negated, None)
        if isinstance(conjunct, A.InSubq):
            return self._in_pred(root, conjunct, amap, conjunct.negated)
        if isinstance(conjunct, A.CmpSubq):
            sub_root = self.build_subquery(conjunct.query, amap, root.schema)
            b = Binder()
            return LCmpSubq(root, sub_root, conjunct.op, conjunct.lhs, b)
        raise ValueError(f"unsupported predicate {conjunct!r}")

    def _in_pred(self, root, insub, amap, negated):
        if insub.values is not None:
            vals = insub.values
            if negated:
                if any(v.val is None if isinstance(v, A.Lit) else False for v in vals):
                    return LFilter(root, A.Lit(False))
                and_e = None
                for v in vals:
                    ne = A.Bin("<>", insub.lhs, v)
                    and_e = ne if and_e is None else A.Bin("AND", and_e, ne)
                return LFilter(root, and_e)
            ore = None
            for v in vals:
                eq = A.Bin("=", insub.lhs, v)
                ore = eq if ore is None else A.Bin("OR", ore, eq)
            return LFilter(root, ore if ore is not None else A.Lit(False))
        kind = "notin" if negated else "in"
        return self._mk_loop(root, insub.query, amap, kind, False, insub.lhs)

    def _mk_loop(self, root, q, amap, kind, negated, lhs):
        sub_root = self.build_subquery(q, amap, root.schema)
        b = Binder()
        node = LExists(root, sub_root, b, kind, negated)
        node.lhs = lhs
        return node

    def build_subquery(self, q: A.SelectStmt, outer_amap, outer_schema) -> LNode:
        """Build subquery logical tree; its expressions may reference the outer
        scope via amap. Correlation depth: one level."""
        inner_aliases = set()
        if q.from_ is not None:
            collect_from_aliases(q.from_, inner_aliases)
        inner_cols = set()

        def gather(item):
            if isinstance(item, A.TableRef):
                t = self.db.get(item.name)
                inner_cols.update(t.cols)
            else:
                gather(item.left)
                gather(item.right)
        if q.from_ is not None:
            gather(q.from_)
        alias2idx = {}
        for i, (a, c) in enumerate(outer_schema):
            alias2idx[a] = i

        def subst(e):
            return substitute_outer(e, inner_aliases, inner_cols, alias2idx, outer_schema)
        return self._stmt(q, subst)


# ---------------- Naive lowering (correctness oracle) ----------------

def lower_naive(db: Database, node: LNode, binder=None):
    t = type(node)
    if t is Rel:
        return Scan(node.db_table, node.alias)
    if t is LJoin:
        lop = lower_naive(db, node.children[0], binder)
        rop = lower_naive(db, node.children[1], binder)
        if node.kind == "RIGHT":
            cond = X.compile_expr(node.cond, rop.schema + lop.schema) \
                if node.cond is not None else None
            return NestedLoopJoin(rop, lop, cond, "LEFT")
        kind = node.kind if node.kind != "CROSS" else "INNER"
        cond = X.compile_expr(node.cond, lop.schema + rop.schema) \
            if node.cond is not None else None
        return NestedLoopJoin(lop, rop, cond, kind)
    if t is LFilter:
        return Filter(lower_naive(db, node.children[0], binder),
                      X.compile_expr(node.pred, node.children[0].schema, binder))
    if t is LAgg:
        child = lower_naive(db, node.children[0], binder)
        gfns = [X.compile_expr(g, child.schema) for g in node.group_exprs]
        aspecs = [(fn, None if arg is None else X.compile_expr(arg, child.schema, binder), False)
                  for fn, arg in node.aggs]
        agg = Aggregate(child, gfns, node.group_names, aspecs, node.agg_names)
        if node.having is not None:
            hav = _rewrite_over_agg(node.having, node)
            return Filter(agg, X.compile_expr(hav, agg.schema))
        return agg
    if t is LExists:
        left = lower_naive(db, node.children[0], binder)
        runner = SubplanRunner(node.binder,
                               lambda: lower_naive(db, node.sub_root, node.binder))
        if node.kind == "exists":
            return ExistsCorrLoop(left, runner,
                                  "notexists" if node.negated else "exists")
        lhs_fn = X.compile_expr(node.lhs, left.schema)
        return ExistsCorrLoop(left, runner, node.kind, lhs_fn=lhs_fn)
    if t is LCmpSubq:
        left = lower_naive(db, node.children[0], binder)
        runner = SubplanRunner(node.binder,
                               lambda: lower_naive(db, node.sub_root, node.binder))
        return ScalarCorrCompare(left, runner, node.cmp_op,
                                 X.compile_expr(node.lhs, left.schema))
    if t is LOutput:
        child = lower_naive(db, node.children[0], binder)
        exprs = [X.compile_expr(e, child.schema, binder) for e, _nm in node.items]
        names = [nm for _e, nm in node.items]

        def key_spec(oe, desc):
            for k, (ie, _n) in enumerate(node.items):
                if oe == ie:
                    return (lambda r, i=k: r[i]), desc
            return X.compile_expr(oe, child.schema, binder), desc

        ospecs = [key_spec(oe, d) for oe, d in node.order_by]
        cur = child
        if node.distinct:
            wide = Project(cur, exprs + [fn for fn, _d in ospecs],
                           [("out", n) for n in names] +
                           [("h", f"k{i}") for i in range(len(ospecs))])
            cur = DistinctOp(wide)
            cur = SortOp(cur, [(lambda r, i=len(names) + j: r[i], d)
                               for j, (_fn, d) in enumerate(ospecs)])
            cur = Project(cur, [(lambda r, i=i: r[i]) for i in range(len(names))],
                          [("out", n) for n in names])
        else:
            if ospecs:
                cur = SortOp(cur, ospecs)
            cur = Project(cur, exprs, [("out", n) for n in names])
        if node.limit is not None:
            cur = LimitOp(cur, node.limit, node.offset)
        return cur
    raise ValueError(f"cannot lower {node!r}")


def _rewrite_over_agg(e, lagg: LAgg):
    """Rewrite an expression to be evaluable over LAgg output: group exprs become
    ('g', name) cols; FuncCalls become ('agg', name) cols."""
    groups = list(zip(lagg.group_exprs, lagg.group_names))

    def rec(x):
        if isinstance(x, A.FuncCall):
            i = lagg.slot.get(id(x))
            if i is None:
                raise ValueError("aggregate not in select list")
            return A.Col(lagg.agg_names[i], "agg")
        for ge, gn in groups:
            if x == ge:
                return A.Col(gn, "g")
        if isinstance(x, A.Bin):
            return A.Bin(x.op, rec(x.l), rec(x.r))
        if isinstance(x, A.Un):
            return A.Un(x.op, rec(x.e))
        if isinstance(x, A.Case):
            return A.Case(rec(x.operand) if x.operand is not None else None,
                          tuple((rec(w), rec(t)) for w, t in x.whens),
                          rec(x.els) if x.els is not None else None)
        return x
    return rec(e)
