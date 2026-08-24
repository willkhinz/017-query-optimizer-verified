from __future__ import annotations
from ..exec.engine import (Scan, IndexScan, Filter, HashJoin, NestedLoopJoin,
                           MergeJoin, SortOp, Aggregate, Project, ExistsCorrLoop,
                           ScalarCorrCompare, SubplanRunner)
from ..exec import expr as X
from ..sql import ast as A
from .logical import LNode, Rel, LJoin, LFilter, LAgg, LOutput, \
    _rewrite_over_agg, LExists, LCmpSubq
from .cardinality_helpers import conj

INDEX_SEL_THRESHOLD = 0.10
INDEX_MIN_ROWS = 300


def _eq_lits(preds, schema):
    """[(colname, lit)] equality conjuncts."""
    out = []
    rest = []
    for c in preds:
        hit = None
        if isinstance(c, A.Bin) and c.op == "=":
            if isinstance(c.l, A.Col) and isinstance(c.r, A.Lit):
                hit = (c.l.name, c.r.val)
            elif isinstance(c.r, A.Col) and isinstance(c.l, A.Lit):
                hit = (c.r.name, c.l.val)
        if hit is not None and any(cn == hit[0] for _a, cn in schema):
            out.append(hit)
        else:
            rest.append(c)
    return out, rest


def lower_leaf(db, node: LNode):
    """Rel or LFilter(Rel) -> scan/index-scan (+filter residual)."""
    filt = None
    rel = node
    if isinstance(node, LFilter):
        filt = node.pred
        rel = node.children[0]
    table = db.get(rel.table)
    preds = conj(filt) if filt is not None else []

    eqs, rest = _eq_lits(preds, node.schema)
    use_index = False
    if eqs and len(table.rows) >= INDEX_MIN_ROWS:
        # crude but effective: index when an equality exists on a reasonably
        # selective column (checked against actual ndv)
        cname, v = eqs[0]
        cs = _col_ndv(node, cname)
        if cs and cs > 0 and (cs / max(1, len(table.rows))) <= 0.5:
            use_index = True
    if use_index:
        cname = eqs[0][0]
        vals = [v for cn, v in eqs if cn == cname and v is not None]
        rest_all = rest + [c for cn, v in eqs[1:] if cn == cname] + \
            [c for cn, _v in eqs if cn != cname]
        pred_fn = X.compile_expr(_and_all(rest_all), node.schema) \
            if rest_all else None
        return IndexScan(table, rel.alias, cname,
                         lambda vals=vals: iter(vals), pred=pred_fn)
    base = Scan(table, rel.alias)
    if not preds:
        return base
    return Filter(base, X.compile_expr(filt, base.schema))


def _and_all(cs):
    e = None
    for c in cs:
        e = c if e is None else A.Bin("AND", e, c)
    return e


def _col_ndv(node, cname):
    try:
        ts = node._tstats[node.children[0].table] if hasattr(node, "_tstats") \
            else None
    except Exception:
        ts = None
    if ts is None:
        return None
    cs = ts.cols.get(cname)
    return cs.ndv if cs else None


def _split_equi(cond, lsch, rsch):
    lk, rk, rest = [], [], []
    for c in conj(cond):
        ok = False
        if isinstance(c, A.Bin) and c.op == "=" and \
                isinstance(c.l, A.Col) and isinstance(c.r, A.Col):
            li = _find(lsch, c.l)
            ri = _find(rsch, c.r)
            if li is not None and ri is not None:
                lk.append(li)
                rk.append(ri)
                ok = True
            else:
                li2 = _find(lsch, c.r)
                ri2 = _find(rsch, c.l)
                if li2 is not None and ri2 is not None:
                    lk.append(li2)
                    rk.append(ri2)
                    ok = True
        if not ok:
            rest.append(c)
    return lk, rk, rest


def _find(schema, col: A.Col):
    hits = [i for i, (a, c) in enumerate(schema)
            if c == col.name and (col.qual is None or a == col.qual)]
    return hits[0] if len(hits) == 1 else None


def lower_join(db, node: LJoin, tstats=None, model=None):
    lop = lower(db, node.children[0], tstats, model)
    rop = lower(db, node.children[1], tstats, model)

    if node.kind == "RIGHT":
        cond = X.compile_expr(node.cond, rop.schema + lop.schema) \
            if node.cond is not None else None
        return NestedLoopJoin(rop, lop, cond, "LEFT")

    combined = lop.schema + rop.schema
    hint = getattr(node, "method_hint", None)
    lk, rk, rest = ([], [], []) if node.kind in ("SEMI", "ANTI") and False else \
        _split_equi(node.cond, lop.schema, rop.schema) if node.cond is not None \
        else ([], [], [])

    if node.kind in ("INNER", "LEFT") and hint == "merge" and lk:
        lsorted = SortOp(lop, [((lambda r, i=i: r[i]), False) for i in lk])
        rsorted = SortOp(rop, [((lambda r, i=i: r[i]), False) for i in rk])
        mj = MergeJoin(lsorted, rsorted, lk, rk,
                       "LEFT" if node.kind == "LEFT" else "INNER")
        if rest:
            return Filter(mj, X.compile_expr(_and_all(rest), mj.schema))
        return mj
    if lk:
        residual = X.compile_expr(_and_all(rest), combined) if rest else None
        kind = {"INNER": "INNER", "LEFT": "LEFT", "SEMI": "SEMI",
                "ANTI": "ANTI"}[node.kind]
        return HashJoin(lop, rop, lk, rk, kind, residual=residual)
    cond = X.compile_expr(node.cond, combined) if node.cond is not None else None
    kind = {"INNER": "INNER", "LEFT": "LEFT", "SEMI": "SEMI",
            "ANTI": "ANTI"}[node.kind]
    return NestedLoopJoin(lop, rop, cond, kind)


def lower(db, node: LNode, tstats=None, model=None):
    t = type(node)
    if t is Rel or (t is LFilter and isinstance(node.children[0], Rel)):
        return lower_leaf(db, node)
    if t is LJoin:
        return lower_join(db, node, tstats, model)
    if t is LFilter:
        return Filter(lower(db, node.children[0], tstats, model),
                      X.compile_expr(node.pred, node.children[0].schema))
    if t is LAgg:
        child = lower(db, node.children[0], tstats, model)
        gfns = [X.compile_expr(g, child.schema) for g in node.group_exprs]
        aspecs = [(fn, None if arg is None else X.compile_expr(arg, child.schema),
                   False) for fn, arg in node.aggs]
        agg = Aggregate(child, gfns, node.group_names, aspecs, node.agg_names)
        if node.having is not None:
            hav = _rewrite_over_agg(node.having, node)
            return Filter(agg, X.compile_expr(hav, agg.schema))
        return agg
    if t is LOutput:
        from .logical import lower_output
        child = lower(db, node.children[0], tstats, model)
        return lower_output(node, child)
    if t is LExists:
        from .logical import lower_naive as _lnaive
        left = lower(db, node.children[0], tstats, model)
        runner = SubplanRunner(node.binder,
                               lambda: _lnaive(db, node.sub_root, node.binder))
        if node.kind == "exists":
            return ExistsCorrLoop(left, runner,
                                  "notexists" if node.negated else "exists")
        lhs_fn = X.compile_expr(node.lhs, left.schema)
        return ExistsCorrLoop(left, runner, node.kind, lhs_fn=lhs_fn)
    if t is LCmpSubq:
        from .logical import lower_naive as _lnaive
        left = lower(db, node.children[0], tstats, model)
        runner = SubplanRunner(node.binder,
                               lambda: _lnaive(db, node.sub_root, node.binder))
        return ScalarCorrCompare(left, runner, node.cmp_op,
                                 X.compile_expr(node.lhs, left.schema))
    raise ValueError(f"cannot lower {node!r}")
