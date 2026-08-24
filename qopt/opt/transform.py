from __future__ import annotations
from ..sql import ast as A
from ..exec.expr import PRef
from .logical import (LNode, Rel, LJoin, LFilter, LAgg, LOutput, LExists,
                      LCmpSubq)


# ================= decorrelation =================

class _Abort(Exception):
    pass


def _conj(e):
    if isinstance(e, A.Bin) and e.op == "AND":
        return _conj(e.l) + _conj(e.r)
    return [] if e is None else [e]


def _mk_and(parts):
    e = None
    for p in parts:
        e = p if e is None else A.Bin("AND", e, p)
    return e


def _is_pref(x):
    return isinstance(x, PRef)


def _strip_filters(node, eq_map, left_conjuncts):
    """Remove correlation conjuncts from LFilter nodes; returns new node.
    Raises _Abort when a non-equi correlated conjunct appears."""
    if isinstance(node, LFilter):
        kept = []
        for c in _conj(node.pred):
            r = _classify(c)
            if r is None:
                kept.append(c)
            elif r[0] == "eq":
                i, colref = r[1]
                prev = eq_map.get(i)
                if prev is not None and prev != colref:
                    raise _Abort()
                eq_map[i] = colref
            elif r[0] == "left":
                left_conjuncts.append(r[1])
            else:
                raise _Abort()
        if not kept:
            return _strip_filters(node.children[0], eq_map, left_conjuncts)
        new = LFilter(_strip_filters(node.children[0], eq_map, left_conjuncts),
                      _mk_and(kept))
        return new
    if isinstance(node, LJoin):
        l2 = _strip_filters(node.children[0], eq_map, left_conjuncts)
        r2 = _strip_filters(node.children[1], eq_map, left_conjuncts)
        kept = []
        for c in _conj(node.cond):
            rr = _classify(c)
            if rr is None:
                kept.append(c)
            elif rr[0] == "eq":
                i, colref = rr[1]
                prev = eq_map.get(i)
                if prev is not None and prev != colref:
                    raise _Abort()
                eq_map[i] = colref
            elif rr[0] == "left":
                left_conjuncts.append(rr[1])
            else:
                raise _Abort()
        nl = LJoin(node.kind, l2, r2, _mk_and(kept))
        return nl
    if isinstance(node, Rel):
        return node
    if isinstance(node, LOutput):
        inner = _strip_filters(node.children[0], eq_map, left_conjuncts)
        out = LOutput(inner, node.items)
        out.order_by = node.order_by
        return out
    # barrier nodes (aggregates etc.): fine when they hold no PRefs
    if _tree_has_pref(node):
        raise _Abort()
    return node


def _classify(c):
    """-> None | ('eq',(pref_idx,(alias,col))) | ('left',expr) | ('other',)"""
    refs = []

    def w(x):
        if isinstance(x, (A.Col, PRef)):
            refs.append(x)
        elif isinstance(x, A.Bin):
            w(x.l)
            w(x.r)
        elif isinstance(x, A.Un):
            w(x.e)
        elif isinstance(x, A.Like):
            w(x.e)

    w(c)
    prefs = [x for x in refs if _is_pref(x)]
    cols = [x for x in refs if isinstance(x, A.Col)]
    if not prefs and not cols:
        return None  # constant conjunct: keep where it is
    if not prefs:
        return None                       # pure inner predicate
    if len(prefs) == 1 and len(cols) == 1 and \
            isinstance(c, A.Bin) and c.op == "=":
        p = prefs[0]
        col = cols[0]
        return ("eq", (p.i, (col.qual, col.name)))
    if len(cols) == 0:
        return ("left", c)                # only outer refs -> lift to left side
    return ("other",)


def _tree_has_pref(node):
    found = []

    def w_expr(e):
        if isinstance(e, PRef):
            found.append(True)
        elif isinstance(e, A.Bin):
            w_expr(e.l)
            w_expr(e.r)
        elif isinstance(e, A.Un):
            w_expr(e.e)
        elif isinstance(e, A.Like):
            w_expr(e.e)

    def w(n):
        if isinstance(n, LFilter):
            w_expr(n.pred)
            w(n.children[0])
        elif isinstance(n, LJoin):
            w_expr(n.cond)
            w(n.children[0])
            w(n.children[1])
        elif isinstance(n, LAgg):
            for g in n.group_exprs:
                w_expr(g)
            for _f, a in n.aggs:
                if a is not None:
                    w_expr(a)
            if n.having is not None:
                w_expr(n.having)
            w(n.children[0])
        elif isinstance(n, LOutput):
            for e, _n2 in n.items:
                w_expr(e)
            w(n.children[0])
        elif isinstance(n, Rel):
            pass
    w(node)
    return bool(found)


def decorrelate(node: LNode) -> LNode:
    """Rewrite EXISTS / IN / NOT EXISTS into SEMI/ANTI joins where the
    correlation is pure equality. Anything else keeps the loop (correct)."""
    kids = [_decorr_child(c) for c in node.children]
    if any(k is not c for k, c in zip(kids, node.children)):
        node = _rebuild(node, kids)
    if isinstance(node, LExists):
        return _try_decorrelate_exists(node)
    return node


def _decorr_child(c):
    return decorrelate(c) if isinstance(c, LNode) else c


def _rebuild(node, kids):
    import copy
    n2 = copy.copy(node)
    n2.children = list(kids)
    if isinstance(n2, (LFilter, LAgg, LOutput, LExists, LCmpSubq)) and \
            not isinstance(n2, LJoin):
        n2.schema = node.schema
    return n2


def _try_decorrelate_exists(node: LExists):
    sub = node.sub_root
    if isinstance(sub, LOutput):
        sub_inner = sub.children[0]
    else:
        sub_inner = sub
    eq_map = {}
    left_conj = []
    try:
        new_inner = _strip_filters(sub_inner, eq_map, left_conj)
        if _tree_has_pref(new_inner):
            raise _Abort()
    except _Abort:
        return node

    if node.kind in ("in", "notin") and node.lhs is None:
        return node

    if node.kind == "exists":
        if not eq_map and not left_conj:
            cond = A.Lit(True)   # uncorrelated EXISTS
        elif not eq_map and not left_conj:
            return node
        else:
            parts = []
            for i, (qa, qc_) in eq_map.items():
                parts.append(A.Bin("=", A.Col(qc_, qa),
                                   _pref_as_outer_col(node, i)))
            cond = _mk_and(parts + left_conj) if left_conj else _mk_and(parts)
            cond = _outer_side_last(cond, node)
        semi_kind = "ANTI" if node.negated else "SEMI"
        jn = LJoin(semi_kind, node.children[0], new_inner, cond)
        jn.semi_from_loop = True
        return jn
    if node.kind == "in":
        if not eq_map and not left_conj:
            cond = None
        else:
            parts = []
            for i, (qa, qc_) in eq_map.items():
                parts.append(A.Bin("=", A.Col(qc_, qa),
                                   _pref_as_outer_col(node, i)))
            cond_parts = parts + left_conj
            cond = _mk_and(cond_parts)
            cond = _outer_side_last(cond, node)
        # add lhs = value-col condition (value expr references inner cols only)
        val_item = sub.items[0][0] if isinstance(sub, LOutput) else None
        if val_item is None:
            return node
        lhs_eq = A.Bin("=", node.lhs, val_item)
        cond = lhs_eq if cond is None else A.Bin("AND", cond, lhs_eq)
        jn = LJoin("SEMI", node.children[0], new_inner, cond)
        jn.semi_from_loop = True
        return jn
    return node  # correlated NOT IN keeps the loop


def _pref_as_outer_col(node: LExists, i: int):
    """PRef(i) refers to a column of the LEFT input; express it as an AST Col."""
    sch = node.children[0].schema
    a, c = sch[i]
    return A.Col(c, a)


def _outer_side_last(expr, node):
    """No-op hook; conditions reference outer cols by alias which resolve
    uniquely in the combined schema thanks to alias uniqueness."""
    return expr


# ================= predicate pushdown =================

def _refs_aliases(e, schema):
    """aliases referenced by expr; bare names resolved against schema."""
    out = set()

    def w(x):
        if isinstance(x, A.Col):
            if x.qual:
                out.add(x.qual)
            else:
                hits = [a for a, c in schema if c == x.name]
                if len(hits) == 1:
                    out.add(hits[0])
                else:
                    out.add(None)
        elif isinstance(x, A.Bin):
            w(x.l)
            w(x.r)
        elif isinstance(x, A.Un):
            w(x.e)
        elif isinstance(x, A.Like):
            w(x.e)
        elif isinstance(x, A.Case):
            if x.operand is not None:
                w(x.operand)
            for a_, b_ in x.whens:
                w(a_)
                w(b_)
            if x.els is not None:
                w(x.els)
    w(e)
    return out - {None} if None not in out else out


def _null_rejecting(e, right_cols: set) -> bool:
    """True iff e evaluates to non-True whenever any right col is NULL."""
    def ev(x):
        # returns True/False/None/'opaque'
        t = type(x)
        if t is A.Lit:
            return x.val
        if t is A.Col:
            name = x.name
            qual = x.qual
            key = (qual, name)
            if key in right_cols or (qual is None and
                                     any(c == name for _q, c in right_cols)):
                return None  # assume NULL
            return "opaque"
        if t is PRef:
            return "opaque"
        if t is A.Bin:
            if x.op == "AND":
                a, b = ev(x.l), ev(x.r)
                if a is False or b is False:
                    return False
                if a is None or b is None:
                    return None
                if a is True and b is True:
                    return True
                return None
            if x.op == "OR":
                a, b = ev(x.l), ev(x.r)
                if a is True or b is True:
                    return True
                if a is False and b is False:
                    return False
                return None
            a, b = ev(x.l), ev(x.r)
            if a == "opaque" or b == "opaque":
                return "opaque"
            if a is None or b is None:
                return None
            try:
                return {"=": a == b, "<": a < b, "<=": a <= b, ">": a > b,
                        ">=": a >= b, "<>": a != b,
                        "+": 1, "-": 1, "*": 1, "/": 1}[x.op](a, b) \
                    if x.op in ("+", "-", "*", "/") else False
            except TypeError:
                return None
        if t is A.Un:
            v = ev(x.e)
            if x.op == "ISNULL":
                return True if v is None else ("opaque" if v == "opaque" else False)
            if x.op == "ISNOTNULL":
                return False if v is None else ("opaque" if v == "opaque" else True)
            if x.op == "NOT":
                if v == "opaque":
                    return "opaque"
                return None if v is None else (not v)
            if v == "opaque":
                return "opaque"
            return None
        if t is A.Like:
            v = ev(x.e)
            if v == "opaque":
                return "opaque"
            return None if v is None else False
        return "opaque"
    return ev(e) is not True


def _split_by_refs(conjuncts, lschema, rschema):
    left_only, right_only, both = [], [], []
    for c in conjuncts:
        als = _refs_aliases(c, lschema + rschema)
        # qualify bare-name resolution per side
        unresolved = None in als
        if unresolved:
            both.append(c)
            continue
        inl = als & {a for a, _ in lschema}
        inr = als & {a for a, _ in rschema}
        if inl and inr:
            both.append(c)
        elif inl:
            left_only.append(c)
        elif inr:
            right_only.append(c)
        else:
            left_only.append(c)  # constant predicate: safe anywhere left-most
    return left_only, right_only, both


def _push_into(node, conjuncts, hoisted):
    """Push conjunct list into node as far as legal. Returns new node;
    anything that cannot move is added to hoisted (applied ABOVE node)."""
    live = [c for c in conjuncts if not (isinstance(c, A.Lit) and c.val is True)]
    if not live:
        return node
    t = type(node)
    if t is LJoin and node.kind in ("INNER",):
        lsch, rsch = node.children[0].schema, node.children[1].schema
        lo, ro, bo = _split_by_refs(live, lsch, rsch)
        nl = _push_into(node.children[0], lo, hoisted)
        nr = _push_into(node.children[1], ro, hoisted)
        newcond = _mk_and(list(filter(None, [node.cond])) + bo) if \
            (node.cond is not None or bo) else None
        nj = LJoin("INNER", nl, nr, newcond)
        for c in bo:
            pass
        if lo or ro or bo:
            pass
        return nj
    if t is LJoin and node.kind == "LEFT":
        lsch, rsch = node.children[0].schema, node.children[1].schema
        lo, ro, bo = _split_by_refs(live, lsch, rsch)
        pushable_right = [c for c in ro if _null_rejecting(c, {(a, c2) for a, c2 in rsch})]
        stay_right = [c for c in ro if c not in pushable_right]
        nl = _push_into(node.children[0], lo, hoisted) if lo else node.children[0]
        nr = _push_into(node.children[1], pushable_right, hoisted) if pushable_right \
            else node.children[1]
        nj = LJoin("LEFT", nl, nr, node.cond)
        rest = stay_right + bo
        if rest:
            return LFilter(nj, _mk_and(rest))
        return nj
    if t is LFilter:
        merged = _conj(node.pred) + live
        return _push_into(node.children[0], merged, hoisted)
    if t is Rel:
        if live:
            return LFilter(node, _mk_and(live))
        return node
    # barrier: aggregates, subquery wrappers, outputs
    hoisted.extend(live)
    return node


def pushdown(root: LNode) -> LNode:
    kids = [pushdown(c) for c in root.children]
    if any(k is not c for k, c in zip(kids, root.children)):
        root = _rebuild(root, kids)

    if isinstance(root, LJoin) and root.kind in ("INNER", "LEFT"):
        lsch = root.children[0].schema
        rsch = root.children[1].schema
        if root.cond is not None:
            lo, ro, bo = _split_by_refs(_conj(root.cond), lsch, rsch)
            if root.kind == "INNER":
                h1: list = []
                h2: list = []
                nl = _push_into(root.children[0], lo, h1) if lo else root.children[0]
                nr = _push_into(root.children[1], ro, h2) if ro else root.children[1]
                if h1:
                    nl = LFilter(nl, _mk_and(h1))
                if h2:
                    nr = LFilter(nr, _mk_and(h2))
                newcond = _mk_and(bo) if bo else None
                return LJoin("INNER", nl, nr, newcond)
            # LEFT: right-side ON conjuncts may be pushed when null-rejecting;
            # left-side conjuncts must stay in the ON (they gate matches only).
            pushable = [c for c in ro if _null_rejecting(c, set(rsch))]
            stay = [c for c in ro if not _null_rejecting(c, set(rsch))]
            h1: list = []
            h2: list = []
            nl = _push_into(root.children[0], lo, h1) if lo else root.children[0]
            nr = _push_into(root.children[1], pushable, h2) if pushable else \
                root.children[1]
            if h1:
                nl = LFilter(nl, _mk_and(h1))
            if h2:
                nr = LFilter(nr, _mk_and(h2))
            newcond = _mk_and(stay + bo) if (stay or bo) else None
            return LJoin("LEFT", nl, nr, newcond)
        return root

    if isinstance(root, LFilter):
        hoisted = []
        inner = _push_into(root.children[0], _conj(root.pred), hoisted)
        if hoisted:
            return LFilter(inner, _mk_and(hoisted))
        return inner
    return root
