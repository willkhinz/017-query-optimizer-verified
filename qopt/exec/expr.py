from __future__ import annotations
from ..sql.ast import Col, Lit, Bin, Un, Like, Case, CMP_OPS


class ExprError(Exception):
    pass


class PRef:
    """Reference into a Binder's outer row (correlated subquery parameter)."""
    __slots__ = ("i",)

    def __init__(self, i):
        self.i = i


def resolve(schema, name: str, qual: str | None) -> int:
    hits = [i for i, (a, c) in enumerate(schema)
            if c == name and (qual is None or a == qual)]
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise ExprError(f"unknown column {qual+'.' if qual else ''}{name}")
    raise ExprError(f"ambiguous column {qual+'.' if qual else ''}{name}")


def compile_expr(e, schema, binder=None):
    """Compile an AST expression against schema [(alias,col)] into f(row)->value."""
    t = type(e)
    if t is Lit:
        v = e.val
        return lambda row: v
    if t is PRef:
        if binder is None:
            raise ExprError("PRef without binder")
        i = e.i
        return lambda row, _b=binder: _b.row[i]
    if t is Col:
        i = resolve(schema, e.name, e.qual)
        return lambda row: row[i]
    if t is Bin:
        op = e.op
        fl = compile_expr(e.l, schema, binder)
        fr = compile_expr(e.r, schema, binder)
        if op in CMP_OPS:
            def f(row, _op=op, _fl=fl, _fr=fr):
                a = _fl(row)
                b = _fr(row)
                if a is None or b is None:
                    return None
                try:
                    if _op == "=":
                        return a == b
                    if _op in ("<>", "!="):
                        return a != b
                    if _op == "<":
                        return a < b
                    if _op == "<=":
                        return a <= b
                    if _op == ">":
                        return a > b
                    return a >= b
                except TypeError:
                    raise ExprError(f"type mismatch comparing {a!r} {_op} {b!r}")
            return f
        if op == "AND":
            def fand(row):
                a = fl(row)
                if a is False:
                    return False
                b = fr(row)
                if b is False:
                    return False
                if a is None or b is None:
                    return None
                return True
            return fand
        if op == "OR":
            def for_(row):
                a = fl(row)
                if a is True:
                    return True
                b = fr(row)
                if b is True:
                    return True
                if a is None or b is None:
                    return None
                return False
            return for_
        def farith(row, _op=op):
            a = fl(row)
            b = fr(row)
            if a is None or b is None:
                return None
            if _op == "+":
                return a + b
            if _op == "-":
                return a - b
            if _op == "*":
                return a * b
            if b == 0 and isinstance(b, int):
                return None  # SQL integer div by zero -> error; treat as NULL guard
            return a / b
        return farith
    if t is Un:
        op = e.op
        fe = compile_expr(e.e, schema, binder)
        if op == "NOT":
            return lambda row: None if (v := fe(row)) is None else (not v)
        if op == "-":
            return lambda row: None if (v := fe(row)) is None else (-v)
        if op == "ISNULL":
            return lambda row: fe(row) is None
        if op == "ISNOTNULL":
            return lambda row: fe(row) is not None
        raise ExprError(f"unknown unary {op}")
    if t is Like:
        import re as _re
        pat = _re.compile(
            "^" + "".join(".*" if ch == "%" else "." if ch == "_" else _re.escape(ch)
                          for ch in e.pat) + "$", _re.S)
        fe = compile_expr(e.e, schema, binder)

        def flike(row):
            v = fe(row)
            if v is None:
                return None
            return pat.match(str(v)) is not None
        return flike
    if t is Case:
        fops = [compile_expr(w, schema, binder) for w, _ in e.whens]
        fths = [compile_expr(t2, schema, binder) for _, t2 in e.whens]
        fo = compile_expr(e.operand, schema, binder) if e.operand is not None else None
        fel = compile_expr(e.els, schema, binder) if e.els is not None else None

        def fcase(row):
            for k in range(len(fops)):
                wv = fops[k](row)
                if fo is not None:
                    base = fo(row)
                    if base is not None and wv is not None and base == wv:
                        return fths[k](row)
                elif wv is True:
                    return fths[k](row)
            return fel(row) if fel is not None else None
        return fcase
    raise ExprError(f"cannot compile {e!r}")


def conjuncts(e):
    """Split expression tree on ANDs into a list."""
    if isinstance(e, Bin) and e.op == "AND":
        return conjuncts(e.l) + conjuncts(e.r)
    return [e]


def refs(e) -> set:
    """Set of (qual|None,name) referenced by expression."""
    out = set()

    def walk(x):
        if isinstance(x, Col):
            out.add((x.qual, x.name))
        elif isinstance(x, Bin):
            walk(x.l)
            walk(x.r)
        elif isinstance(x, Un):
            walk(x.e)
        elif isinstance(x, Like):
            walk(x.e)
        elif isinstance(x, Case):
            if x.operand is not None:
                walk(x.operand)
            for w, t2 in x.whens:
                walk(w)
                walk(t2)
            if x.els is not None:
                walk(x.els)
    walk(e)
    return out


def truthy(v) -> bool:
    return v is True
