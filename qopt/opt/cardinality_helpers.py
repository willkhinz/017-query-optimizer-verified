from __future__ import annotations
from ..sql import ast as A


def conj(e):
    if isinstance(e, A.Bin) and e.op == "AND":
        return conj(e.l) + conj(e.r)
    return [] if e is None else [e]


def eq_sides(c):
    """((lqual,lcol),(rqual,rcol)) for `Col = Col`, else None."""
    if isinstance(c, A.Bin) and c.op == "=" and \
            isinstance(c.l, A.Col) and isinstance(c.r, A.Col):
        return (c.l.qual, c.l.name), (c.r.qual, c.r.name)
    return None


def expr_cols(e):
    st = [e]
    while st:
        x = st.pop()
        if x is None:
            continue
        if isinstance(x, A.Col):
            yield x
        elif isinstance(x, A.Bin):
            st.append(x.l)
            st.append(x.r)
        elif isinstance(x, A.Un):
            st.append(x.e)
        elif isinstance(x, A.Like):
            st.append(x.e)
        elif isinstance(x, A.Case):
            if x.operand is not None:
                st.append(x.operand)
            for w, t in x.whens:
                st.append(w)
                st.append(t)
            if x.els is not None:
                st.append(x.els)
