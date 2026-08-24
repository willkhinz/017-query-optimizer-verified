from __future__ import annotations
import re
from .ast import (SelectStmt, TableRef, JoinClause, Col, Lit, Bin, Un, Like,
                  FuncCall, CmpSubq, ExistsSubq, InSubq, Case, Star)

KEYWORDS = {
    "SELECT", "DISTINCT", "FROM", "WHERE", "GROUP", "BY", "HAVING", "ORDER",
    "LIMIT", "OFFSET", "JOIN", "INNER", "LEFT", "RIGHT", "FULL", "OUTER",
    "CROSS", "ON", "AS", "AND", "OR", "NOT", "IS", "NULL", "LIKE", "IN",
    "EXISTS", "CASE", "WHEN", "THEN", "ELSE", "END", "ASC", "DESC",
    "BETWEEN",
    "COUNT", "SUM", "AVG", "MIN", "MAX",
}

TOKEN_RE = re.compile(r"""
    (?P<ws>\s+)
  | (?P<num>\d+\.\d+|\d+)
  | (?P<str>'(?:[^']|'')*')
  | (?P<id>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<op><=|>=|<>|!=|=|<|>|\(|\)|,|\.|\*|\+|-|/)
""", re.X)


class ParseError(Exception):
    pass


def tokenize(sql: str):
    toks = []
    pos = 0
    while pos < len(sql):
        m = TOKEN_RE.match(sql, pos)
        if not m:
            raise ParseError(f"bad char at {pos}: {sql[pos:pos+10]!r}")
        pos = m.end()
        if m.lastgroup == "ws":
            continue
        kind = m.lastgroup
        val = m.group()
        if kind == "num":
            v = float(val) if "." in val else int(val)
            toks.append(("num", v))
        elif kind == "str":
            toks.append(("str", val[1:-1].replace("''", "'")))
        elif kind == "id":
            u = val.upper()
            if u in KEYWORDS:
                toks.append((u, val))
            else:
                toks.append(("id", val))
        else:
            toks.append(("op", val))
    toks.append(("eof", None))
    return toks


class Parser:
    def __init__(self, sql: str):
        self.toks = tokenize(sql)
        self.i = 0

    def peek(self, k=0):
        return self.toks[min(self.i + k, len(self.toks) - 1)]

    def next(self):
        t = self.toks[self.i]
        self.i += 1
        return t

    def eat(self, kind, val=None):
        k, v = self.next()
        if k != kind or (val is not None and str(v).upper() != val):
            raise ParseError(f"expected {val or kind}, got {v!r}")
        return v

    def at(self, kind, val=None):
        k, v = self.peek()
        return k == kind and (val is None or str(v).upper() == val)

    # ----- statements -----

    def parse_select(self) -> SelectStmt:
        self.eat("SELECT")
        st = SelectStmt()
        if self.at("DISTINCT"):
            st.distinct = True
            self.next()
        st.items = self.select_list()
        if self.at("FROM"):
            self.next()
            st.from_ = self.from_item()
        if self.at("WHERE"):
            self.next()
            st.where = self.expr()
        if self.at("GROUP"):
            self.next()
            self.eat("BY")
            st.group_by = [self.expr()]
            while self.at("op", ","):
                self.next()
                st.group_by.append(self.expr())
        if self.at("HAVING"):
            self.next()
            st.having = self.expr()
        if self.at("ORDER"):
            self.next()
            self.eat("BY")
            st.order_by = self.order_items()
        if self.at("LIMIT"):
            self.next()
            st.limit = int(self.eat("num"))
            if self.at("OFFSET"):
                self.next()
                st.offset = int(self.eat("num"))
        return st

    def select_list(self):
        items = []
        while True:
            if self.at("op", "*"):
                self.next()
                items.append((Star(None), None))
            else:
                e = self.expr()
                alias = None
                if self.at("AS"):
                    self.next()
                    alias = str(self.next()[1])
                elif self.at("id") and not self._starts_clause():
                    alias = str(self.next()[1])
                items.append((e, alias))
            if self.at("op", ","):
                self.next()
                continue
            break
        return items

    def _starts_clause(self):
        return self.peek()[0] in {"FROM", "WHERE", "GROUP", "HAVING", "ORDER",
                                  "LIMIT", "JOIN", "INNER", "LEFT", "RIGHT",
                                  "CROSS", "ON", "AS"}

    def from_item(self):
        left = self.table_factor()
        while True:
            if self.at("INNER") or self.at("CROSS") or self.at("LEFT") or self.at("RIGHT"):
                kind = "INNER"
                if self.at("INNER") or self.at("CROSS") or self.at("LEFT") or self.at("RIGHT"):
                    kind = self.next()[0]
                if self.at("OUTER"):
                    self.next()
                self.eat("JOIN")
                right = self.table_factor()
                on = None
                if self.at("ON"):
                    self.next()
                    on = self.expr()
                left = JoinClause(kind if kind != "CROSS" else "INNER", left, right, on)
            elif self.at("JOIN"):
                self.next()
                right = self.table_factor()
                on = None
                if self.at("ON"):
                    self.next()
                    on = self.expr()
                left = JoinClause("INNER", left, right, on)
            elif self.at("op", ","):
                self.next()
                right = self.table_factor()
                left = JoinClause("INNER", left, right, None)
            else:
                return left

    def table_factor(self):
        name = str(self.next()[1])
        alias = None
        if self.at("AS"):
            self.next()
            alias = str(self.next()[1])
        elif self.at("id"):
            alias = str(self.next()[1])
        return TableRef(name, alias)

    def order_items(self):
        items = []
        while True:
            e = self.expr()
            desc = False
            if self.at("ASC"):
                self.next()
            elif self.at("DESC"):
                desc = True
                self.next()
            items.append((e, desc))
            if self.at("op", ","):
                self.next()
                continue
            break
        return items

    # ----- expressions (precedence climbing) -----

    def expr(self):
        return self.or_expr()

    def or_expr(self):
        l = self.and_expr()
        while self.at("OR"):
            self.next()
            l = Bin("OR", l, self.and_expr())
        return l

    def and_expr(self):
        l = self.not_expr()
        while self.at("AND"):
            self.next()
            l = Bin("AND", l, self.not_expr())
        return l

    def not_expr(self):
        if self.at("NOT"):
            self.next()
            return Un("NOT", self.not_expr())
        return self.cmp_expr()

    def cmp_expr(self):
        if self.at("EXISTS"):
            self.next()
            self.eat("op", "(")
            q = self.parse_select()
            self.eat("op", ")")
            return ExistsSubq(q, False)
        l = self.add_expr()
        while True:
            k, v = self.peek()
            if k == "NOT" and self.peek(1)[0] == "IN":
                self.next()
                self.next()
                return self._in_rhs(l, negated=True)
            if k == "op" and v in ("=", "<>", "!=", "<", "<=", ">", ">="):
                op = self.next()[1]
                if self.at("op", "(") and self.peek(1)[0] == "SELECT":
                    self.next()
                    q = self.parse_select()
                    self.eat("op", ")")
                    l = CmpSubq(op if op != "!=" else "<>", l, q)
                else:
                    r = self.add_expr()
                    l = Bin(op if op != "!=" else "<>", l, r)
                continue
            if k == "IS":
                self.next()
                neg = False
                if self.at("NOT"):
                    self.next()
                    neg = True
                self.eat("NULL")
                l = Un("ISNOTNULL" if neg else "ISNULL", l)
                continue
            if k == "LIKE":
                self.next()
                pat = self.eat("str")
                l = Like(l, pat)
                continue
            if k == "BETWEEN":
                self.next()
                lo = self.add_expr()
                self.eat("AND")
                hi = self.add_expr()
                l = Bin("AND", Bin(">=", l, lo), Bin("<=", l, hi))
                continue
            if k == "IN":
                self.next()
                return self._in_rhs(l, negated=False)
            return l

    def _in_rhs(self, lhs, negated):
        self.eat("op", "(")
        if self.at("SELECT"):
            q = self.parse_select()
            self.eat("op", ")")
            return InSubq(lhs, q, None, negated)
        vals = []
        vals.append(self.expr())
        while self.at("op", ","):
            self.next()
            vals.append(self.expr())
        self.eat("op", ")")
        return InSubq(lhs, None, tuple(vals), negated)

    def add_expr(self):
        l = self.mul_expr()
        while self.at("op", "+") or self.at("op", "-"):
            op = self.next()[1]
            l = Bin(op, l, self.mul_expr())
        return l

    def mul_expr(self):
        l = self.unary()
        while self.at("op", "*") or self.at("op", "/"):
            op = self.next()[1]
            l = Bin(op, l, self.unary())
        return l

    def unary(self):
        if self.at("op", "-"):
            self.next()
            return Un("-", self.unary())
        return self.primary()

    def primary(self):
        k, v = self.peek()
        if k == "num":
            self.next()
            return Lit(v)
        if k == "str":
            self.next()
            return Lit(v)
        if k == "NULL":
            self.next()
            return Lit(None)
        if k == "CASE":
            self.next()
            operand = None
            if not self.at("WHEN"):
                operand = self.expr()
            whens = []
            while self.at("WHEN"):
                self.next()
                w = self.expr()
                self.eat("THEN")
                t = self.expr()
                whens.append((w, t))
            els = None
            if self.at("ELSE"):
                self.next()
                els = self.expr()
            self.eat("END")
            return Case(operand, tuple(whens), els)
        if k in ("COUNT", "SUM", "AVG", "MIN", "MAX"):
            self.next()
            self.eat("op", "(")
            if k == "COUNT" and self.at("op", "*"):
                self.next()
                self.eat("op", ")")
                return FuncCall("COUNT", None)
            dist = False
            if self.at("DISTINCT"):
                dist = True
                self.next()
            a = self.expr()
            self.eat("op", ")")
            return FuncCall(k, a, dist)
        if k == "op" and v == "(":
            self.next()
            if self.at("SELECT"):
                raise ParseError("scalar subquery only allowed in comparisons")
            e = self.expr()
            self.eat("op", ")")
            return e
        if k == "id":
            name = str(self.next()[1])
            if self.at("op", "."):
                self.next()
                k2, v2 = self.next()
                return Col(str(v2), name)
            return Col(name)
        raise ParseError(f"unexpected token {v!r}")

    def parse(self):
        st = self.parse_select()
        self.eat("eof")
        return st


def parse(sql: str) -> SelectStmt:
    return Parser(sql).parse()
