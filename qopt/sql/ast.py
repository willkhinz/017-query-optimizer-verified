from __future__ import annotations
from dataclasses import dataclass, field


# ---------- Expressions ----------

@dataclass(frozen=True)
class Col:
    name: str
    qual: str | None = None


@dataclass(frozen=True)
class Lit:
    val: object


@dataclass(frozen=True)
class Bin:
    op: str  # + - * / = <> < <= > >= AND OR
    l: "Expr"
    r: "Expr"


@dataclass(frozen=True)
class Un:
    op: str  # NOT - ISNULL ISNOTNULL
    e: "Expr"


@dataclass(frozen=True)
class Like:
    e: "Expr"
    pat: str


@dataclass(frozen=True)
class Case:
    operand: "Expr | None"
    whens: tuple  # ((when_expr, then_expr), ...)
    els: "Expr | None"


@dataclass(frozen=True)
class FuncCall:
    name: str  # COUNT SUM AVG MIN MAX
    arg: "Expr | None"   # None => COUNT(*)
    distinct: bool = False


@dataclass(frozen=True)
class CmpSubq:
    op: str              # = <> < <= > >=
    lhs: "Expr"
    query: "SelectStmt"


@dataclass(frozen=True)
class ExistsSubq:
    query: "SelectStmt"
    negated: bool = False


@dataclass(frozen=True)
class InSubq:
    lhs: "Expr"
    query: "SelectStmt | None"   # None when value list
    values: tuple | None = None
    negated: bool = False


Expr = Col | Lit | Bin | Un | Like | Case

CMP_OPS = {"=", "<>", "!=", "<", "<=", ">", ">="}


# ---------- Subqueries ----------

@dataclass
class SubqueryRef:
    query: "SelectStmt"
    kind: str            # 'exists' | 'in' | 'notin' | 'scalar'
    lhs: Expr | None = None   # for in/notin/scalar comparisons
    negated: bool = False     # for NOT EXISTS handled via kind


# ---------- Query AST ----------

@dataclass
class TableRef:
    name: str
    alias: str | None = None

    @property
    def alt(self) -> str:
        return self.alias or self.name


@dataclass
class JoinClause:
    kind: str                 # INNER LEFT RIGHT CROSS
    left: "FromItem"
    right: "FromItem"
    on: Expr | None = None


FromItem = TableRef | JoinClause


@dataclass
class SelectStmt:
    distinct: bool = False
    items: list = field(default_factory=list)          # (expr, alias|None)
    from_: FromItem | None = None
    where: Expr | None = None
    group_by: list = field(default_factory=list)       # [Expr]
    having: Expr | None = None
    order_by: list = field(default_factory=list)       # [(Expr, desc_bool)]
    limit: int | None = None
    offset: int = 0


@dataclass
class Star:
    qual: str | None = None
