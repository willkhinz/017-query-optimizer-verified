from __future__ import annotations
from dataclasses import dataclass, field

from ..sql.parser import parse
from ..sql import ast as A
from ..exec.engine import Database, execute
from ..stats.stats import analyze_db
from ..est.cardinality import Estimator
from ..cost.model import CostModel
from .logical import Builder, lower_naive
from .transform import decorrelate, pushdown
from .search import replace_groups, DP_LIMIT_DEFAULT
from . import physical


def get_tstats(db: Database):
    ts = getattr(db, "_tstats", None)
    if ts is None:
        ts = analyze_db(db)
        db._tstats = ts
    return ts


@dataclass
class PlanBundle:
    op: object
    root: object
    explain_text: str = ""
    alternatives: list = field(default_factory=list)
    naive_op: object = None


def optimize(db: Database, sql, debug=False, dp_limit=DP_LIMIT_DEFAULT,
             tstats=None) -> PlanBundle:
    stmt = parse(sql) if isinstance(sql, str) else sql
    root = Builder(db).build(stmt)
    tstats = tstats or get_tstats(db)
    est = Estimator(tstats)
    model = CostModel()

    r1 = decorrelate(root)
    r2 = pushdown(r1)
    alts = [] if debug else None
    r3 = replace_groups(r2, tstats, model, dp_limit=dp_limit,
                        alternatives_out=alts)
    try:
        est.estimate(r3)
    except Exception:
        pass

    def annotate(n):
        for x in n.walk():
            pass
        return n
    op = physical.lower(db, r3, tstats, model)
    # propagate logical estimates onto engine ops by matching structure
    _sync_est(op, r3)
    expl = op.explain()
    if debug and alts:
        expl += "\n\nalternatives considered (per inner-join group):\n"
        for a in alts:
            expl += f"  {a}\n"
    return PlanBundle(op=op, root=r3, explain_text=expl, alternatives=alts or [])


def _sync_est(op, lnode):
    """Walk both trees in lockstep where shapes match; attach est_rows."""
    stack = [(op, lnode)]
    while stack:
        o, ln = stack.pop()
        est = getattr(ln, "est_rows", None)
        if est is not None:
            o.est_rows = float(est)
        kids_l = getattr(ln, "children", [])
        if isinstance(ln, A.SelectStmt):
            continue
        # LOutput lowers into chain; map first child only for others
        from .logical import LOutput as _LO, LAgg as _LAgg
        if isinstance(ln, _LO):
            continue  # projection chain differs; skip deep sync
        lc = list(o.children)
        if len(lc) == len(kids_l):
            for a, b in zip(lc, kids_l):
                stack.append((a, b))


def run_naive(db: Database, sql):
    stmt = parse(sql) if isinstance(sql, str) else sql
    root = Builder(db).build(stmt)
    op = lower_naive(db, root)
    rows, stats = execute(None, op)
    return [tuple(r) for r in rows], stats, op


def run_optimized(db: Database, sql, debug=False):
    bundle = optimize(db, sql, debug=debug)
    rows, stats = execute(None, bundle.op)
    return [tuple(r) for r in rows], stats, bundle
