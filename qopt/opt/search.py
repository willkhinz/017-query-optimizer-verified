from __future__ import annotations
import itertools
import random
from dataclasses import dataclass

from ..sql import ast as A
from .logical import LNode, Rel, LJoin, LFilter
from .cardinality_helpers import conj, eq_sides, expr_cols
from ..cost.model import CostModel


DP_LIMIT_DEFAULT = 10


# ---------------- leaf/group helpers ----------------

def _root_rel(u):
    return u.children[0] if isinstance(u, LFilter) else u


def _unit_info(u_node, tstats):
    from ..est.cardinality import Estimator
    rel = u_node
    filt = None
    if isinstance(u_node, LFilter):
        filt = u_node.pred
        rel = u_node.children[0]
    ts = tstats.get(rel.table)
    sel = 1.0
    if ts and filt is not None:
        e = Estimator(tstats)
        sel = e.filter_sel(ts, conj(filt), u_node.children[0].schema)
    full_n = float(ts.nrows if ts else 0)
    card = full_n * min(1.0, sel)
    ndvs = {}
    if ts:
        for cname, cs in ts.cols.items():
            ndvs[(rel.alias, cname)] = max(1, cs.ndv)
    return card, ndvs, full_n


def collect_group(node: LNode):
    """Pure inner-join tree over >=2 leaves -> (units, conds, schema)."""
    units, conds = [], []

    def walk(n):
        if isinstance(n, Rel) or \
                (isinstance(n, LFilter) and isinstance(n.children[0], Rel)):
            units.append(n)
            return
        if isinstance(n, LFilter):
            # transparent carrier: harvest its conjuncts (multi-table or
            # deferred singles) and continue through it
            walk(n.children[0])
            conds.extend(conj(n.pred))
            return
        if isinstance(n, LJoin) and n.kind == "INNER":
            walk(n.children[0])
            walk(n.children[1])
            conds.extend(conj(n.cond))
            return
        raise ValueError("boundary")

    try:
        walk(node)
    except ValueError:
        return None
    if len(units) < 2:
        return None
    return units, conds, node.schema


# ---------------- plan repr ----------------

@dataclass
class PPlan:
    kind: str
    unit_idx: int = -1
    left: "PPlan | None" = None
    right: "PPlan | None" = None
    cond: object = None
    method: str = "nl"
    cost: float = 0.0
    card: float = 1.0
    alset: frozenset = frozenset()

    def conds(self):
        out = []
        st = [self]
        while st:
            p = st.pop()
            if p.kind == "leaf":
                continue
            if p.cond is not None:
                out.extend(conj(p.cond))
            st.append(p.left)
            st.append(p.right)
        return out


class JoinCardCost:
    def __init__(self, tstats, model: CostModel):
        self.tstats = tstats
        self.model = model

    def join_card(self, l_card, r_card, l_ndvs, r_ndvs, equi, n_resid):
        out = l_card * r_card
        seen = set()
        for ((ln_, lc_), (rn_, rc_)) in equi:
            key = frozenset((ln_ + "." + lc_, rn_ + "." + rc_))
            if key in seen:
                continue
            seen.add(key)
            ndl = l_ndvs.get((ln_, lc_), max(2.0, l_card))
            ndr = r_ndvs.get((rn_, rc_), max(2.0, r_card))
            out *= min(1.0, max(1e-6, 1.0 / max(ndl, ndr)))
        out *= 0.25 ** n_resid
        return max(1.0, out)

    def method_cost(self, method, l_card, r_card, out_card):
        m = self.model
        if method == "hash":
            return m.hash_join(l_card, r_card, out_card)
        if method == "merge":
            return m.sort(l_card) + m.sort(r_card) + m.merge_join(l_card, r_card, out_card)
        return m.nl_join(l_card, r_card, out_card)


def _equi_resid(cs):
    equi, resid = [], []
    for c in cs:
        s = eq_sides(c)
        if s:
            equi.append(s)
        else:
            resid.append(c)
    return equi, resid


def _and_all(cs):
    e = None
    for c in cs:
        e = c if e is None else A.Bin("AND", e, c)
    return e


# ---------------- predicate bookkeeping ----------------

class PredIndex:
    """Conjuncts indexed by the set of unit ALIASES they mention."""

    def __init__(self, units, conds):
        self.units = units
        self.alias_to_unit = {_root_rel(u).alias: i for i, u in enumerate(units)}
        self.by_set: dict = {}
        self.loose: list = []
        for c in conds:
            s = self.owners(c)
            if s:
                self.by_set.setdefault(frozenset(s), []).append(c)
            else:
                self.loose.append(c)

    def owners(self, c):
        """Return the frozenset of unit aliases this conjunct touches,
        or None when it cannot be attributed safely."""
        s = set()
        for col in expr_cols(c):
            if col.qual is not None:
                if col.qual not in self.alias_to_unit:
                    return None
                s.add(col.qual)
            else:
                hits = [u for u in self.units
                        if any(cc == col.name for _a, cc in _root_rel(u).schema)]
                if len(hits) != 1:
                    return None
                s.add(_root_rel(hits[0]).alias)
        return frozenset(s)

    def spanning(self, la: frozenset, rb: frozenset):
        uni = la | rb
        out = []
        for s, lst in self.by_set.items():
            if s and s <= uni and (s & la) and (s & rb):
                out.extend(lst)
        return out


def _make_pred_index(units, conds):
    return PredIndex(units, conds)


# ---------------- exact DP ----------------

def dp_search(units, conds, jcc, alternatives_out=None):
    n = len(units)
    pi = _make_pred_index(units, conds)
    cards, ndvs_list, alias_of, full_ns = [], [], [], []
    for u in units:
        c, ndv, fn_ = _unit_info(u, jcc.tstats)
        cards.append(c)
        ndvs_list.append(ndv)
        full_ns.append(fn_)
        alias_of.append(_root_rel(u).alias)

    def leaf_cost(i):
        return jcc.model.scan(full_ns[i]) + jcc.model.filter(full_ns[i])

    best: dict = {}
    for i in range(n):
        best[frozenset([i])] = PPlan("leaf", unit_idx=i,
                                     cost=leaf_cost(i),
                                     card=cards[i],
                                     alset=frozenset([alias_of[i]]))
    full_mask = (1 << n) - 1
    masks = sorted((m for m in range(3, full_mask + 1)),
                   key=lambda m: bin(m).count("1"))
    for S in masks:
        if bin(S).count("1") < 2:
            continue
        members = frozenset(i for i in range(n) if S >> i & 1)
        first = min(members)
        sub = (S - 1) & S
        cands = []
        while sub:
            comp = S & ~sub
            if (sub >> first) & 1 and sub < comp:
                A_ = frozenset(i for i in range(n) if sub >> i & 1)
                B_ = frozenset(i for i in range(n) if comp >> i & 1)
                pa, pb = best.get(A_), best.get(B_)
                if pa is not None and pb is not None:
                    cs = pi.spanning(pa.alset, pb.alset)
                    equi, resid = _equi_resid(cs)
                    merged_l, merged_r = {}, {}
                    _collect_ndvs(pa, ndvs_list, merged_l)
                    _collect_ndvs(pb, ndvs_list, merged_r)
                    out_card = jcc.join_card(pa.card, pb.card, merged_l,
                                             merged_r, equi, len(resid))
                    cond_ast = _and_all(cs) if cs else None
                    for meth in (("hash", "merge") if equi else ("nl",)):
                        mc = jcc.method_cost(meth, pa.card, pb.card, out_card)
                        cands.append((pa.cost + pb.cost + mc, meth, cond_ast,
                                      out_card, pa, pb, len(cands)))
            sub = (sub - 1) & S
        if cands:
            cands.sort(key=lambda t: (t[0], {"hash": 0, "merge": 1, "nl": 2}[t[1]],
                                      t[6]))
            total, meth, cond_ast, oc, pa, pb, _ = cands[0]
            if alternatives_out is not None and S == full_mask:
                for t2 in cands[:10]:
                    alternatives_out.append({
                        "cost": t2[0], "method": t2[1],
                        "left": sorted(t2[4].alset), "right": sorted(t2[5].alset),
                        "chosen": t2 is cands[0]})
            best[members] = PPlan("join", left=pa, right=pb, cond=cond_ast,
                                  method=meth, cost=total, card=oc,
                                  alset=pa.alset | pb.alset)
    plan = best.get(frozenset(range(n)))
    if plan is None:
        return None, conds
    used = set(map(id, plan.conds()))
    leftover = [c for c in conds if id(c) not in used]
    return plan, leftover


def _collect_ndvs(plan, ndvs_list, out):
    st = [plan]
    while st:
        p = st.pop()
        if p.kind == "leaf":
            out.update(ndvs_list[p.unit_idx])
        else:
            st.append(p.left)
            st.append(p.right)


def pplan_to_logical(p: PPlan, units) -> LNode:
    if p.kind == "leaf":
        return units[p.unit_idx]
    left = pplan_to_logical(p.left, units)
    right = pplan_to_logical(p.right, units)
    jn = LJoin("INNER", left, right, p.cond)
    jn.method_hint = p.method
    return jn


# ---------------- greedy ----------------

def greedy_search(units, conds, jcc):
    n = len(units)
    pi = _make_pred_index(units, conds)
    cards, ndvs_list, alias_of, full_ns = [], [], [], []
    for u in units:
        c, ndv, fn_ = _unit_info(u, jcc.tstats)
        cards.append(c)
        ndvs_list.append(ndv)
        full_ns.append(fn_)
        alias_of.append(_root_rel(u).alias)

    def pair_conds(a: frozenset, b: frozenset):
        return pi.spanning(a, b)

    def leaf_cost(i):
        return jcc.model.scan(full_ns[i]) + jcc.model.filter(full_ns[i])

    # seed cheapest pair
    best_seed = None
    for i, j in itertools.combinations(range(n), 2):
        cs = pair_conds(frozenset([alias_of[i]]), frozenset([alias_of[j]]))
        equi, resid = _equi_resid(cs)
        card = jcc.join_card(cards[i], cards[j], ndvs_list[i], ndvs_list[j],
                             equi, len(resid))
        meth = "hash" if equi else "nl"
        cost = leaf_cost(i) + leaf_cost(j) + \
            jcc.method_cost(meth, cards[i], cards[j], card)
        if best_seed is None or cost < best_seed[0]:
            best_seed = (cost, i, j, card, meth, _and_all(cs))
    _, i, j, card, meth, cond_ij = best_seed
    cur = PPlan("join",
                left=PPlan("leaf", unit_idx=i, cost=leaf_cost(i),
                           card=cards[i], alset=frozenset([alias_of[i]])),
                right=PPlan("leaf", unit_idx=j, cost=leaf_cost(j),
                            card=cards[j], alset=frozenset([alias_of[j]])),
                cond=cond_ij, method=meth,
                cost=_seed_total(jcc, cards, full_ns, i, j, card, meth),
                card=card, alset=frozenset([alias_of[i], alias_of[j]]))
    members = cur.alset
    while len(members) < n:
        cands = []
        for k in range(n):
            if alias_of[k] in members:
                continue
            cs = pair_conds(members, frozenset([alias_of[k]]))
            equi, resid = _equi_resid(cs)
            merged = {}
            _collect_ndvs(cur, ndvs_list, merged)
            merged.update(ndvs_list[k])
            card_k = jcc.join_card(cur.card, cards[k], merged, {}, equi, len(resid))
            meth_k = "hash" if equi else "nl"
            cost_k = cur.cost + leaf_cost(k) + \
                jcc.method_cost(meth_k, cur.card, cards[k], card_k)
            cands.append((cost_k, alias_of[k], k, card_k, meth_k, _and_all(cs)))
        if not cands:
            break
        cands.sort(key=lambda t: (t[0], t[1]))
        cost_k, _al, k, card_k, meth_k, cond_k = cands[0]
        cur = PPlan("join", left=cur,
                    right=PPlan("leaf", unit_idx=k,
                                cost=leaf_cost(k),
                                card=cards[k], alset=frozenset([alias_of[k]])),
                    cond=cond_k, method=meth_k, cost=cost_k, card=card_k,
                    alset=cur.alset | frozenset([alias_of[k]]))
        members = cur.alset
    used = set(map(id, cur.conds()))
    leftover = [c for c in conds if id(c) not in used]
    return cur, leftover


def _pair_method_cost(jcc, cards, i, j, card, meth):
    return jcc.method_cost(meth, cards[i], cards[j], card)


# ---------------- randomized proxy ----------------

def randomized_best(units, conds, jcc, budget_ms=1500, seed=0):
    rnd = random.Random(seed)
    import time as _time
    n = len(units)
    alias_of = [_root_rel(u).alias for u in units]
    cards, ndvs_list, full_ns = [], [], []
    for u in units:
        c, ndv, fn_ = _unit_info(u, jcc.tstats)
        cards.append(c)
        ndvs_list.append(ndv)
        full_ns.append(fn_)
    leaf_costs = [jcc.model.scan(f) + jcc.model.filter(f) for f in full_ns]
    pi = _make_pred_index(units, conds)

    t0 = _time.perf_counter()
    best = None
    tries = 0
    while True:
        elapsed_ms = (_time.perf_counter() - t0) * 1000
        if tries >= 30 and elapsed_ms >= budget_ms:
            break
        tries += 1
        perm = list(range(n))
        rnd.shuffle(perm)
        plan = _eval_order(perm, alias_of, cards, ndvs_list, pi, jcc)
        if plan is not None and (best is None or plan[0].cost < best[0].cost):
            best = plan
    return best, tries


def _eval_order(order, alias_of, cards, ndvs_list, pi, jcc):
    k0 = order[0]
    cur = PPlan("leaf", unit_idx=k0, cost=leaf_costs[k0],
                card=cards[k0], alset=frozenset([alias_of[k0]]))
    for pos in range(1, len(order)):
        k = order[pos]
        cs = pi.spanning(cur.alset, frozenset([alias_of[k]]))
        equi, resid = _equi_resid(cs)
        merged = {}
        _collect_ndvs(cur, ndvs_list, merged)
        merged.update(ndvs_list[k])
        card = jcc.join_card(cur.card, cards[k], merged, {}, equi, len(resid))
        meth = "hash" if equi else "nl"
        cost = cur.cost + leaf_costs[k] + \
            jcc.method_cost(meth, cur.card, cards[k], card)
        cur = PPlan("join", left=cur,
                    right=PPlan("leaf", unit_idx=k,
                                cost=leaf_costs[k],
                                card=cards[k], alset=frozenset([alias_of[k]])),
                    cond=_and_all(resid + cs), method=meth, cost=cost,
                    card=card, alset=cur.alset | frozenset([alias_of[k]]))
    used = set(map(id, cur.conds()))
    leftover = [c for c in pi.loose + [c2 for lst in pi.by_set.values()
                                       for c2 in lst] if id(c2) not in used]
    return cur, leftover


# ---------------- group replacement driver ----------------

def replace_groups(root: LNode, tstats, model: CostModel,
                   dp_limit=DP_LIMIT_DEFAULT, alternatives_out=None):
    kids = [replace_groups(c, tstats, model, dp_limit, alternatives_out)
            for c in root.children]
    if any(k is not c for k, c in zip(kids, root.children)):
        root = _copy_with_children(root, kids)

    g = collect_group(root)
    if g is None:
        return root
    units, conds, schema = g
    if len(units) < 2:
        return root
    jcc = JoinCardCost(tstats, model)
    if len(units) <= dp_limit:
        plan, leftover = dp_search(units, conds, jcc)
    else:
        plan, leftover = greedy_search(units, conds, jcc)
    if plan is None:
        return root
    new_root = pplan_to_logical(plan, units)
    if leftover:
        new_root = LFilter(new_root, _and_all(leftover))
    if alternatives_out is not None:
        alternatives_out.append({
            "tables": sorted(_root_rel(u).alias for u in units),
            "chosen_est_cost": plan.cost,
            "strategy": "dp" if len(units) <= dp_limit else "greedy",
        })
    return new_root


def _copy_with_children(node, kids):
    import copy
    n2 = copy.copy(node)
    n2.children = list(kids)
    return n2
