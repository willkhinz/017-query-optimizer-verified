from __future__ import annotations
import random


def gen_join_query(spec, rnd: random.Random, ntables=4, allow_subquery=True,
                   allow_outer=True, allow_agg=True, alias_prefix=""):
    tables = spec["tables"]
    edges = spec["fk_edges"]
    fcols = spec["filter_cols"]

    connected = {t for e in edges for t in (e[0], e[2])}
    start = rnd.choice(sorted(connected))
    chosen = [start]
    conns = []
    guard = 0
    while len(chosen) < ntables and guard < 80:
        guard += 1
        opts = []
        for (a, ac, b, bc) in edges:
            if a in chosen and b not in chosen:
                opts.append((b, a, ac, bc))
            elif b in chosen and a not in chosen:
                opts.append((a, b, bc, ac))
        if not opts:
            break
        newt, oldt, oldc, newc = rnd.choice(opts)
        chosen.append(newt)
        conns.append((newt, newc, oldt, oldc))

    aliases = {}
    for t in chosen:
        aliases[t] = t[0].lower() + str(rnd.randrange(1000, 9999)) + alias_prefix

    def col(t, c):
        return f"{aliases[t]}.{c}"

    # FROM chain
    frm = f"{chosen[0]} {aliases[chosen[0]]}"
    join_kinds = []
    for i, (nt, nc, ot, oc) in enumerate(conns):
        kind = "JOIN"
        if allow_outer and rnd.random() < 0.18 and i == len(conns) - 1:
            # LEFT JOIN as last hop keeps semantics simple
            kind = "LEFT JOIN"
        join_kinds.append(kind)
        extra = ""
        if kind == "LEFT JOIN" and rnd.random() < 0.6:
            fcs = fcols.get(nt, [])
            if fcs:
                fc, typ, rng = rnd.choice(fcs)
                if typ == "cat":
                    v = rnd.choice(rng)
                    extra = f" AND {col(nt, fc)} = '{v}'"
                else:
                    lo, hi = rng
                    cut = rnd.uniform(lo + (hi - lo) * .5, hi)
                    extra = f" AND {col(nt, fc)} <= {cut:.2f}"
        frm += f" {kind} {nt} {aliases[nt]} ON {col(nt,nc)} = {col(ot,oc)}{extra}"

    where = []
    for t in chosen[:-1]:
        fcs = fcols.get(t, [])
        if not fcs or rnd.random() < 0.3:
            continue
        fc, typ, rng = rnd.choice(fcs)
        if typ == "cat":
            v = rnd.choice(rng)
            if rnd.random() < 0.5:
                where.append(f"{col(t,fc)} = '{v}'")
            else:
                where.append(f"{col(t,fc)} != '{v}'")
        else:
            lo, hi = rng
            a_ = rnd.uniform(lo, hi - (hi - lo) * 0.05)
            b_ = rnd.uniform(a_, hi)
            style = rnd.random()
            if style < 0.45:
                where.append(f"{col(t,fc)} BETWEEN {a_:.2f} AND {b_:.2f}")
            elif style < 0.75:
                where.append(f"{col(t,fc)} > {a_:.2f}")
            else:
                where.append(f"{col(t,fc)} <= {b_:.2f}")

    subq_sql = None
    if allow_subquery and len(chosen) >= 2 and rnd.random() < 0.35:
        # correlated EXISTS on a fk edge not in the main chain
        outer_t = rnd.choice(chosen)
        cand_edges = [e for e in edges
                      if (e[2] == outer_t and e[0] not in chosen) or
                      (e[0] == outer_t and e[2] not in chosen)]
        if cand_edges:
            (a, ac, b, bc) = rnd.choice(cand_edges)
            inner_t, icol = (b, bc) if a == outer_t else (a, ac)
            ocol = ac if a == outer_t else bc
            ia = aliases[inner_t] if False else \
                "s" + str(rnd.randrange(1000, 9999))
            neg = "NOT " if rnd.random() < 0.35 else ""
            sfcs = fcols.get(inner_t, [])
            spred = ""
            if sfcs and rnd.random() < 0.7:
                fc, typ, rng = rnd.choice(sfcs)
                if typ == "cat":
                    spred = f" AND {ia}.{fc} = '{rnd.choice(rng)}'"
                else:
                    lo, hi = rng
                    spred = f" AND {ia}.{fc} > {lo + (hi-lo)*rnd.uniform(.3,.95):.2f}"
            subq_sql = (
                f"{neg}EXISTS (SELECT 1 FROM {inner_t} {ia} "
                f"WHERE {ia}.{icol} = {col(outer_t, ocol)}{spred})")

    parts = list(where) + ([subq_sql] if subq_sql else [])

    select_items = []
    group_cols = None
    agg_q = allow_agg and rnd.random() < 0.35 and len(chosen) >= 2
    if agg_q:
        gt = chosen[0]
        gcols = [c for c in tables[gt]]
        gc = rnd.choice(gcols)
        select_items.append(f"{col(gt,gc)}")
        agg_col_t = rnd.choice(chosen)
        aggf = rnd.choice(["COUNT(*)", "SUM", "AVG", "MAX"])
        numcols = {"orders": ["o_totalprice"], "lineitem": ["l_extendedprice",
                                                            "l_quantity"],
                   "customer": ["c_acctbal"], "part": ["p_retailprice"]}
        tgt = numcols.get(agg_col_t)
        if aggf == "COUNT(*)" or not tgt:
            select_items.append("COUNT(*) AS cnt")
        else:
            fc2 = rnd.choice(tgt)
            select_items.append(f"{aggf}({col(agg_col_t,fc2)}) AS val")
        group_cols = f"{col(gt,gc)}"
    else:
        for t in chosen[:3]:
            cs = tables[t]
            select_items.append(col(t, rnd.choice(cs)))

    sql = "SELECT " + ("DISTINCT " if (not agg_q and rnd.random() < .08) else "")
    sql += ", ".join(select_items)
    sql += "\nFROM " + frm
    if parts:
        sql += "\nWHERE " + " AND ".join(parts)
    if agg_q and group_cols:
        sql += "\nGROUP BY " + group_cols
        if rnd.random() < 0.5:
            sql += f"\nHAVING COUNT(*) > {rnd.randint(1, 8)}"
    if rnd.random() < 0.7:
        first_item = select_items[0].split(" AS ")[0]
        desc = " DESC" if rnd.random() < 0.5 else ""
        sql += f"\nORDER BY {first_item}{desc}"
        if rnd.random() < 0.6:
            sql += f"\nLIMIT {rnd.choice([5, 10, 20])}"
    return sql


def gen_corpus(db, spec, count, min_t=3, max_t=9, seed=0):
    rnd = random.Random(seed)
    out = []
    tries = 0
    while len(out) < count and tries < count * 10:
        tries += 1
        nt = rnd.randint(min_t, max_t)
        try:
            q = gen_join_query(spec, rnd, ntables=nt,
                               allow_subquery=rnd.random() < 0.4,
                               allow_outer=rnd.random() < 0.25)
            out.append(q)
        except Exception:
            continue
    return out
