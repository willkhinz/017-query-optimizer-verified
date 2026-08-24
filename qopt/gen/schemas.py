from __future__ import annotations
import math
import random
from ..exec.engine import Database


def _zipf(rnd, n, theta=1.2):
    x = rnd.random()
    # simple inverse-CDF sampling over ranks
    u = rnd.random()
    c = 1.0
    s = sum(1 / (i ** theta) for i in range(1, min(n, 1000) + 1))
    acc = 0.0
    for i in range(1, min(n, 1000) + 1):
        acc += (1 / (i ** theta)) / s
        if u <= acc:
            return i - 1
    return rnd.randrange(n)


def tpch_lite(scale=0.05, seed=7) -> Database:
    """Mini TPC-H-shaped warehouse: region<-nation<-customer<-orders<-lineitem,
    plus part/supplier feeding lineitem."""
    rnd = random.Random(seed)
    db = Database()
    db.create_table("region", ["r_regionkey", "r_name"],
                    [(i, ["AFRICA", "AMERICA", "ASIA", "EUROPE", "MIDDLE EAST"][i])
                     for i in range(5)])
    nations = [(i, i % 5, f"NATION_{i}") for i in range(25)]
    db.create_table("nation", ["n_nationkey", "n_regionkey", "n_name"], nations)
    ncust = int(400 * scale * 20)
    cust = []
    for i in range(ncust):
        bal = round(rnd.uniform(-999, 9999), 2)
        cust.append((i, rnd.randrange(25), bal))
    db.create_table("customer", ["c_custkey", "c_nationkey", "c_acctbal"], cust)
    nord = int(ncust * 2.5)
    orders = []
    for i in range(nord):
        ck = min(ncust - 1, int(abs(rnd.gauss(0, ncust / 4))))
        price = round(rnd.uniform(1000, 90000), 2)
        st = ["O", "F", "P"][rnd.randrange(3) if rnd.random() < .95 else 0]
        orders.append((i, ck, price, st, 800000 + rnd.randrange(2500)))
    db.create_table("orders", ["o_orderkey", "o_custkey", "o_totalprice",
                               "o_orderstatus", "o_orderdate"], orders)
    nli = int(nord * 2.2)
    lineitem = []
    for i in range(nli):
        ok = rnd.randrange(nord)
        li_p = round(max(100.0, orders[ok][2] / rnd.choice([1, 2, 3, 4])), 2)
        lineitem.append((i, ok, rnd.randrange(int(300 * scale * 20)),
                         rnd.randrange(int(80 * scale * 20)), li_p,
                         rnd.randint(1, 40)))
    db.create_table("lineitem", ["l_linenumber", "l_orderkey", "l_partkey",
                                 "l_suppkey", "l_extendedprice", "l_quantity"],
                    lineitem)
    npart = int(300 * scale * 20)
    parts = [(i, f"P{i%50}", round(rnd.uniform(1, 30), 2)) for i in range(npart)]
    db.create_table("part", ["p_partkey", "p_brand", "p_retailprice"], parts)
    nsupp = int(80 * scale * 20)
    supps = [(i, i % 25, round(rnd.uniform(0.5, 2.0), 3)) for i in range(nsupp)]
    db.create_table("supplier", ["s_suppkey", "s_nationkey", "s_acct"], supps)
    return db


def skewed(seed=11, nrows=4000, theta=1.1) -> Database:
    """Zipf-skewed fact + dim: hot keys dominate."""
    rnd = random.Random(seed)
    db = Database()
    dim = [(i, f"D{i}", rnd.randrange(10)) for i in range(200)]
    db.create_table("dim", ["d_key", "d_name", "d_grp"], dim)
    fact = []
    for i in range(nrows):
        k = _zipf(rnd, 200, theta)
        fact.append((i, k, rnd.randrange(100), rnd.randrange(1000)))
    db.create_table("fact", ["f_id", "f_dkey", "f_a", "f_b"], fact)
    return db


def adversarial(seed=13, nrows=16000) -> Database:
    """y is a deterministic function of x with 3% noise: designed to destroy
    independence-assumption estimates on x/y conjunctive filters."""
    rnd = random.Random(seed)
    db = Database()
    rows = []
    for i in range(nrows):
        x = rnd.randrange(1600)
        y = ((x // 16) % 100) if rnd.random() < 0.97 else rnd.randrange(100)
        z = rnd.randrange(200)
        w = rnd.randrange(50)
        rows.append((x, y, z, w))
    db.create_table("at", ["x", "y", "z", "w"], rows)
    lookup = [(i, f"L{i%37}", (i * 7) % 100) for i in range(1600)]
    db.create_table("al", ["a_x", "a_tag", "a_y2"], lookup)
    return db


SCHEMA_SPECS = {
    "tpch": {
        "tables": {
            "region": ["r_regionkey", "r_name"],
            "nation": ["n_nationkey", "n_regionkey", "n_name"],
            "customer": ["c_custkey", "c_nationkey", "c_acctbal"],
            "orders": ["o_orderkey", "o_custkey", "o_totalprice",
                       "o_orderstatus", "o_orderdate"],
            "lineitem": ["l_linenumber", "l_orderkey", "l_partkey",
                         "l_suppkey", "l_extendedprice", "l_quantity"],
            "part": ["p_partkey", "p_brand", "p_retailprice"],
            "supplier": ["s_suppkey", "s_nationkey", "s_acct"],
        },
        "fk_edges": [
            ("nation", "n_regionkey", "region", "r_regionkey"),
            ("customer", "c_nationkey", "nation", "n_nationkey"),
            ("orders", "o_custkey", "customer", "c_custkey"),
            ("lineitem", "l_orderkey", "orders", "o_orderkey"),
            ("lineitem", "l_partkey", "part", "p_partkey"),
            ("lineitem", "l_suppkey", "supplier", "s_suppkey"),
            ("supplier", "s_nationkey", "nation", "n_nationkey"),
        ],
        "filter_cols": {
            "customer": [("c_acctbal", "num", (-999, 9999))],
            "orders": [("o_totalprice", "num", (1000, 90000)),
                       ("o_orderstatus", "cat", ["O", "F", "P"]),
                       ("o_orderdate", "num", (800000, 800000 + 2499))],
            "lineitem": [("l_extendedprice", "num", (100, 90000)),
                         ("l_quantity", "num", (1, 40))],
            "part": [("p_retailprice", "num", (1, 30)),
                     ("p_brand", "cat", [f"P{i}" for i in range(50)])],
            "supplier": [("s_acct", "num", (0.5, 2.0))],
            "nation": [],
            "region": [("r_name", "cat",
                        ["AFRICA", "AMERICA", "ASIA", "EUROPE", "MIDDLE EAST"])],
        },
    },
}
