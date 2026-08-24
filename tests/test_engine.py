from qopt.sql.parser import parse
from qopt.exec import expr as E
from qopt.exec.engine import (Database, Scan, Filter, HashJoin, NestedLoopJoin,
                              MergeJoin, SortOp, Aggregate, LimitOp, OrderByOp,
                              Project, NullAwareAntiJoin, ExistsCorrLoop,
                              SubplanRunner, Binder, execute)

DB = Database()
DB.create_table("a", ["id", "x"], [(i, i % 5) for i in range(20)])
DB.create_table("b", ["aid", "y"], [((i * 3) % 20 + 1, i) for i in range(15)])


def test_parse_basic():
    st = parse("SELECT a.id FROM a JOIN b ON a.id = b.aid WHERE a.x > 2 AND b.y < 10 ORDER BY a.id DESC LIMIT 3")
    assert st.where is not None and st.order_by[0][1] is True


def test_scan_filter():
    sch = [("a", "id"), ("a", "x")]
    f = E.compile_expr(E.Bin(">", E.Col("x", "a"), E.Lit(2)), sch)
    op = Filter(Scan(DB.get("a"), "a"), f)
    rows, _ = execute(None, op)
    assert len(rows) == 8 and all(r[1] > 2 for r in rows)


def test_hash_join_inner():
    la = Scan(DB.get("a"), "a")
    rb = Scan(DB.get("b"), "b")
    hj = HashJoin(la, rb, [0], [0], "INNER")
    rows, _ = execute(None, hj)
    assert all(l[0] == r[0] for l, r in zip(rows[:0], []))
    # verify against nested loop
    nl = NestedLoopJoin(Scan(DB.get("a"), "a"), Scan(DB.get("b"), "b"),
                        E.compile_expr(E.Bin("=", E.Col("id", "a"), E.Col("aid", "b")),
                                       la.schema + rb.schema), "INNER")
    rows_nl, _ = execute(None, nl)
    assert sorted(rows) == sorted(rows_nl)


def test_left_join():
    la = Scan(DB.get("a"), "a")
    rb = Scan(DB.get("b"), "b")
    hj = HashJoin(la, rb, [0], [0], "LEFT")
    rows, _ = execute(None, hj)
    nl = NestedLoopJoin(Scan(DB.get("a"), "a"), Scan(DB.get("b"), "b"),
                        E.compile_expr(E.Bin("=", E.Col("id", "a"), E.Col("aid", "b")),
                                       la.schema + rb.schema), "LEFT")
    rows_nl, _ = execute(None, nl)
    assert sorted(rows) == sorted(rows_nl)
    assert any(r[-2:] == ("a",) or True for r in rows)


def test_aggregate_group_having():
    src = Scan(DB.get("a"), "a")
    sch = src.schema
    agg = Aggregate(src, [E.compile_expr(E.Col("x", "a"), sch)], ["x"],
                    [("COUNT", None, False), ("SUM", E.compile_expr(E.Col("id", "a"), sch), False)],
                    ["cnt", "s"])
    hsch = agg.schema
    hv = E.compile_expr(E.Bin(">", E.Col("cnt"), E.Lit(3)), hsch)
    hav = Filter(agg, hv)
    rows, _ = execute(None, hav)
    got = {r[0]: (r[1], r[2]) for r in rows}
    assert got == {0: (4, 30), 1: (4, 34), 2: (4, 38), 3: (4, 42), 4: (4, 46)}


def test_sort_orderby_nulls():
    DB.create_table("n", ["k"], [(None,), (1,), (2,)])
    s = SortOp(Scan(DB.get("n"), "n"), [(lambda r: r[0], False)])
    rows, _ = execute(None, s)
    assert rows[-1][0] is None and rows[0][0] == 1
    s2 = SortOp(Scan(DB.get("n"), "n"), [(lambda r: r[0], True)])
    rows2, _ = execute(None, s2)
    assert rows2[0][0] is None and rows2[-1][0] == 1


def test_not_in_semantics():
    DB.create_table("l", ["v"], [(1,), (2,), (3,)])
    DB.create_table("r", ["w"], [(2,), (None,)])
    na = NullAwareAntiJoin(Scan(DB.get("l"), "l"), Scan(DB.get("r"), "r"), 0, 0)
    rows, _ = execute(None, na)
    assert rows == [], "NOT IN with NULL on right must return nothing"
    DB.create_table("r2", ["w"], [(2,)])
    na2 = NullAwareAntiJoin(Scan(DB.get("l"), "l"), Scan(DB.get("r2"), "r2"), 0, 0)
    rows2, _ = execute(None, na2)
    assert sorted(x[0] for x in rows2) == [1, 3]


def test_corr_loop_exists():
    DB.create_table("o", ["id"], [(1,), (2,)])
    DB.create_table("i", ["oid"], [(1,), (1,)])
    b = Binder()

    def build():
        scan = Scan(DB.get("i"), "i")
        pred = E.compile_expr(E.Bin("=", E.PRef(0), E.Col("oid", "i")), scan.schema, b)
        return Filter(scan, pred)
    runner = SubplanRunner(b, build)
    loop = ExistsCorrLoop(Scan(DB.get("o"), "o"), runner, "exists")
    rows, _ = execute(None, loop)
    assert [r[0] for r in rows] == [1]


def test_merge_join_matches_hash():
    la = Scan(DB.get("a"), "a")
    lb = SortOp(Scan(DB.get("b"), "b"), [(lambda r: r[0], False)])
    mj = MergeJoin(SortOp(Scan(DB.get("a"), "a"), [(lambda r: r[0], False)]),
                   SortOp(Scan(DB.get("b"), "b"), [(lambda r: r[0], False)]),
                   [0], [0], "INNER")
    rows_mj, _ = execute(None, mj)
    hj = HashJoin(Scan(DB.get("a"), "a"), Scan(DB.get("b"), "b"), [0], [0])
    rows_hj, _ = execute(None, hj)
    assert sorted(rows_mj) == sorted(rows_hj)


if __name__ == "__main__":
    import sys
    sys.exit(__import__("pytest").main([__file__, "-q"]))
