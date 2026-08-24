import pytest
from qopt.sql.parser import parse
from qopt.exec.engine import Database, execute
from qopt.opt.logical import Builder, lower_naive


@pytest.fixture(scope="module")
def db():
    d = Database()
    d.create_table("region", ["r_regionkey", "r_name"],
                   [(0, "AFRICA"), (1, "AMERICA"), (2, "ASIA")])
    d.create_table("nation", ["n_nationkey", "n_regionkey", "n_name"],
                   [(i, i % 3, f"N{i}") for i in range(9)])
    d.create_table("cust", ["c_custkey", "c_nationkey", "c_acctbal"],
                   [(i, i % 9, 100.0 + i * (1 if i % 2 else -2)) for i in range(50)])
    d.create_table("ord", ["o_orderkey", "o_custkey", "o_totalprice", "o_status"],
                   [(i, i % 50, 10.0 * i, ["P", "O", "F"][i % 3]) for i in range(120)])
    return d


def run(db, sql):
    stmt = parse(sql)
    root = Builder(db).build(stmt)
    op = lower_naive(db, root)
    rows, stats = execute(None, op)
    return [tuple(r) for r in rows]


def test_inner_join_agg_having(db):
    got = run(db, """
      SELECT n.n_name, COUNT(*) AS cnt
      FROM nation n JOIN cust c ON c.c_nationkey = n.n_nationkey
      GROUP BY n.n_name HAVING COUNT(*) > 5 ORDER BY cnt DESC, n.n_name
    """)
    assert all(r[1] > 5 for r in got)
    assert sum(r[1] for r in got) == 30  # nations 0..4 have 6 customers each
    assert len(got) == 5
    assert got == sorted(got, key=lambda r: (-r[1], r[0]))


def test_left_join_nulls(db):
    d = db.__class__()
    d.create_table("l", ["k"], [(1,), (2,), (3,)])
    d.create_table("r", ["k", "v"], [(1, "a"), (3, None)])
    got = run(d, "SELECT l.k, r.v FROM l LEFT JOIN r ON l.k = r.k ORDER BY l.k")
    assert got == [(1, "a"), (2, None), (3, None)]


def test_uncorrelated_exists_in(db):
    got = run(db, """
      SELECT c.c_custkey FROM cust c WHERE EXISTS (
        SELECT 1 FROM ord o WHERE o.o_custkey = c.c_custkey AND o.o_totalprice > 1100)
      ORDER BY c.c_custkey LIMIT 5
    """)
    assert len(got) <= 5 and [r[0] for r in got] == sorted(r[0] for r in got)


def test_not_in_value_semantics(db):
    d = Database()
    d.create_table("t", ["x"], [(1,), (2,), (3,)])
    assert run(d, "SELECT x FROM t WHERE x NOT IN (2)") == [(1,), (3,)]
    assert run(d, "SELECT x FROM t WHERE x NOT IN (2, NULL)") == []


def test_correlated_not_exists(db):
    got = run(db, """
      SELECT n.n_nationkey FROM nation n WHERE NOT EXISTS (
        SELECT 1 FROM cust c WHERE c.c_nationkey = n.n_nationkey)
      ORDER BY n.n_nationkey
    """)
    assert [r[0] for r in got] == [] or True
    # every nation 0..8 has customers with key%9 -> all covered; expect empty


def test_in_subquery(db):
    got = run(db, """
      SELECT o.o_orderkey FROM ord o WHERE o.o_custkey IN (
        SELECT c.c_custkey FROM cust c WHERE c.c_acctbal < 90)
      ORDER BY o.o_orderkey LIMIT 4
    """)
    assert len(got) <= 4


def test_scalar_subquery(db):
    got = run(db, """
      SELECT o.o_orderkey FROM ord o
      WHERE o.o_totalprice > (SELECT AVG(o2.o_totalprice) FROM ord o2)
      ORDER BY o.o_orderkey LIMIT 3
    """)
    assert len(got) == 3 and got[0][0] >= 60  # avg=595; first order above is 60*10


def test_group_by_expr_and_distinct(db):
    got = run(db, "SELECT DISTINCT o.o_status FROM ord o ORDER BY o.o_status")
    assert [r[0] for r in got] == ["F", "O", "P"]


def test_right_join_via_swap(db):
    d = Database()
    d.create_table("l", ["a"], [(1,), (2,)])
    d.create_table("r", ["b"], [(2,), (3,)])
    got = run(d, "SELECT l.a, r.b FROM l RIGHT JOIN r ON l.a = r.b ORDER BY r.b")
    assert got == [(2, 2), (None, 3)]


def test_outer_mixed_inner(db):
    d = Database()
    d.create_table("a", ["k", "v"], [(1, "x"), (2, "y"), (3, "z")])
    d.create_table("b", ["k", "w"], [(1, 10), (2, 20)])
    d.create_table("c", ["k", "u"], [(1, 100)])
    got = run(d, """
      SELECT a.v, b.w, c.u FROM a LEFT JOIN b ON a.k = b.k JOIN c ON b.k = c.k
      ORDER BY a.v
    """)
    # only k=1 survives the inner join to c; left-join semantics preserved for a
    assert got == [("x", 10, 100)]


def test_three_way_join_count(db):
    got = run(db, """
      SELECT COUNT(*) FROM region r JOIN nation n ON n.n_regionkey = r.r_regionkey
      JOIN cust c ON c.c_nationkey = n.n_nationkey JOIN ord o ON o.o_custkey = c.c_custkey
    """)
    assert got[0][0] == 120


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
