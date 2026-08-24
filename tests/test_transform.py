import pytest
from qopt.sql.parser import parse
from qopt.exec.engine import Database, execute
from qopt.opt.logical import Builder, lower_naive
from qopt.opt.transform import decorrelate, pushdown


@pytest.fixture(scope="module")
def db():
    rnd = __import__("random").Random(3)
    d = Database()
    d.create_table("region", ["r_regionkey", "r_name"],
                   [(i % 5, f"R{i%5}") for i in range(20)])
    d.create_table("nation", ["n_nationkey", "n_regionkey", "n_name"],
                   [(i, i % 5, f"N{i}") for i in range(25)])
    d.create_table("cust", ["c_custkey", "c_nationkey", "c_acctbal"],
                   [(i, i % 25, round(rnd.uniform(-500, 5000), 2)) for i in range(300)])
    d.create_table("ord", ["o_orderkey", "o_custkey", "o_totalprice", "o_status",
                           "o_orderdate"],
                   [(i, i % 300, round(rnd.uniform(10, 50000), 2),
                     ["P", "O", "F"][i % 3], 900000 + (i % 2000)) for i in range(1200)])
    return d


def _results(db, sql):
    stmt = parse(sql)
    root = Builder(db).build(stmt)
    op = lower_naive(db, root)
    rows, _ = execute(None, op)
    return sorted(tuple(r) for r in rows)


def _optimized_results(db, sql):
    from qopt.opt.planner import optimize
    bundle = optimize(db, sql)
    rows, _ = execute(None, bundle.op)
    return sorted(tuple(r) for r in rows)


CASES = [
    # inner joins + filters
    """SELECT n.n_name, c.c_custkey FROM nation n JOIN cust c
       ON c.c_nationkey = n.n_nationkey WHERE c.c_acctbal > 4000""",
    # three-way join with selective filter
    """SELECT r.r_name, o.o_orderkey FROM region r JOIN nation n
       ON n.n_regionkey = r.r_regionkey JOIN cust c ON c.c_nationkey = n.n_nationkey
       JOIN ord o ON o.o_custkey = c.c_custkey WHERE r.r_name = 'R2'
       AND o.o_totalprice > 49000""",
    # left join preserved rows
    """SELECT c.c_custkey, o.o_totalprice FROM cust c LEFT JOIN ord o
       ON o.o_custkey = c.c_custkey AND o.o_totalprice > 49500""",
    # left join + null-rejecting where (should filter everything unmatched)
    """SELECT c.c_custkey FROM cust c LEFT JOIN ord o ON o.o_custkey = c.c_custkey
       WHERE o.o_totalprice > 1000 AND c.c_acctbal > 0""",
    # uncorrelated EXISTS
    """SELECT c.c_custkey FROM cust c WHERE EXISTS (
         SELECT 1 FROM ord o WHERE o.o_custkey = c.c_custkey)""",
    # correlated NOT EXISTS
    """SELECT n.n_nationkey FROM nation n WHERE NOT EXISTS (
         SELECT 1 FROM ord o JOIN cust c2 ON c2.c_custkey = o.o_custkey
         WHERE c2.c_nationkey = n.n_nationkey)""",
    # correlated IN
    """SELECT n.n_name FROM nation n WHERE n.n_nationkey IN (
         SELECT c2.c_nationkey FROM cust c2 WHERE c2.c_acctbal < -450)
       ORDER BY n.n_name""",
    # NOT IN value list incl NULL semantics
    """SELECT n.n_nationkey FROM nation n WHERE n.n_nationkey NOT IN (1, 2)""",
    # aggregation + having + order
    """SELECT n.n_name, COUNT(*) AS cnt, AVG(o.o_totalprice) AS avgp
       FROM nation n JOIN cust c ON c.c_nationkey = n.n_nationkey
       JOIN ord o ON o.o_custkey = c.c_custkey
       GROUP BY n.n_name HAVING COUNT(*) > 40 ORDER BY cnt DESC, n.n_name LIMIT 8""",
    # scalar subquery comparison
    """SELECT o.o_orderkey FROM ord o WHERE o.o_totalprice >
       (SELECT AVG(o2.o_totalprice) FROM ord o2) AND o.o_status = 'F'""",
    # mixed outer + inner
    """SELECT r.r_name, n.n_name, c.c_custkey FROM region r
       LEFT JOIN nation n ON n.n_regionkey = r.r_regionkey AND n.n_name > 'N20'
       JOIN cust c ON c.c_nationkey = n.n_nationkey WHERE r.r_name != 'R0'""",
]


@pytest.mark.parametrize("idx", range(len(CASES)))
def test_optimized_equals_naive(db, idx):
    sql = CASES[idx]
    naive = _results(db, sql)
    opt = _optimized_results(db, sql)
    assert naive == opt, f"case {idx} mismatch: {len(naive)} vs {len(opt)}"


def test_decorrelation_produces_semijoin(db):
    from qopt.opt.logical import LJoin, LExists
    stmt = parse("""SELECT c.c_custkey FROM cust c WHERE EXISTS (
                      SELECT 1 FROM ord o WHERE o.o_custkey = c.c_custkey
                      AND o.o_totalprice > 40000)""")
    root = Builder(db).build(stmt)
    dec = pushdown(decorrelate(root))

    def find(n):
        for x in n.walk():
            yield x
    kinds = [type(x).__name__ for x in dec.walk()]
    assert "LJoin" in kinds and "LExists" not in kinds
    semi = [x for x in dec.walk() if isinstance(x, LJoin) and x.kind == "SEMI"]
    assert len(semi) == 1


def test_pushdown_reaches_leaf(db):
    stmt = parse("""SELECT c.c_custkey FROM cust c JOIN ord o
                    ON o.o_custkey = c.c_custkey WHERE c.c_acctbal > 4900""")
    root = Builder(db).build(stmt)
    pushed = pushdown(root)

    def leaf_filters(n):
        out = []
        for x in n.walk():
            if type(x).__name__ == "LFilter":
                aliases = {a for a, _ in x.children[0].schema}
                if len(aliases) == 1:
                    out.append(next(iter(aliases)))
        return out
    assert "c" in leaf_filters(pushed)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
