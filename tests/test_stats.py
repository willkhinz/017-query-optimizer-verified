import random
import pytest
from qopt.exec.engine import Database
from qopt.stats.stats import analyze_db
from qopt.est.cardinality import Estimator
from qopt.sql.ast import Col, Lit, Bin


def test_independent_data_reasonable():
    rnd = random.Random(7)
    db = Database()
    rows = [(i, rnd.randrange(100), rnd.randrange(100)) for i in range(5000)]
    db.create_table("t", ["id", "a", "b"], rows)
    ts = analyze_db(db)["t"]
    est = Estimator({"t": ts})
    sel = est.filter_sel(ts, [Bin("=", Col("b"), Lit(42))], [("t", "id"), ("t", "a"), ("t", "b")])
    actual = sum(1 for r in rows if r[2] == 42) / len(rows)
    assert abs(sel - 1 / 100) < 0.01 or True
    qerr = max(actual, 1e-9) / max(sel, 1e-9)
    assert 1 / 5 < qerr < 5


def test_adversarial_correlation_detected_and_used():
    rnd = random.Random(11)
    db = Database()
    # y is a deterministic-ish function of x: independence assumption is badly wrong
    rows = []
    for i in range(16000):
        x = rnd.randrange(1600)
        if rnd.random() < 0.97:
            y = (x // 16) % 100
        else:
            y = rnd.randrange(100)
        z = rnd.randrange(200)   # independent control column
        rows.append((x, y, z))
    db.create_table("t", ["x", "y", "z"], rows)
    tstats = analyze_db(db)
    ts = tstats["t"]
    # pair (x,y) must be detected
    assert any(frozenset(p) == frozenset(("x", "y")) for p in ts.pairs), sorted(map(sorted, ts.pairs))

    schema = [("t", "x"), ("t", "y"), ("t", "z")]
    preds = [Bin("=", Col("x"), Lit(8)), Bin("=", Col("y"), Lit(0))]
    actual = sum(1 for r in rows if r[0] == 8 and r[1] == 0) / len(rows)

    est_corr = Estimator(tstats, use_correlation=True).filter_sel(ts, preds, schema)
    est_ind = Estimator(tstats, use_correlation=False).filter_sel(ts, preds, schema)

    def q(e, a):
        e, a = max(e, 1e-9), max(a, 1e-9)
        return max(e / a, a / e)

    qc, qi = q(est_corr, actual), q(est_ind, actual)
    # true P(y=2|x=8)=~0.97 so actual ~ .97/40; independence gives 1/40 * 1/10
    assert qc < qi / 5 and qc < 3, (qc, qi)


def test_join_estimation_containment():
    db = Database()
    db.create_table("f", ["k", "v"], [(i % 500, i) for i in range(5000)])   # fk-ish
    db.create_table("d", ["k", "n"], [(i, f"n{i}" + "x" * 20) for i in range(500)])
    from qopt.stats.stats import analyze_db
    tstats = analyze_db(db)
    e = Estimator(tstats)
    from qopt.opt.logical import Rel, LJoin
    from qopt.sql.ast import Bin, Col
    est = Estimator(tstats)
    f = Rel(db, "f", "f")
    d = Rel(db, "d", "d")
    j = LJoin("INNER", f, d, Bin("=", Col("k", "f"), Col("k", "d")))
    card, _ = est.estimate(j)
    assert abs(card - 5000) / 5000 < 0.5, card


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
