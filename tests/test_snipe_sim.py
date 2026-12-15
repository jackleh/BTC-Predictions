import numpy as np
import pytest

from analysis.snipe import sim
from btc_edge.fees import taker_fee_cents

C = 100_000


def spot(vals=None, n=2000):
    v = np.full(n, 50_000.0) if vals is None else vals
    return sim.Spot(C - n + 100, v)


def prints(rows):
    a = list(zip(*rows))
    return dict(ts=np.array(a[0], float), yes_c=np.array(a[1], float),
                qty=np.array(a[2], float), side=np.array(a[3]))


def run(p_yes, rows, won=True, **kw):
    k = dict(latency=2, theta=4, tau_lo=5, tau_hi=90); k.update(kw)
    return sim.simulate(C, np.full(len(sim.TAUS), p_yes), won, prints(rows), **k)


def test_fair_value_never_sees_the_current_or_future_second():
    rng = np.random.default_rng(0)
    v = 50_000 + np.cumsum(rng.normal(size=2000))
    z0, *_ = sim.fair(spot(v), C, 50_000, 0, 1)
    for tau in (90, 60, 30, 5):
        w = v.copy(); w[(C - tau) - (C - 1900):] += 500      # shock from second t on
        z1, *_ = sim.fair(spot(w), C, 50_000, 0, 1)
        i = int(np.flatnonzero(sim.TAUS == tau)[0])
        assert np.allclose(z0[:i + 1], z1[:i + 1])
        if tau > 5: assert not np.allclose(z0[i + 1], z1[i + 1])


def test_locked_seconds_are_averaged_in():
    v = np.full(2000, 50_000.0); v[1900 - 60:1900 - 30] = 50_100     # first half of window high
    _, m, _ = sim.fair(spot(v), C, 50_000, 0, 1)
    i = int(np.flatnonzero(sim.TAUS == 29)[0])    # last visible second is back at 50_000
    assert m[i] == pytest.approx(10.0, abs=1e-6)                      # 50_050 = +10bps


def test_no_fill_before_latency_elapses():
    rows = [(C - 51, 60, 100, "yes"), (C - 49, 60, 100, "yes")]
    assert run(0.9, rows, latency=5) is None
    f = run(0.9, rows + [(C - 44.5, 61, 100, "yes")], latency=5)
    assert f["price"] == 61 and f["tau"] >= 49


def test_no_side_pays_complement_and_needs_no_takers():
    rows = [(C - 51, 70, 100, "no"), (C - 47.5, 70, 100, "no")]
    f = run(0.1, rows, won=False)
    assert f["side"] == "no" and f["price"] == 30 and f["won"]
    assert f["pnl_cents"] == 10 * 70 - taker_fee_cents(10, 30)
    assert run(0.1, [(a, b, c, "yes") for a, b, c, _ in rows], won=False) is None


def test_limit_price_and_participation_cap():
    seen = (C - 51, 60, 100, "yes")
    assert run(0.7, [seen, (C - 48, 80, 100, "yes")]) is None         # ran away past limit
    assert run(0.9, [seen, (C - 48, 60, 8, "yes")])["qty"] == 2       # 25% of 8
    assert run(0.62, [seen, (C - 48, 60, 100, "yes")]) is None        # edge < theta + fee


def test_loss_is_charged():
    rows = [(C - 51, 60, 100, "yes"), (C - 48, 60, 100, "yes")]
    assert run(0.9, rows, won=False)["pnl_cents"] == -600 - taker_fee_cents(10, 60)


def test_slope_recovery():
    rng = np.random.default_rng(1)
    z = rng.normal(size=20_000) * 2
    y = (rng.random(20_000) < 1 / (1 + np.exp(-1.2 * z))).astype(float)
    a = sim.fit_slopes(np.repeat(z[:, None], len(sim.TAUS), 1), y)
    assert np.allclose(a, 1.2, atol=0.06)
