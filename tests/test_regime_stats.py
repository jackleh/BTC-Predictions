import numpy as np

from analysis.regime import stats


def test_paired_edge_constant_diff_collapses():
    sq_mkt = [0.30] * 50
    sq_mod = [0.20] * 50
    r = stats.paired_edge_ci(sq_mkt, sq_mod)
    assert r["n"] == 50
    assert abs(r["edge"] - 0.10) < 1e-12
    assert abs(r["lo"] - 0.10) < 1e-12 and abs(r["hi"] - 0.10) < 1e-12


def test_paired_edge_ci_shape():
    # A 95% CI may legitimately miss the true population mean for a given
    # draw, so assert only what must ALWAYS hold: the CI covers the sample's
    # own mean, and its half-width matches the analytic SE (1.96*sd/sqrt(n))
    # to within bootstrap noise.
    rng = np.random.default_rng(7)
    diffs = rng.normal(0.02, 0.05, size=500)
    sq_mod = rng.uniform(0.1, 0.3, size=500)
    sq_mkt = sq_mod + diffs
    r = stats.paired_edge_ci(list(sq_mkt), list(sq_mod))
    assert r["lo"] < r["edge"] < r["hi"]
    analytic_half = 1.96 * diffs.std(ddof=1) / np.sqrt(500)
    boot_half = (r["hi"] - r["lo"]) / 2
    assert 0.8 * analytic_half < boot_half < 1.2 * analytic_half


def test_deterministic_given_seed():
    rng = np.random.default_rng(1)
    a = list(rng.uniform(0, 1, 100))
    b = list(rng.uniform(0, 1, 100))
    assert stats.paired_edge_ci(a, b) == stats.paired_edge_ci(a, b)


def test_mean_ci_basic():
    r = stats.mean_ci([-10.0, 10.0, -10.0, 10.0, 0.0])
    assert r["n"] == 5
    assert abs(r["mean"]) < 1e-12
    assert r["lo"] < 0 < r["hi"]


def test_empty_inputs():
    assert stats.paired_edge_ci([], [])["n"] == 0
    assert stats.mean_ci([])["n"] == 0
