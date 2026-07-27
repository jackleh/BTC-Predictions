"""Bootstrap CIs for the regime study. Percentile method, fixed seed --
these numbers go in a findings doc, so runs must be reproducible."""
import numpy as np


def paired_edge_ci(sq_market, sq_model, n_boot=10000, seed=42) -> dict:
    """Edge = mean(sq_market - sq_model); positive = model beats market.
    Paired bootstrap over per-market differences."""
    d = np.asarray(sq_market, float) - np.asarray(sq_model, float)
    n = len(d)
    if n == 0:
        return {"n": 0, "edge": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = d[idx].mean(axis=1)
    return {"n": n, "edge": float(d.mean()),
            "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975))}


def mean_ci(values, n_boot=10000, seed=42) -> dict:
    v = np.asarray(values, float)
    n = len(v)
    if n == 0:
        return {"n": 0, "mean": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = v[idx].mean(axis=1)
    return {"n": n, "mean": float(v.mean()),
            "lo": float(np.quantile(means, 0.025)),
            "hi": float(np.quantile(means, 0.975))}
