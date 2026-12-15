"""Post-stop diagnostics on DEV. Exploratory: explains the FAIL, cannot reverse it."""
import json

import numpy as np

from . import dev, sim


def last_px(pr, side, t, age=5):
    s = np.flatnonzero((pr["side"] == side) & (pr["ts"] < t) & (pr["ts"] >= t - age))
    return pr["yes_c"][s[-1]] if len(s) else np.nan


def mid(pr, t):
    return (last_px(pr, "yes", t) + last_px(pr, "no", t)) / 200     # yes-takers pay ask, no-takers hit bid


def ols(y, X, g):
    """OLS with market-clustered standard errors."""
    X = np.column_stack([np.ones(len(y)), X]); XtX = np.linalg.inv(X.T @ X); b = XtX @ X.T @ y
    e = (y - X @ b)[:, None] * X; _, inv = np.unique(g, return_inverse=True)
    S = np.zeros((inv.max() + 1, X.shape[1])); np.add.at(S, inv, e)
    return b, np.sqrt(np.diag(XtX @ (S.T @ S) @ XtX))


def main():
    out = {}; rows = dev.load(4); dev.crossfit(rows)
    kw = dict(latency=2, theta=8, tau_lo=30, tau_hi=90)
    print("positive control: same simulator, model given prices from N seconds in the FUTURE")
    P = [r["p"].copy() for r in rows]
    for n in (0, 3, 5, 10, 20, 30):
        for r, p in zip(rows, P): r["p"] = p[np.minimum(np.arange(len(p)) + n, len(p) - 1)]
        out[f"foresight{n}"] = dev.score(rows, **kw); print(f"  +{n:>2}s", dev.fmt(out[f"foresight{n}"]))
    for r, p in zip(rows, P): r["p"] = p

    print("\ndoes the model add to the market price?  outcome - mid  ~  (model - mid)")
    for tau in (75, 60, 45, 30, 15):
        i = int(np.flatnonzero(sim.TAUS == tau)[0]); d = []
        for j, r in enumerate(rows):
            m = mid(r["prints"], r["close"] - tau)
            if not np.isnan(m): d.append((r["won"] - m, r["p"][i] - m, j))
        y, x, g = map(np.array, zip(*d)); b, se = ols(y, x[:, None], g)
        out[f"addinfo_T{tau}"] = [float(b[1]), float(se[1]), len(y)]
        print(f"  T-{tau}s weight on model {b[1]:+.3f} +/- {1.96 * se[1]:.3f}  (1 = model right, 0 = market right) n={len(y)}")

    print("\nlead-lag: Kalshi mid change per 1.00 of model-probability change over the last 3s")
    for a, b_ in ((0, 1), (1, 2), (2, 5), (5, 10)):
        d = []
        for j, r in enumerate(rows):
            for tau in range(85, 24, -5):
                i = int(np.flatnonzero(sim.TAUS == tau)[0]); t = r["close"] - tau
                m0, m1 = mid(r["prints"], t + a), mid(r["prints"], t + b_)
                if not (np.isnan(m0) or np.isnan(m1)): d.append((m1 - m0, r["p"][i] - r["p"][i - 3], j))
        y, x, g = map(np.array, zip(*d)); b, se = ols(y, x[:, None], g)
        out[f"leadlag_{a}-{b_}s"] = [float(b[1]), float(se[1]), len(y)]
        print(f"  t+{a}..t+{b_}s: {b[1]:+.3f} +/- {1.96 * se[1]:.3f} n={len(y)}")
    sp = [last_px(r["prints"], "yes", r["close"] - 60) - last_px(r["prints"], "no", r["close"] - 60) for r in rows]
    print("\nmedian effective spread at T-60s (cents):", np.nanmedian(sp), " mean:", round(float(np.nanmean(sp)), 2))
    json.dump(out, open("analysis/snipe/diagnose_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
