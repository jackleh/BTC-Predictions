"""Stage 2 (DEV): pre-registered grid at L=2s, then descriptive latency/size curves."""
import itertools
import json
import time

import numpy as np

from . import sim
from .proxy_check import BIN, DB, DEV

W = {1: 0.618, 4: 0.646}                 # proxy error SD, proxy_check.json
THETAS, WINDOWS = (2, 4, 6, 8), ((5, 30), (5, 60), (30, 90))


def load(k):
    spot = sim.Spot.load(BIN, "2026-05-08", "2026-07-14")
    con, ms, strikes = sim.load_markets(DB, *DEV)
    rows = []
    for t, c, s, r in ms:
        if not spot.covered(c - 400, c): continue
        b = sim.trailing_basis(spot, strikes, c - 900, k)
        if b is None: continue
        pr = con.execute("""SELECT ts, yes_price, count, taker_side FROM trade_prints WHERE ticker=? AND ts>=? AND ts<?
            AND yes_price BETWEEN 1 AND 99 AND count>0 AND taker_side IN ('yes','no') ORDER BY ts""", (t, c - 100, c)).fetchall()
        if not pr: continue
        a = list(zip(*pr)); yes = np.array(a[1], float); side = np.array(a[3])
        pen = np.where((yes < 10) | (yes > 90), 0.5, 0.0)      # whole-cent rounding, charged against us
        yes = yes + np.where(side == "yes", pen, -pen)
        rows.append(dict(ticker=t, close=c, won=r == "yes", z=sim.fair(spot, c, s, b, W[k])[0],
                         prints=dict(ts=np.array(a[0], float), yes_c=yes, qty=np.array(a[2], float), side=side)))
    return rows


def crossfit(rows):
    """Probabilities for each market from slopes fit on every OTHER week."""
    Z = np.stack([r["z"] for r in rows]); y = np.array([r["won"] for r in rows], float)
    wk = np.array([r["close"] // (7 * 86400) for r in rows])
    for w in np.unique(wk):
        a = sim.fit_slopes(Z[wk != w], y[wk != w])
        for i in np.flatnonzero(wk == w): rows[i]["p"] = sim.prob(rows[i]["z"], a)
    return sim.fit_slopes(Z, y)


def score(rows, **kw):
    f = [(r["close"] // 86400, x) for r in rows if (x := sim.simulate(r["close"], r["p"], r["won"], r["prints"], **kw))]
    if len(f) < 3: return dict(n=len(f))
    pnl = np.array([x["pnl_cents"] for _, x in f]); tot, lo, hi, t = sim.day_bootstrap(pnl, np.array([d for d, _ in f]))
    q = sum(x["qty"] for _, x in f)
    return dict(n=len(f), usd=tot / 100, lo=lo / 100, hi=hi / 100, t=t, win=float(np.mean([x["won"] for _, x in f])),
                avg_price=float(np.mean([x["price"] for _, x in f])), model_p=float(np.mean([x["p"] for _, x in f])),
                c_per_contract=float(pnl.sum() / q))


def fmt(d): return " ".join(f"{k}={v:.3g}" if isinstance(v, float) else f"{k}={v}" for k, v in d.items())


def main():
    out, best = {}, None
    for k in (1, 4):
        t0 = time.time(); rows = load(k); slopes = crossfit(rows)
        print(f"\nk={k}: {len(rows)} markets, slopes {np.round(slopes, 2)} ({time.time() - t0:.0f}s)")
        y = np.array([r["won"] for r in rows], float)
        for tau in (60, 30, 10):                         # model vs market on identical markets
            i = int(np.flatnonzero(sim.TAUS == tau)[0]); m, q, yy = [], [], []
            for r in rows:
                s = np.flatnonzero((r["prints"]["ts"] < r["close"] - tau) & (r["prints"]["ts"] >= r["close"] - tau - 5))
                if len(s): m.append(r["p"][i]); q.append(r["prints"]["yes_c"][s[-1]] / 100); yy.append(r["won"])
            m, q, yy = map(lambda v: np.array(v, float), (m, q, yy))
            out[f"k{k}_brier_T{tau}"] = [float(np.mean((m - yy) ** 2)), float(np.mean((q - yy) ** 2)), len(m)]
            print(f"  T-{tau}s Brier model {out[f'k{k}_brier_T{tau}'][0]:.4f} market {out[f'k{k}_brier_T{tau}'][1]:.4f} n={len(m)}")
        for th, (lo, hi) in itertools.product(THETAS, WINDOWS):
            r = score(rows, latency=2, theta=th, tau_lo=lo, tau_hi=hi)
            key = f"k{k}_th{th}_tau{lo}-{hi}"; out[key] = r; print(" ", key, fmt(r))
            if r.get("t", -9) > (best[1]["t"] if best else -9): best = (key, r, dict(k=k, theta=th, tau_lo=lo, tau_hi=hi, slopes=slopes.tolist()), rows)
    key, r, cfg, rows = best
    print("\nbest by t-stat:", key, fmt(r)); out["best"] = dict(key=key, cfg=cfg)
    kw = {a: cfg[a] for a in ("theta", "tau_lo", "tau_hi")}
    for L in (1, 2, 5, 10, 30):
        out[f"lat{L}"] = score(rows, latency=L, **kw); print(f"  latency {L:>2}s", fmt(out[f"lat{L}"]))
    for size in (1, 100):
        out[f"size{size}"] = score(rows, latency=2, size=size, **kw); print(f"  size {size}", fmt(out[f"size{size}"]))
    json.dump(out, open("analysis/snipe/dev_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
