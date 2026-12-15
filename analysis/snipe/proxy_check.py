"""Stage 1 (DEV): how well does Binance, de-biased by recent strikes, track Kalshi's
settlement average -- against how close to the strike contested markets actually are?"""
import json

import numpy as np

from . import sim

DB = "/Users/jackleh/BTC-Edge/data/btc_edge.db"
BIN = "/Users/jackleh/BTC-Edge/data/binance_1s"
DEV = (1778285700, 1783944000)


def main():
    spot = sim.Spot.load(BIN, "2026-05-08", "2026-07-14")
    con, ms, strikes = sim.load_markets(DB, *DEV)
    out = {}
    for k in (1, 2, 4, 8):
        err, move, right, miss_close = [], [], [], []
        for _, c, s, r in ms:
            if c not in strikes or not spot.covered(c - 60, c): continue
            b = sim.trailing_basis(spot, strikes, c - 900, k)
            if b is None: continue
            est = spot.total(c - 60, c) / 60 * (1 + b / 1e4)
            true = strikes[c]
            err.append((est / true - 1) * 1e4); move.append((true / s - 1) * 1e4)
            right.append((est >= s) == (r == "yes"))
        e, mv, ok = map(np.array, (err, move, right))
        out[k] = dict(n=len(e), err_sd_bps=float(e.std()), err_mad_sd_bps=float(1.4826 * np.median(abs(e - np.median(e)))),
                      err_p95_bps=float(np.quantile(abs(e), .95)), calls_outcome=float(ok.mean()),
                      calls_outcome_when_move_lt_5bps=float(ok[abs(mv) < 5].mean()))
        print(k, {a: round(v, 4) for a, v in out[k].items()})
    # distance from strike (settlement) of markets the crowd still had at 5-95c
    for T in (60, 30, 10):
        d = []
        for t, c, s, r in ms:
            if c not in strikes: continue
            row = con.execute("select yes_price from trade_prints where ticker=? and ts<? and ts>=? order by ts desc limit 1",
                              (t, c - T, c - T - 10)).fetchone()
            if row and 5 < row[0] < 95: d.append(abs(strikes[c] / s - 1) * 1e4)
        q = np.quantile(d, [.25, .5, .75])
        out[f"contested_T{T}"] = dict(n=len(d), p25=float(q[0]), p50=float(q[1]), p75=float(q[2]))
        print(f"T-{T}s contested markets: n={len(d)} |final distance| bps p25 {q[0]:.2f} p50 {q[1]:.2f} p75 {q[2]:.2f}")
    json.dump(out, open("analysis/snipe/proxy_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
