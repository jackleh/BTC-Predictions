"""Adverse-selection diagnostic for maker fills.

Question (2026-07-27): the kF maker book loses ~4.6c/trade while its average
fill is ~4.5c worse than mid -- is fill toxicity predictable from book state
just before the fill? For every settled kF maker fill, measure three signals
in the ~60s BEFORE the fill (all signed so positive = toward our side = good
for us) and one confirmation signal after:

  imb        bid-qty imbalance from the nearest quote at/before the fill
  pre_drift  mid change (prob units) over the ~60s before the fill
  mom_bps    coinbase 1-minute spot return at the fill, in bps
  post_drift mid change ~60s after the fill (adverse-selection confirmation;
             not tradeable, diagnostic only)

Compares winners vs losers with bootstrap CIs, then sweeps simple
"pull the quote when signed signal < threshold" counterfactuals.
All in-sample and post-hoc -- output is a hypothesis, not a deploy decision.

Usage: .venv/bin/python -m analysis.fills.diagnose
"""
import datetime as dt
import json
import os

import numpy as np

from analysis.regime.extract import connect_ro
from analysis.regime.stats import mean_ci

DB = "data/btc_edge.db"
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")


def signed(value: float, side: str) -> float:
    """Flip a toward-YES value so positive always means toward OUR side."""
    return value if side == "yes" else -value


def mid_prob(q) -> float | None:
    bid, ask = q["yes_bid"], q["yes_ask"]
    if bid is None or ask is None or not (0 < ask < 100) or bid <= 0:
        return None
    return (bid + ask) / 200


def imbalance(q) -> float | None:
    yq, nq = q["yes_bid_qty"], q["no_bid_qty"]
    if yq is None or nq is None or yq + nq <= 0:
        return None
    return (yq - nq) / (yq + nq)


def pull_rule(fills: list[dict], key: str, threshold: float) -> dict:
    """Counterfactual: skip every fill whose signed signal < threshold."""
    avoided = [f for f in fills if f[key] is not None and f[key] < threshold]
    kept = [f for f in fills if f[key] is None or f[key] >= threshold]
    return {"threshold": threshold, "avoided_n": len(avoided),
            "avoided_pnl_cents": sum(f["pnl_cents"] for f in avoided),
            "kept_n": len(kept),
            "kept_pnl_cents": sum(f["pnl_cents"] for f in kept)}


def _quote_at(conn, ticker, lo, hi, anchor):
    return conn.execute(
        """SELECT * FROM quotes WHERE ticker=? AND ts BETWEEN ? AND ?
           ORDER BY ABS(ts-?) LIMIT 1""", (ticker, lo, hi, anchor)).fetchone()


def _spot_mom_bps(conn, ts) -> float | None:
    rows = conn.execute(
        """SELECT ts, close FROM candles WHERE source='coinbase'
           AND ts BETWEEN ? AND ? ORDER BY ts""", (ts - 180, ts)).fetchall()
    if len(rows) < 2:
        return None
    return (rows[-1]["close"] / rows[-2]["close"] - 1) * 1e4


def load_fills(conn, books_like="%-kF") -> list[dict]:
    fills = []
    rows = conn.execute(
        """SELECT t.model_id, t.ticker, t.side, t.ts, t.pnl_cents, t.price_cents
           FROM challenger_trades t
           JOIN challenger_predictions p
             ON p.id=t.prediction_id AND p.model_id=t.model_id
           WHERE t.status='settled' AND t.mode='paper' AND t.on_book=1
             AND t.model_id LIKE ? AND p.decided LIKE 'rest_%'
           ORDER BY t.ts""", (books_like,)).fetchall()
    for r in rows:
        f = {"model_id": r["model_id"], "ticker": r["ticker"], "side": r["side"],
             "ts": r["ts"], "pnl_cents": r["pnl_cents"],
             "imb": None, "pre_drift": None, "mom_bps": None, "post_drift": None}
        q_now = _quote_at(conn, r["ticker"], r["ts"] - 45, r["ts"], r["ts"])
        q_pre = _quote_at(conn, r["ticker"], r["ts"] - 120, r["ts"] - 45, r["ts"] - 60)
        q_post = _quote_at(conn, r["ticker"], r["ts"] + 30, r["ts"] + 120, r["ts"] + 60)
        if q_now is not None:
            iv = imbalance(q_now)
            if iv is not None:
                f["imb"] = signed(iv, r["side"])
            m_now = mid_prob(q_now)
            if m_now is not None and q_pre is not None:
                m_pre = mid_prob(q_pre)
                if m_pre is not None:
                    f["pre_drift"] = signed(m_now - m_pre, r["side"])
            if m_now is not None and q_post is not None:
                m_post = mid_prob(q_post)
                if m_post is not None:
                    f["post_drift"] = signed(m_post - m_now, r["side"])
        mom = _spot_mom_bps(conn, r["ts"])
        if mom is not None:
            f["mom_bps"] = signed(mom, r["side"])
        fills.append(f)
    return fills


def _diff_ci(a, b, n_boot=10000, seed=42) -> dict:
    """Bootstrap CI on mean(a) - mean(b), independent resamples."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) == 0 or len(b) == 0:
        return {"diff": None, "lo": None, "hi": None}
    rng = np.random.default_rng(seed)
    da = a[rng.integers(0, len(a), size=(n_boot, len(a)))].mean(axis=1)
    db = b[rng.integers(0, len(b), size=(n_boot, len(b)))].mean(axis=1)
    d = da - db
    return {"diff": float(a.mean() - b.mean()),
            "lo": float(np.quantile(d, 0.025)),
            "hi": float(np.quantile(d, 0.975))}


SIGNALS = ["imb", "pre_drift", "mom_bps", "post_drift"]


def analyze(fills: list[dict]) -> dict:
    wins = [f for f in fills if f["pnl_cents"] > 0]
    losses = [f for f in fills if f["pnl_cents"] < 0]
    out = {"n_fills": len(fills), "n_wins": len(wins), "n_losses": len(losses),
           "signals": {}, "pull_rules": {}}
    for s in SIGNALS:
        w = [f[s] for f in wins if f[s] is not None]
        l = [f[s] for f in losses if f[s] is not None]
        d = _diff_ci(w, l)
        out["signals"][s] = {
            "coverage": sum(1 for f in fills if f[s] is not None) / len(fills),
            "win_mean": mean_ci(w), "loss_mean": mean_ci(l),
            "win_minus_loss": d,
            "separates": bool(d["lo"] is not None and (d["lo"] > 0 or d["hi"] < 0))}
    # counterfactual sweeps on the two pre-fill signals with best coverage
    for s, thresholds in (("imb", [-0.6, -0.4, -0.2, 0.0]),
                          ("pre_drift", [-0.04, -0.02, -0.01, 0.0]),
                          ("mom_bps", [-8.0, -4.0, -2.0, 0.0])):
        out["pull_rules"][s] = [pull_rule(fills, s, t) for t in thresholds]
    return out


def main():
    conn = connect_ro(DB)
    all_kf = load_fills(conn, "%-kF")
    best_book = load_fills(conn, "v2-mm5.0-kF")
    results = {"generated_note": "signals signed: positive = toward our side",
               "all_kF": analyze(all_kf), "v2-mm5.0-kF": analyze(best_book)}
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(os.path.join(OUT_DIR, "adverse_selection.json"), "w") as f:
        json.dump(results, f, indent=2)
    for name, r in (("all kF books (pooled, clustered!)", results["all_kF"]),
                    ("v2-mm5.0-kF only", results["v2-mm5.0-kF"])):
        print(f"\n=== {name}: {r['n_fills']} fills "
              f"({r['n_wins']} wins / {r['n_losses']} losses) ===")
        for s, v in r["signals"].items():
            w, l, d = v["win_mean"], v["loss_mean"], v["win_minus_loss"]
            if w["mean"] is None or l["mean"] is None:
                print(f"  {s:>10}: insufficient data")
                continue
            print(f"  {s:>10} cov={v['coverage']:.2f}  "
                  f"win={w['mean']:+.4f}  loss={l['mean']:+.4f}  "
                  f"diff={d['diff']:+.4f} [{d['lo']:+.4f},{d['hi']:+.4f}]"
                  f"{'  SEPARATES' if v['separates'] else ''}")
        for s, rules in r["pull_rules"].items():
            for pr in rules:
                if pr["avoided_n"] == 0:
                    continue
                avg_avoided = pr["avoided_pnl_cents"] / pr["avoided_n"]
                print(f"  pull if {s} < {pr['threshold']}: avoids "
                      f"{pr['avoided_n']} fills @ {avg_avoided:+.1f}c avg "
                      f"(total {pr['avoided_pnl_cents'] / 100:+.2f}), keeps "
                      f"{pr['kept_n']} @ {pr['kept_pnl_cents'] / 100:+.2f}")
    print(f"\nwrote {OUT_DIR}/adverse_selection.json")


if __name__ == "__main__":
    main()
