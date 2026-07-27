"""Weekly-window replay of the deployed incumbent over the full print span:
the temporal regime curve. Answers 'does the edge come and go by window,
and does window realized vol explain it?'

NOTE: cfg is read from config.toml, which now has kelly_sizing=false --
window P&L is flat-sized, matching the deployed config going forward (NOT
comparable to pre-2026-07-27 kelly-era replay numbers).

Usage: .venv/bin/python -m analysis.regime.run_windows [as_of_ts]
"""
import datetime as dt
import json
import os
import sys

import numpy as np

from btc_edge import model as model_mod, movestats, replay_v2
from btc_edge.config import load_config

from .extract import connect_ro

OUT_DIR = os.path.join(os.path.dirname(__file__), "results")
WEEK = 7 * 86400


def realized_vol_bps(conn, start, end, source="binance") -> float | None:
    closes = [r[0] for r in conn.execute(
        "SELECT close FROM candles WHERE source=? AND ts>=? AND ts<? ORDER BY ts",
        (source, start, end))]
    if len(closes) < 100:
        return None
    lr = np.diff(np.log(np.asarray(closes, float)))
    return float(np.std(lr) * 1e4)  # per-minute log-return std, in bps


def main(as_of_ts):
    cfg = load_config("config.toml")
    conn = connect_ro(cfg.db_path)
    m = model_mod.load(cfg.models_v2_dir)
    stats = movestats.load_stats("models/move_stats.json")
    boundary = m.train_end_ts + cfg.horizon_minutes * 60
    windows = []
    start = boundary
    while start < as_of_ts:
        end = min(start + WEEK, as_of_ts)
        r = replay_v2.run_maker_replay(conn, m, stats, cfg, fill_mode="prints",
                                       min_close_ts=start, max_close_ts=end)
        windows.append({
            "start": start, "end": end,
            "start_date": dt.datetime.fromtimestamp(start, dt.UTC).strftime("%m-%d"),
            "n_traded": r.n_traded, "pnl_cents": r.pnl_cents,
            "brier_traded_model": r.brier_traded_model,
            "brier_traded_price": r.brier_traded_price,
            "realized_vol_bps": realized_vol_bps(conn, start, end)})
        print(f"window {windows[-1]['start_date']}: n={r.n_traded} "
              f"pnl={r.pnl_cents / 100:+.2f} "
              f"bm={r.brier_traded_model} bp={r.brier_traded_price}")
        start = end
    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"as_of_ts": as_of_ts, "model_train_end_ts": m.train_end_ts,
           "kelly_sizing": cfg.kelly_sizing, "windows": windows}
    with open(os.path.join(OUT_DIR, "windows.json"), "w") as f:
        json.dump(out, f, indent=2)
    lines = ["# Weekly replay windows", "",
             "| window | n_traded | P&L | brier_model | brier_price | vol (bps/min) |",
             "|---|---|---|---|---|---|"]
    for w in windows:
        bm = f"{w['brier_traded_model']:.4f}" if w["brier_traded_model"] else "—"
        bp = f"{w['brier_traded_price']:.4f}" if w["brier_traded_price"] else "—"
        rv = f"{w['realized_vol_bps']:.1f}" if w["realized_vol_bps"] else "—"
        lines.append(f"| {w['start_date']} | {w['n_traded']} "
                     f"| {w['pnl_cents'] / 100:+.2f} | {bm} | {bp} | {rv} |")
    with open(os.path.join(OUT_DIR, "windows.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {OUT_DIR}/windows.json and windows.md ({len(windows)} windows)")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1785189134)
