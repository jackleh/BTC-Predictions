"""Slice the calibration and economics populations by every pre-registered
regime bucket; emit results/slices.json + slices.md.

Usage: .venv/bin/python -m analysis.regime.run_slices [as_of_ts]
Default as_of_ts = 1785189134 (the 2026-07-27 Track B epoch move).
"""
import json
import os
import sys

from . import extract, slices, stats

MODEL = "v202607142217"
DB = "data/btc_edge.db"
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")


def _nearest_spread(conn, ticker, ts):
    q = conn.execute(
        """SELECT yes_bid, yes_ask FROM quotes WHERE ticker=?
           AND ts BETWEEN ? AND ? ORDER BY ABS(ts-?) LIMIT 1""",
        (ticker, ts - 90, ts + 90, ts)).fetchone()
    if q is None or q["yes_ask"] is None or q["yes_bid"] is None:
        return None
    return q["yes_ask"] - q["yes_bid"]


def bucket_of(row, slice_name, edges):
    if slice_name == "session":
        return slices.session_of(slices.utc_hour(row["mark_ts"]))
    if slice_name == "dow":
        return str(int(row["dow"]))
    if slice_name == "mid_band":
        return slices.mid_band(row["market_mid"])
    if slice_name == "spread":
        return slices.spread_band(row["spread_cents"])
    value = {"vol_15m": row["vol_15m"], "vol_ratio": row["vol_ratio"],
             "abs_delta_bps": abs(row["delta_bps"]),
             "typical_move": row["typical_move_bps"]}[slice_name]
    return slices.quintile_bucket(value, edges[slice_name])


SLICE_NAMES = ["session", "dow", "vol_15m", "vol_ratio", "abs_delta_bps",
               "mid_band", "typical_move", "spread"]
QUINTILE_SLICES = ["vol_15m", "vol_ratio", "abs_delta_bps", "typical_move"]


def main(as_of_ts=1785189134):
    conn = extract.connect_ro(DB)
    cal = extract.load_calibration(conn, MODEL, as_of_ts)
    for r in cal:
        r["spread_cents"] = _nearest_spread(conn, r["ticker"], r["mark_ts"])
    edges = {s: slices.quintile_edges(
        [abs(r["delta_bps"]) if s == "abs_delta_bps"
         else (r["typical_move_bps"] if s == "typical_move" else r[s])
         for r in cal]) for s in QUINTILE_SLICES}

    calibration = {}
    for s in SLICE_NAMES:
        groups = {}
        for r in cal:
            groups.setdefault(bucket_of(r, s, edges), []).append(r)
        rows = []
        for bucket in sorted(groups):
            g = groups[bucket]
            if bucket == "unknown":
                rows.append({"bucket": bucket, "n": len(g)})
                continue
            ci = stats.paired_edge_ci([x["sq_market"] for x in g],
                                      [x["sq_model"] for x in g])
            rows.append({"bucket": bucket, "n": ci["n"],
                         "brier_model": sum(x["sq_model"] for x in g) / len(g),
                         "brier_market": sum(x["sq_market"] for x in g) / len(g),
                         "edge": ci["edge"], "lo": ci["lo"], "hi": ci["hi"],
                         "excludes_zero": bool(ci["lo"] > 0 or ci["hi"] < 0)})
        calibration[s] = rows

    # economics: kF challenger maker trades only (flat sizing == deployed
    # config; taker is un-deployable and excluded from this population)
    trades = [t for t in extract.load_trades(conn, as_of_ts)
              if t["book"].endswith("-kF") and t["path"] == "maker"]
    cal_by_ticker = {r["ticker"]: r for r in cal}
    economics = {}
    for s in SLICE_NAMES:
        groups = {}
        for t in trades:
            r = cal_by_ticker.get(t["ticker"])
            if r is None:
                continue  # trade on a market outside the calibration window
            groups.setdefault(bucket_of(r, s, edges), []).append(t)
        rows = []
        for bucket in sorted(groups):
            g = groups[bucket]
            if bucket == "unknown":
                rows.append({"bucket": bucket, "n": len(g)})
                continue
            ci = stats.mean_ci([t["pnl_cents"] for t in g])
            rows.append({"bucket": bucket, "n": ci["n"],
                         "pnl_mean_cents": ci["mean"], "lo": ci["lo"],
                         "hi": ci["hi"],
                         "excludes_zero": bool(ci["lo"] > 0 or ci["hi"] < 0)})
        economics[s] = rows

    os.makedirs(OUT_DIR, exist_ok=True)
    out = {"as_of_ts": as_of_ts, "model_version": MODEL,
           "quintile_edges": edges, "calibration": calibration,
           "economics_kF_maker": economics}
    with open(os.path.join(OUT_DIR, "slices.json"), "w") as f:
        json.dump(out, f, indent=2)
    _write_md(out)
    print(f"wrote {OUT_DIR}/slices.json and slices.md "
          f"({len(cal)} markets, {len(trades)} kF maker trades)")


def _write_md(out):
    lines = [f"# Regime slices (as_of_ts={out['as_of_ts']}, "
             f"model={out['model_version']})", ""]
    for section in ("calibration", "economics_kF_maker"):
        lines += [f"## {section}", ""]
        for s, rows in out[section].items():
            lines += [f"### {s}", "",
                      "| bucket | n | " +
                      ("brier_m | brier_k | edge | 95% CI | sig |"
                       if section == "calibration"
                       else "pnl/trade (c) | 95% CI | sig |")]
            lines.append("|---|---|---|---|---|---|" if section == "calibration"
                         else "|---|---|---|---|---|")
            for r in rows:
                if "edge" in r:
                    lines.append(
                        f"| {r['bucket']} | {r['n']} | {r['brier_model']:.4f} "
                        f"| {r['brier_market']:.4f} | {r['edge']:+.4f} "
                        f"| [{r['lo']:+.4f}, {r['hi']:+.4f}] "
                        f"| {'YES' if r['excludes_zero'] else ''} |")
                elif "pnl_mean_cents" in r:
                    lines.append(
                        f"| {r['bucket']} | {r['n']} | {r['pnl_mean_cents']:+.2f} "
                        f"| [{r['lo']:+.2f}, {r['hi']:+.2f}] "
                        f"| {'YES' if r['excludes_zero'] else ''} |")
                else:
                    lines.append(f"| {r['bucket']} | {r['n']} | — | — | |")
            lines.append("")
    with open(os.path.join(OUT_DIR, "slices.md"), "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1785189134)
