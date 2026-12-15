"""Post-epoch check (2026-12-01) on the two open items FINDINGS.md left for
when enough fresh data existed:

1. Overall calibration deficit (-0.0027 [-0.0058,+0.0004], n=1,040, not
   significant) was said to need ~4x the data (~4,400 markets) to resolve.
   There's now ~4.5 months of post-epoch data -- recompute it, unchanged
   methodology, no new slices.
2. The one pre-registered (not post-hoc) hypothesis left open: excluding
   kF-maker trades whose |delta_bps| falls in the FROZEN q1 or q4 ranges
   (quintile_edges in results/slices.json, frozen 2026-07-27 -- not refit
   here, that would reintroduce lookahead) was projected to add +$95.70 on
   the original 2,000-trade sample. Test it on trades the original analysis
   never saw (ts >= epoch).

Deliberately does NOT re-run the full slice battery -- re-slicing on fresh
data without a new pre-registration is the fishing expedition this house
style explicitly avoids (see FINDINGS.md: "frozen by the plan -- do not add
slices after looking at results").

Usage: .venv/bin/python -m analysis.regime.post_epoch_check
"""
import json
import os

from . import extract, slices, stats

MODEL = "v202607142217"
DB = "data/btc_edge.db"
EPOCH_TS = 1785189134
FROZEN = json.load(open(os.path.join(
    os.path.dirname(__file__), "results", "slices.json")))
ABS_DELTA_EDGES = FROZEN["quintile_edges"]["abs_delta_bps"]
NOW_TS = 2000000000  # far future; load_* filter on "< as_of_ts" so this just means "all"


def main():
    conn = extract.connect_ro(DB)

    # --- 1. overall calibration edge, post-epoch only ---
    cal_all = extract.load_calibration(conn, MODEL, NOW_TS)
    cal_post = [r for r in cal_all if r["mark_ts"] >= EPOCH_TS]
    ci = stats.paired_edge_ci([r["sq_market"] for r in cal_post],
                              [r["sq_model"] for r in cal_post])
    print(f"=== overall calibration, post-epoch ({MODEL}) ===")
    print(f"n={ci['n']}  edge(market-model)={ci['edge']:+.4f} "
          f"[{ci['lo']:+.4f}, {ci['hi']:+.4f}]  "
          f"{'SIGNIFICANT' if (ci['lo']>0 or ci['hi']<0) else 'not significant'}")
    print(f"(July baseline for comparison: n=1040  edge=-0.0027 [-0.0058,+0.0004])")

    # --- 2. pre-registered avoid-hypothesis: exclude abs_delta_bps q1 U q4 ---
    cal_by_ticker = {r["ticker"]: r for r in cal_post}
    trades_all = extract.load_trades(conn, NOW_TS)
    trades = [t for t in trades_all
              if t["ts"] >= EPOCH_TS and t["book"].endswith("-kF")
              and t["path"] == "maker"]

    def bucket(t):
        r = cal_by_ticker.get(t["ticker"])
        if r is None or r.get("delta_bps") is None:
            return None
        return slices.quintile_bucket(abs(r["delta_bps"]), ABS_DELTA_EDGES)

    labeled = [(t, bucket(t)) for t in trades]
    labeled = [(t, b) for t, b in labeled if b is not None]
    avoid = {"q1", "q4"}
    kept = [t for t, b in labeled if b not in avoid]
    excluded = [t for t, b in labeled if b in avoid]

    print(f"\n=== pre-registered avoid-hypothesis (delta q1 U q4), "
          f"post-epoch kF-maker trades ===")
    print(f"total labeled: {len(labeled)}  (of {len(trades)} kF-maker trades; "
          f"{len(trades) - len(labeled)} had no calibration row for their ticker)")

    for name, pop in (("baseline (all)", [t for t, _ in labeled]),
                      ("excluded (q1+q4)", excluded),
                      ("kept (avoid q1+q4)", kept)):
        if not pop:
            print(f"  {name}: n=0")
            continue
        c = stats.mean_ci([t["pnl_cents"] for t in pop])
        total = sum(t["pnl_cents"] for t in pop) / 100.0
        print(f"  {name}: n={c['n']}  mean={c['mean']:+.2f}c "
              f"[{c['lo']:+.2f},{c['hi']:+.2f}]  total=${total:+.2f}")

    base_total = sum(t["pnl_cents"] for t, _ in labeled) / 100.0
    kept_total = sum(t["pnl_cents"] for t in kept) / 100.0
    print(f"\nswing from excluding q1+q4: ${kept_total - base_total:+.2f} "
          f"on this post-epoch sample "
          f"(July's in-sample projection was +$95.70 on 2,000 trades)")

    out = {
        "epoch_ts": EPOCH_TS,
        "calibration_post_epoch": {"n": ci["n"], "edge": ci["edge"],
                                    "lo": ci["lo"], "hi": ci["hi"]},
        "avoid_q1q4": {
            "n_total": len(labeled), "n_kept": len(kept), "n_excluded": len(excluded),
            "baseline_total_usd": base_total, "kept_total_usd": kept_total,
            "swing_usd": kept_total - base_total,
        },
    }
    out_path = os.path.join(os.path.dirname(__file__), "results",
                             "post_epoch_check.json")
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
