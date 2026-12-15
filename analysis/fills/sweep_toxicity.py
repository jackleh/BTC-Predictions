"""CORRECTION (2026-12-15): the positive "kept" P&L this prints is a lookahead artifact;
its train/test split does not protect against it. See lookahead_check.py.

Finer toxicity-pull threshold sweep (2026-12-01), now that 4x the kF fill
history (36.8k fills vs ~8k when 0.02/2.0bps was frozen in
analysis/fills/diagnose.py) is available.

diagnose.py's pull_rule() tests each signal independently on a 4-point grid.
This replicates the ACTUAL deployed OR-rule (toxicity.py:toxic_sides --
pull if pre_drift < -d_th OR mom_bps < -m_th) on a finer (d_th, m_th) grid,
and -- since this is still in-sample/post-hoc exactly like the original --
adds a time-ordered train/test split so a chosen threshold has to survive
an out-of-sample check before it counts as a finding.

Usage: .venv/bin/python -m analysis.fills.sweep_toxicity
"""
import json
import os

from analysis.fills.diagnose import load_fills
from analysis.regime.extract import connect_ro

DB = "data/btc_edge.db"
OUT_DIR = os.path.join(os.path.dirname(__file__), "results")

D_GRID = [0.0, 0.005, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.08]
M_GRID = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0]
CURRENT = (0.02, 2.0)


def apply_rule(fills, d_th, m_th):
    pulled, kept = [], []
    for f in fills:
        pull = ((d_th > 0 and f["pre_drift"] is not None and f["pre_drift"] < -d_th) or
                (m_th > 0 and f["mom_bps"] is not None and f["mom_bps"] < -m_th))
        (pulled if pull else kept).append(f)
    return pulled, kept


def score(fills, d_th, m_th):
    pulled, kept = apply_rule(fills, d_th, m_th)
    return {
        "d_th": d_th, "m_th": m_th,
        "kept_n": len(kept), "kept_pnl": sum(f["pnl_cents"] for f in kept) / 100.0,
        "pulled_n": len(pulled), "pulled_pnl": sum(f["pnl_cents"] for f in pulled) / 100.0,
    }


def grid_search(fills):
    results = [score(fills, d, m) for d in D_GRID for m in M_GRID
               if not (d == 0.0 and m == 0.0)]
    results.sort(key=lambda r: r["kept_pnl"], reverse=True)
    return results


def main():
    conn = connect_ro(DB)
    fills = load_fills(conn, "%-kF")
    fills.sort(key=lambda f: f["ts"])
    n = len(fills)
    split = int(n * 0.6)
    train, test = fills[:split], fills[split:]
    print(f"pooled kF fills: n={n}  train={len(train)} "
          f"({train[0]['ts']}-{train[-1]['ts']})  "
          f"test={len(test)} ({test[0]['ts']}-{test[-1]['ts']})")

    baseline_all = sum(f["pnl_cents"] for f in fills) / 100.0
    baseline_train = sum(f["pnl_cents"] for f in train) / 100.0
    baseline_test = sum(f["pnl_cents"] for f in test) / 100.0
    print(f"no-pull baseline: all=${baseline_all:+.2f}  "
          f"train=${baseline_train:+.2f}  test=${baseline_test:+.2f}")

    cur_all = score(fills, *CURRENT)
    cur_test = score(test, *CURRENT)
    print(f"current deployed (d={CURRENT[0]}, m={CURRENT[1]}): "
          f"all kept=${cur_all['kept_pnl']:+.2f} (n={cur_all['kept_n']})  "
          f"test-only kept=${cur_test['kept_pnl']:+.2f} (n={cur_test['kept_n']})")

    print("\n=== top 10 (d_th, m_th) by TRAIN kept_pnl ===")
    train_ranked = grid_search(train)
    for r in train_ranked[:10]:
        print(f"  d={r['d_th']:<6} m={r['m_th']:<5} "
              f"train_kept=${r['kept_pnl']:+8.2f} (n={r['kept_n']})")

    best = train_ranked[0]
    best_on_test = score(test, best["d_th"], best["m_th"])
    print(f"\nbest-on-train (d={best['d_th']}, m={best['m_th']}) "
          f"evaluated OUT-OF-SAMPLE on test: "
          f"kept=${best_on_test['kept_pnl']:+.2f} (n={best_on_test['kept_n']})  "
          f"vs current-on-test=${cur_test['kept_pnl']:+.2f}  "
          f"vs no-pull-on-test=${baseline_test:+.2f}")

    print("\n=== full-sample grid (for reference; in-sample) ===")
    full_ranked = grid_search(fills)
    for r in full_ranked[:10]:
        print(f"  d={r['d_th']:<6} m={r['m_th']:<5} "
              f"kept=${r['kept_pnl']:+8.2f} (n={r['kept_n']})")

    os.makedirs(OUT_DIR, exist_ok=True)
    out = {
        "n_fills": n, "split_idx": split,
        "baseline": {"all": baseline_all, "train": baseline_train, "test": baseline_test},
        "current_deployed": {"d_th": CURRENT[0], "m_th": CURRENT[1],
                              "all": cur_all, "test": cur_test},
        "train_ranked": train_ranked,
        "best_on_train_scored_on_test": best_on_test,
        "full_sample_ranked": full_ranked,
    }
    with open(os.path.join(OUT_DIR, "toxicity_sweep.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nwrote {OUT_DIR}/toxicity_sweep.json")


if __name__ == "__main__":
    main()
