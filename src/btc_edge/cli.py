import argparse
import json
import time
from .config import load_config

def main(argv=None):
    ap = argparse.ArgumentParser(prog="btc-edge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    bp = sub.add_parser("backfill-prices")
    bp.add_argument("--start", required=True, help="YYYY-MM, first Binance monthly archive")
    bp.add_argument("--end", required=True, help="YYYY-MM, last full Binance monthly archive")
    sub.add_parser("backfill-kalshi")
    sub.add_parser("movestats")
    sub.add_parser("train")
    sub.add_parser("backtest")
    sub.add_parser("run")
    args = ap.parse_args(argv)
    if args.cmd == "discover":
        from . import kalshi
        cfg = load_config()
        kc = kalshi.from_config(cfg)
        out = kc.get_markets(series_ticker=cfg.series_ticker, status="open")
        for m in out["markets"][:5]:
            print(json.dumps({k: m.get(k) for k in
                  ("ticker", "open_time", "close_time", "status",
                   "yes_bid", "yes_ask", "floor_strike", "cap_strike",
                   "rules_primary")}, indent=2, default=str))
    elif args.cmd == "backfill-prices":
        import httpx
        from . import backfill, prices, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        n_binance = backfill.backfill_binance(httpx.Client(), conn, args.start, args.end)
        print(f"binance candles inserted: {n_binance}")
        # Fill the gap between the last full Binance month and now with Coinbase 1m data
        # (Coinbase's public candles endpoint only serves recent history, hence "last 7 days"
        # rather than reaching back to args.end).
        end_ts = int(time.time())
        start_ts = end_ts - 7 * 86400
        n_coinbase = prices.backfill_coinbase(httpx.Client(), conn, start_ts, end_ts)
        print(f"coinbase candles inserted: {n_coinbase}")
    elif args.cmd == "backfill-kalshi":
        from . import backfill, kalshi, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        kc = kalshi.from_config(cfg)
        n_markets, n_candles = backfill.backfill_kalshi(kc, conn, cfg.series_ticker)
        print(f"kalshi markets upserted: {n_markets}")
        print(f"kalshi candle rows inserted: {n_candles}")
    elif args.cmd == "movestats":
        import os
        from . import movestats, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        stats = movestats.compute_move_stats(conn)
        os.makedirs("models", exist_ok=True)
        movestats.save_stats(stats, "models/move_stats.json")
        allb = stats["buckets"]["_all"]
        print(f"_all bucket: n={allb['n']}, mean_bps={allb['mean_bps']:.2f}, "
              f"std_bps={allb['std_bps']:.2f}, mean_abs_bps={allb['mean_abs_bps']:.2f}, "
              f"p_up={allb['p_up']:.4f}")
    elif args.cmd == "train":
        from . import dataset, model, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        X, y, ts = dataset.build(conn)
        print(f"dataset: n={len(X)} features={X.shape[1]}")
        version = model.train(X, y, ts, cfg.models_dir)
        print(f"trained model {version} -> {cfg.models_dir}")
    elif args.cmd == "backtest":
        # Wired in Task 13.
        raise NotImplementedError("backtest is implemented in Task 13")
    elif args.cmd == "run":
        from . import scheduler
        scheduler.run_daemon(load_config())
