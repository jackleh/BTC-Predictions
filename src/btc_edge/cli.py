import argparse
import dataclasses
import datetime as dt
import json
import os
import sys
import time
from .config import load_config

def _participation_arg(value: str) -> float:
    """argparse type fn: participation must be in (0, 1] -- an out-of-range
    value (e.g. 5.0) would silently scale replay fills 5x."""
    f = float(value)
    if not 0 < f <= 1:
        raise argparse.ArgumentTypeError(
            f"participation must be in (0, 1], got {value}")
    return f

def _refuse_holdout_dir(path: str) -> None:
    """Exit if path is models/holdout itself or anything inside it. os.sep-safe:
    a naive string-prefix check would also block siblings like models/holdout2."""
    holdout = os.path.abspath("models/holdout")
    p = os.path.abspath(path)
    if p == holdout or p.startswith(holdout + os.sep):
        sys.exit("refusing to write into models/holdout (pinned evaluation artifacts)")

def main(argv=None):
    ap = argparse.ArgumentParser(prog="btc-edge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    bp = sub.add_parser("backfill-prices")
    bp.add_argument("--start", help="YYYY-MM, first Binance monthly archive")
    bp.add_argument("--end", help="YYYY-MM, last full Binance monthly archive")
    bp.add_argument("--daily-start", help="YYYY-MM-DD, first Binance DAILY archive "
                    "(for the gap after the last full month; published T+1)")
    bp.add_argument("--daily-end", help="YYYY-MM-DD, last Binance DAILY archive")
    bk = sub.add_parser("backfill-kalshi")
    bk.add_argument("--refresh-candles", action="store_true",
                    help="re-pull candlesticks for settled markets whose stored candles are "
                         "missing yes_low/yes_high (pre-V2-Task-3 rows), instead of the normal "
                         "top-up backfill")
    sub.add_parser("backfill-prints")
    sub.add_parser("movestats")
    tp = sub.add_parser("train")
    tp.add_argument("--end", help="YYYY-MM-DD; restrict training data to timestamps strictly before this UTC date (midnight cutoff)")
    tp.add_argument("--out", help="output dir for model artifacts (default: cfg.models_dir)")
    tv = sub.add_parser("train-v2")
    tv.add_argument("--out", help="output dir for v2 model artifacts (default: cfg.models_v2_dir)")
    th = sub.add_parser("train-holdout")
    th.add_argument("--pin-end", type=int, default=1782431100)
    th.add_argument("--out-root", default="models/holdout")
    tsk = sub.add_parser("train-shrunk")
    tsk.add_argument("--pin-end", type=int, default=1782431100)
    tsk.add_argument("--out", default="models/holdout/shrunk")
    bt = sub.add_parser("backtest")
    bt.add_argument("--models-dir", help="model artifacts dir (default: cfg.models_dir)")
    bt.add_argument("--price-source", default="binance", help="candles source (default: binance)")
    rp = sub.add_parser("replay")
    rp.add_argument("--models-dir", help="model artifacts dir (default: cfg.models_dir)")
    rp.add_argument("--price-source", default="binance", help="candles source (default: binance)")
    rv2 = sub.add_parser("replay-v2")
    rv2.add_argument("--models-dir", help="v2 model artifacts dir (default: cfg.models_v2_dir)")
    rv2.add_argument("--price-source", default="binance", help="candles source (default: binance)")
    rv2.add_argument("--fill-mode", default="prints", choices=["prints", "candles"],
                    help="fill evaluation mode: prints (default) or candles")
    rv2.add_argument("--participation", type=_participation_arg, default=None,
                    help="participation fraction in (0, 1] for prints mode "
                         "(default: cfg.replay_print_participation)")
    sub.add_parser("report")
    gp = sub.add_parser("gate")
    gp.add_argument("--models-dir",
                    help="model artifacts dir (default: models/gate if present, else cfg.models_dir; "
                         "with --v2, default: cfg.models_v2_dir)")
    gp.add_argument("--price-source", default="binance", help="candles source (default: binance)")
    gp.add_argument("--v2", action="store_true",
                    help="evaluate the v2 maker strategy: Track A via run_maker_replay "
                         "against the v2 (market-anchored) model instead of v1's taker replay; "
                         "Track B (paper_summary) is unchanged")
    he = sub.add_parser("holdout-eval")
    he.add_argument("--pin-end", type=int, default=1782431100,
                    help="pinned evaluation timestamp (default: 1782431100)")
    el = sub.add_parser("export-ledger")
    el.add_argument("--out", help="output path for the ledger JSON "
                    "(default: <cfg.models_dir>/ledger.json)")
    swp = sub.add_parser("sweep")
    swp.add_argument("--min-close-ts", type=int, default=None,
                     help="window start (default: model train boundary)")
    swp.add_argument("--max-close-ts", type=int, default=-1,
                     help="window end inclusive (default: shrink pin_ts so the "
                          "pinned holdout stays untouched; pass 0 for no bound)")
    swp.add_argument("--scales", default=None,
                     help="comma list overriding the shrink-scale grid, e.g. 0.5,1.0")
    swp.add_argument("--margins", default=None,
                     help="comma list overriding the maker-margin grid")
    swp.add_argument("--min-evs", default=None,
                     help="comma list overriding the taker min-EV grid; 'off' = no taker")
    swp.add_argument("--starts", default=None,
                     help="comma list overriding the quote-start-minute grid, e.g. 1,3,5")
    swp.add_argument("--improves", default=None,
                     help="comma list overriding the maker-improve grid: true,false")
    swp.add_argument("--extras", default=None,
                     help="comma list overriding the high-price extra-margin grid "
                          "(band edge fixed at 60c), e.g. 0,4,8")
    swp.add_argument("--fill-mode", default="prints", choices=["prints", "candles"],
                     help="fill evaluation mode (default: prints; candles for "
                          "windows without prints coverage)")
    swp.add_argument("--price-source", default="binance",
                     help="candles source for features (default: binance)")
    swp.add_argument("--models-dir", default=None,
                     help="model artifacts dir (default: cfg.models_v2_dir); "
                          "lets a lab-trained model be swept without deploying it")
    swp.add_argument("--out", default=None,
                     help="results JSON path (default: <cfg.models_v2_dir>/sweep-results.json)")
    run_p = sub.add_parser("run")
    run_p.add_argument("--config", help="path to a config.toml (default: config.toml in cwd)")
    rr = sub.add_parser("risk-replay")
    rr.add_argument("--caps", default="off,250,500,1000,2000",
                    help="comma list of daily caps in cents; 'off' = no cap")
    rr.add_argument("--consec", default="6",
                    help="comma list of streak halts; 'off' = none")
    rr.add_argument("--since-ts", type=int, default=0,
                    help="only fold trades placed at/after this epoch second")
    op = sub.add_parser("ops-report")
    op.add_argument("--config", help="path to a config.toml (default: config.toml in cwd); "
                    "point at config-demo.toml for the demo canary's DB")
    op.add_argument("--hours", type=int, default=168,
                    help="trailing window in hours (default: 168 = 7 days)")
    sub.add_parser("health")
    lb = sub.add_parser("leaderboard")
    lb.add_argument("--all", action="store_true", help="list every challenger flat")
    lb.add_argument("--group", help="drill into one model_group")
    lb.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    pr = sub.add_parser("promote")
    pr.add_argument("name")
    pr.add_argument("--force", action="store_true",
                    help="promote even if the challenger has not cleared the gate bar")
    cd = sub.add_parser("candidates")
    cd.add_argument("stage", choices=["train", "eval", "register"])
    cd.add_argument("--retrain", action="store_true",
                    help="train stage: retrain candidates that already have artifacts")
    wp = sub.add_parser("web")
    wp.add_argument("--port", type=int, default=8080, help="port to listen on (default: 8080)")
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
        if not (args.start and args.end) and not (args.daily_start and args.daily_end):
            sys.exit("backfill-prices: pass --start/--end (monthly) and/or "
                     "--daily-start/--daily-end (daily)")
        if args.start and args.end:
            n_binance = backfill.backfill_binance(httpx.Client(), conn, args.start, args.end)
            print(f"binance candles inserted (monthly): {n_binance}")
        if args.daily_start and args.daily_end:
            n_daily = backfill.backfill_binance_daily(
                httpx.Client(), conn, args.daily_start, args.daily_end)
            print(f"binance candles inserted (daily): {n_daily}")
        # Fill the gap between the last archive and now with Coinbase 1m data
        # (Coinbase's public candles endpoint only serves recent history, hence "last 7 days"
        # rather than reaching back to args.end).
        end_ts = int(time.time()) - 120  # margin so the in-progress candle is never frozen
        start_ts = end_ts - 7 * 86400
        n_coinbase = prices.backfill_coinbase(httpx.Client(), conn, start_ts, end_ts)
        print(f"coinbase candles inserted: {n_coinbase}")
    elif args.cmd == "backfill-kalshi":
        from . import backfill, kalshi, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        kc = kalshi.from_config(cfg)
        if args.refresh_candles:
            n_refreshed = backfill.refresh_kalshi_candles(kc, conn, cfg.series_ticker)
            print(f"kalshi candle rows refreshed (low/high backfill): {n_refreshed}")
        else:
            n_markets, n_candles = backfill.backfill_kalshi(kc, conn, cfg.series_ticker)
            print(f"kalshi markets upserted: {n_markets}")
            print(f"kalshi candle rows inserted: {n_candles}")
    elif args.cmd == "backfill-prints":
        from . import backfill, kalshi, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        kc = kalshi.from_config(cfg)
        markets_done, prints_inserted, markets_empty = backfill.backfill_prints_history(
            kc, conn, cfg.series_ticker)
        print(f"markets with prints: {markets_done}")
        print(f"trade prints inserted: {prints_inserted}")
        print(f"markets with no prints (retention gap): {markets_empty}")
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
        # Guard: check for holdout writes early, before config/DB
        if args.out:
            _refuse_holdout_dir(args.out)
        cfg = load_config()
        out_dir = args.out or cfg.models_dir
        # Also check the resolved out_dir in case default cfg.models_dir points into holdout
        _refuse_holdout_dir(out_dir)
        conn = store.connect(cfg.db_path)
        end_ts = None
        if args.end:
            end_ts = int(dt.datetime.strptime(args.end, "%Y-%m-%d")
                         .replace(tzinfo=dt.UTC).timestamp())
        X, y, ts = dataset.build(conn, end_ts=end_ts)
        print(f"dataset: n={len(X)} features={X.shape[1]}")
        version = model.train(X, y, ts, out_dir)
        print(f"trained model {version} -> {out_dir}")
    elif args.cmd == "train-v2":
        import numpy as np
        from . import dataset, dataset_v2, model, movestats, store
        # Guard: check for holdout writes early, before config/DB
        if args.out:
            _refuse_holdout_dir(args.out)
        cfg = load_config()
        out_dir = args.out or cfg.models_v2_dir
        # Also check the resolved out_dir in case default cfg.models_v2_dir points into holdout
        _refuse_holdout_dir(out_dir)
        conn = store.connect(cfg.db_path)
        stats = movestats.load_stats("models/move_stats.json")
        X, y, ts, meta = dataset_v2.build_v2(conn, stats)
        print(f"dataset: n={len(X)} features={X.shape[1]}")
        mid_idx = dataset_v2.V2_FEATURE_NAMES.index("market_mid")
        splits = dataset.walk_forward_splits(ts, train_days=30, val_days=7) or [
            (np.arange(int(len(X) * 0.8)), np.arange(int(len(X) * 0.8), len(X)))]
        for tr, va in splits[:-1]:
            p_mid = X[va, mid_idx]
            print(f"fold val_end={dt.datetime.fromtimestamp(int(ts[va].max()), dt.UTC):%Y-%m}"
                  f" market_mid_brier={model.brier(y[va], p_mid):.5f}")
        version = model.train(X, y, ts, out_dir, feature_names=dataset_v2.V2_FEATURE_NAMES,
                              train_days=30, val_days=7)
        print(f"trained v2 model {version} -> {out_dir}")
    elif args.cmd == "train-holdout":
        import numpy as np
        from . import dataset_v2, model, movestats, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        stats = movestats.load_stats("models/move_stats.json")
        X, y, ts, meta = dataset_v2.build_v2(conn, stats, flow=True,
                                             max_close_ts=args.pin_end)
        print(f"pinned dataset: n={len(X)} features={X.shape[1]} "
              f"pin_end={args.pin_end}")
        n_base = len(dataset_v2.V2_FEATURE_NAMES)
        v_base = model.train(X[:, :n_base], y, ts, f"{args.out_root}/baseline",
                             feature_names=dataset_v2.V2_FEATURE_NAMES,
                             train_days=30, val_days=7)
        v_flow = model.train(X, y, ts, f"{args.out_root}/flow",
                             feature_names=dataset_v2.V2_FLOW_FEATURE_NAMES,
                             train_days=30, val_days=7)
        print(f"baseline={v_base} flow={v_flow} -> {args.out_root}")
    elif args.cmd == "train-shrunk":
        import os
        import numpy as np
        from . import dataset_v2, model, movestats, shrink, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        stats = movestats.load_stats("models/move_stats.json")
        X, y, ts, meta = dataset_v2.build_v2(conn, stats, max_close_ts=args.pin_end)
        print(f"pinned dataset: n={len(X)} pin_end={args.pin_end}")
        oof = {}
        version = model.train(X, y, ts, args.out,
                              feature_names=dataset_v2.V2_FEATURE_NAMES,
                              train_days=30, val_days=7, oof_out=oof)
        if len(oof["idx"]) < 1000:
            sys.exit(f"insufficient OOF rows for shrinkage fit ({len(oof['idx'])})")
        mid_col = dataset_v2.V2_FEATURE_NAMES.index("market_mid")
        mid = X[oof["idx"], mid_col]
        d = oof["p_cal"] - mid
        resid = y[oof["idx"]] - mid
        art = shrink.fit_deviation_map(d, resid, n_oof=len(d), pin_ts=args.pin_end)
        shrink.save_map(art, args.out)
        m = model.load(args.out)
        base_meta_path = "models/holdout/baseline/meta.json"
        if os.path.exists(base_meta_path):
            with open(base_meta_path) as f:
                base_meta = json.load(f)
            if (base_meta["train_end_ts"] != m.train_end_ts
                    or base_meta["feature_names"] != m.feature_names):
                sys.exit(f"controlled-pair mismatch: baseline train_end_ts="
                         f"{base_meta['train_end_ts']} features="
                         f"{len(base_meta['feature_names'])} vs shrunk "
                         f"{m.train_end_ts}/{len(m.feature_names)}")
            print(f"controlled pair OK: train_end_ts={m.train_end_ts} == baseline")
        print(f"shrunk model {version} -> {args.out} (n_oof={len(d)})")
    elif args.cmd == "backtest":
        from . import model as model_mod, replay, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        m = model_mod.load(args.models_dir or cfg.models_dir)
        result = replay.run_price_backtest(conn, m, cfg, source=args.price_source)
        print(f"model={m.version} train_end_ts={m.train_end_ts} price_source={args.price_source}")
        print(json.dumps(result, indent=2))
    elif args.cmd == "replay":
        from . import model as model_mod, replay, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        m = model_mod.load(args.models_dir or cfg.models_dir)
        result = replay.run_replay(conn, m, cfg, price_source=args.price_source)
        print(f"model={m.version} train_end_ts={m.train_end_ts} price_source={args.price_source}")
        print(json.dumps(dataclasses.asdict(result), indent=2))
        print("monthly P&L (cents):")
        for month, pnl in sorted(result.monthly_pnl.items()):
            print(f"  {month}: {pnl}")
    elif args.cmd == "replay-v2":
        from . import model as model_mod, movestats, replay_v2, store
        cfg = load_config()
        # Override participation if specified via CLI
        if args.participation is not None:
            cfg = dataclasses.replace(cfg, replay_print_participation=args.participation)
        conn = store.connect(cfg.db_path)
        m = model_mod.load(args.models_dir or cfg.models_v2_dir)
        stats = movestats.load_stats("models/move_stats.json")
        result = replay_v2.run_maker_replay(conn, m, stats, cfg, price_source=args.price_source,
                                            fill_mode=args.fill_mode)
        print(f"model={m.version} train_end_ts={m.train_end_ts} price_source={args.price_source}")
        print(json.dumps(dataclasses.asdict(result), indent=2))
        fill_rate = (result.orders_filled / result.orders_placed) if result.orders_placed else 0.0
        print(f"fill_rate: {fill_rate:.4f} ({result.orders_filled}/{result.orders_placed})")
        print("monthly P&L (cents):")
        for month, pnl in sorted(result.monthly_pnl.items()):
            print(f"  {month}: {pnl}")
    elif args.cmd == "report":
        from . import report, store
        cfg = load_config()
        conn = store.connect_ro(cfg.db_path)
        summary = report.paper_summary(conn, cfg.track_b_start_ts)
        if conn.execute("SELECT 1 FROM paper_orders LIMIT 1").fetchone():
            summary["fill_quality"] = report.fill_quality(conn)
            summary["minute_brier"] = report.minute_brier(conn)
        print(report.render(summary))
    elif args.cmd == "gate":
        import os
        from . import model as model_mod, report, replay, store
        cfg = load_config()
        conn = store.connect_ro(cfg.db_path)
        paper = report.paper_summary(conn, cfg.track_b_start_ts)
        if args.v2:
            from . import movestats, replay_v2
            # v2 Track A: maker replay (run_maker_replay) against the market-anchored
            # model. No "models/gate"-style held-out convention exists yet for v2;
            # cfg.models_v2_dir is the only trained v2 artifact directory today.
            models_dir = args.models_dir or cfg.models_v2_dir
            m = model_mod.load(models_dir)
            stats = movestats.load_stats("models/move_stats.json")
            result = replay_v2.run_maker_replay(conn, m, stats, cfg, price_source=args.price_source,
                                                fill_mode="prints")
        else:
            # Default: models/gate if present, else cfg.models_dir; overridable via --models-dir
            models_dir = args.models_dir or (
                "models/gate" if os.path.exists("models/gate") else cfg.models_dir)
            m = model_mod.load(models_dir)
            result = replay.run_replay(conn, m, cfg, price_source=args.price_source)
        gate_eval = report.evaluate_gate(paper, result)
        print(f"gate model: {m.version} (dir={models_dir}, train_end_ts={m.train_end_ts}, "
              f"v2={args.v2})")
        print(json.dumps({
            "track_a_pass": gate_eval["track_a_pass"],
            "track_a_strong": gate_eval["track_a_strong"],
            "track_b_required_days": gate_eval["track_b_required_days"],
            "track_b_required_trades": gate_eval["track_b_required_trades"],
            "track_b_pass": gate_eval["track_b_pass"],
            "overall": gate_eval["overall"],
        }, indent=2))
        if gate_eval["reasons"]:
            print("\nReasons for gate outcome:")
            for r in gate_eval["reasons"]:
                print(f"  - {r}")
        exit(0 if gate_eval["overall"] else 1)
    elif args.cmd == "holdout-eval":
        import os
        from . import model as model_mod, movestats, replay_v2, store
        cfg = load_config()
        conn = store.connect_ro(cfg.db_path)
        stats = movestats.load_stats("models/move_stats.json")

        # Compute min_close_ts for the holdout period
        min_close_ts = args.pin_end + cfg.horizon_minutes * 60

        # Load and evaluate baseline model
        bl_model = model_mod.load("models/holdout/baseline")
        bl_result = replay_v2.run_maker_replay(conn, bl_model, stats, cfg,
                                               price_source="binance",
                                               fill_mode="prints",
                                               min_close_ts=min_close_ts)

        # Print baseline metrics
        bl_fill_rate = (bl_result.orders_filled / bl_result.orders_placed) if bl_result.orders_placed else 0.0
        print(f"baseline: n_traded={bl_result.n_traded} pnl={bl_result.pnl_cents} "
              f"fill-rate={bl_fill_rate:.4f} brier_traded_model={bl_result.brier_traded_model} "
              f"brier_traded_price={bl_result.brier_traded_price}")

        shrunk_dir = "models/holdout/shrunk"
        if os.path.exists(shrunk_dir):
            # ROUND 2 (deviation-shrinkage): flow was refuted by the round-1
            # verdict (spec 2026-07-14 flow-features), so it is intentionally
            # skipped here -- only baseline (already evaluated above) and the
            # shrunk model are compared, per the round-2 verdict block.
            print("shrunk artifact detected: evaluating baseline + shrunk only "
                  "(flow is refuted by the round-1 verdict; skipping flow "
                  "evaluation here)")
            sh_model = model_mod.load(shrunk_dir)
            sh_result = replay_v2.run_maker_replay(conn, sh_model, stats, cfg,
                                                   price_source="binance",
                                                   fill_mode="prints",
                                                   min_close_ts=min_close_ts)
            sh_fill_rate = (sh_result.orders_filled / sh_result.orders_placed) if sh_result.orders_placed else 0.0
            print(f"shrunk: n_traded={sh_result.n_traded} pnl={sh_result.pnl_cents} "
                  f"fill-rate={sh_fill_rate:.4f} brier_traded_model={sh_result.brier_traded_model} "
                  f"brier_traded_price={sh_result.brier_traded_price}")

            sh, bl = sh_result, bl_result
            crit_a = (sh.brier_traded_model is not None
                      and sh.brier_traded_model < sh.brier_traded_price)
            crit_b = (sh.brier_traded_model is not None
                      and bl.brier_traded_model is not None
                      and sh.brier_traded_model < bl.brier_traded_model)
            crit_c = sh.n_traded >= 200
            print("PRE-REGISTERED CRITERIA (spec 2026-07-14 deviation-shrinkage §4):")
            print(f"  (a) shrunk traded-brier beats entry prices: {crit_a}")
            print(f"  (b) shrunk traded-brier beats same-run baseline: {crit_b}")
            print(f"  (c) n_traded >= 200: {crit_c} (n={sh.n_traded})")
            if crit_a and crit_b and crit_c:
                print("VERDICT: PASS"); sys.exit(0)
            if crit_a and crit_b:
                print("VERDICT: INCONCLUSIVE (trade-count floor)"); sys.exit(2)
            print("VERDICT: FAIL"); sys.exit(1)

        # Load and evaluate flow model (round-1 path; only reached when
        # models/holdout/shrunk is absent -- behavior below is unchanged
        # from round 1)
        fl_model = model_mod.load("models/holdout/flow")
        fl_result = replay_v2.run_maker_replay(conn, fl_model, stats, cfg,
                                               price_source="binance",
                                               fill_mode="prints",
                                               min_close_ts=min_close_ts)

        # Print flow metrics
        fl_fill_rate = (fl_result.orders_filled / fl_result.orders_placed) if fl_result.orders_placed else 0.0
        print(f"flow: n_traded={fl_result.n_traded} pnl={fl_result.pnl_cents} "
              f"fill-rate={fl_fill_rate:.4f} brier_traded_model={fl_result.brier_traded_model} "
              f"brier_traded_price={fl_result.brier_traded_price}")

        # Verdict block (verbatim from brief)
        crit_a = fl_result.brier_traded_model is not None and \
                 fl_result.brier_traded_model < fl_result.brier_traded_price
        crit_b = fl_result.brier_traded_model is not None and \
                 bl_result.brier_traded_model is not None and \
                 fl_result.brier_traded_model < bl_result.brier_traded_model
        print("PRE-REGISTERED CRITERIA (spec 2026-07-14 flow-features §4):")
        print(f"  (a) flow traded-brier beats entry prices: {crit_a}")
        print(f"  (b) flow traded-brier beats matched baseline: {crit_b}")
        print(f"VERDICT: {'PASS' if (crit_a and crit_b) else 'FAIL'}")
        sys.exit(0 if (crit_a and crit_b) else 1)
    elif args.cmd == "export-ledger":
        import os
        from . import model as model_mod, movestats, replay_v2, store
        cfg = load_config()
        conn = store.connect_ro(cfg.db_path)
        m = model_mod.load(cfg.models_v2_dir)
        stats = movestats.load_stats("models/move_stats.json")
        records = []
        # Mirrors Task 9's checkpoint invocation: models/v2 model, both
        # price-source legs (binance then coinbase).
        for leg in ("binance", "coinbase"):
            collected = []
            result = replay_v2.run_maker_replay(
                conn, m, stats, cfg, price_source=leg, collect=collected, fill_mode="prints")
            for rec in collected:
                rec["leg"] = leg
            records.extend(collected)
            print(f"leg={leg}: trades={result.trades} orders_filled={result.orders_filled} "
                  f"records={len(collected)}")
        records.sort(key=lambda rec: rec["ts"])
        out_path = args.out or os.path.join(cfg.models_dir, "ledger.json")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        payload = {"generated_ts": int(time.time()), "model_version": m.version,
                   "records": records}
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"ledger written: {out_path} ({len(records)} records)")
    elif args.cmd == "sweep":
        import os
        from . import model as model_mod, movestats, shrink as shrink_mod, store, sweep
        cfg = load_config()
        conn = store.connect_ro(cfg.db_path)
        mdir = args.models_dir or cfg.models_v2_dir
        base = model_mod.load(mdir, apply_shrink=False)
        art = shrink_mod.load_map(mdir)
        stats = movestats.load_stats(f"{cfg.models_dir}/move_stats.json")
        # Default window end = shrink pin_ts: the pinned holdout is never
        # part of selection. --max-close-ts 0 removes the bound (holdout
        # confirmation runs use --min-close-ts pin_ts with 0 here).
        if args.max_close_ts == -1:
            if art is None or "pin_ts" not in art:
                print("no shrink artifact pin_ts; pass --max-close-ts explicitly")
                sys.exit(2)
            max_close = art["pin_ts"]
        else:
            max_close = args.max_close_ts or None
        def _floats(s):
            return tuple(None if v.strip().lower() == "off" else float(v)
                         for v in s.split(","))
        scales = _floats(args.scales) if args.scales else sweep.SCALES
        margins = _floats(args.margins) if args.margins else sweep.MARGINS
        min_evs = _floats(args.min_evs) if args.min_evs else sweep.MIN_EVS
        starts = (tuple(int(v) for v in args.starts.split(","))
                  if args.starts else sweep.STARTS)
        improves = (tuple(v.strip().lower() in ("true", "1", "y", "yes")
                          for v in args.improves.split(","))
                    if args.improves else sweep.IMPROVES)
        extras = _floats(args.extras) if args.extras else sweep.EXTRAS
        results = sweep.run_sweep(
            conn, cfg, base, art, stats,
            min_close_ts=args.min_close_ts or 0, max_close_ts=max_close,
            scales=scales, margins=margins, min_evs=min_evs,
            starts=starts, improves=improves, extras=extras,
            fill_mode=args.fill_mode,
            price_source=args.price_source, progress=print)
        print(sweep.render_table(results))
        winner, floor = sweep.select_winner(results)
        if winner is None:
            print("\nselection rule: NO config passes (traded-Brier < entry-price "
                  "Brier with >=10 trades/day). Do not deploy from this sweep.")
        else:
            print(f"\nselection rule winner (volume floor {floor}/day): "
                  f"scale={winner['scale']} margin={winner['margin']} "
                  f"min_ev={winner['min_ev']} start={winner.get('start', 1)} "
                  f"improve={winner.get('improve', True)} "
                  f"pnl=${winner['pnl_cents']/100:.2f} "
                  f"trades={winner['trades']} ({winner['trades_per_day']:.1f}/day)")
        out_path = args.out or os.path.join(cfg.models_v2_dir, "sweep-results.json")
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump({"generated_ts": int(time.time()),
                       "model_version": base.version,
                       "window": {"min_close_ts": args.min_close_ts or 0,
                                  "max_close_ts": max_close},
                       "results": results,
                       "winner": winner, "volume_floor": floor}, f, indent=2)
        print(f"results written: {out_path}")
    elif args.cmd == "web":
        from . import webapp
        cfg = load_config()
        app = webapp.create_app(cfg, config_path="config.toml")
        app.run(host="127.0.0.1", port=args.port)
    elif args.cmd == "run":
        from . import scheduler
        scheduler.run_daemon(load_config(args.config))
    elif args.cmd == "risk-replay":
        from . import risk_replay as rr_mod, store
        cfg = load_config()
        conn = store.connect_ro(cfg.db_path)
        trades = [dict(r) for r in conn.execute(
            """SELECT ts, pnl_cents FROM trades
               WHERE status='settled' AND mode='paper' AND ts>=?
               ORDER BY ts, id""", (args.since_ts,))]
        def _vals(s):
            return [None if v.strip().lower() == "off" else int(v)
                    for v in s.split(",")]
        results = [rr_mod.risk_replay(trades, cap, consec)
                   for cap in _vals(args.caps) for consec in _vals(args.consec)]
        print(f"{len(trades)} settled paper trades folded "
              f"(paper stream is halt-invariant; see risk_replay.py)")
        print(rr_mod.render_table(results))
    elif args.cmd == "ops-report":
        import datetime as _dt
        from . import ops, store
        cfg = load_config(args.config)
        conn = store.connect_ro(cfg.db_path)
        since = int(time.time()) - args.hours * 3600
        s = ops.summary(conn, since)
        print(f"ops report: env db={cfg.db_path} trailing {args.hours}h")
        if not s["counts"]:
            print("  no ops events -- healthy (verify the daemon actually "
                  "placed orders; silence without activity proves nothing)")
        for kind in sorted(s["counts"]):
            tag = "CRITICAL" if kind in ops.CRITICAL else "counted"
            print(f"  {kind:20} {s['counts'][kind]:6}  [{tag}]")
        if s["critical"]:
            print(f"\n{s['critical_total']} CRITICAL event(s), newest first:")
            for e in s["critical"]:
                when = _dt.datetime.fromtimestamp(e["ts"], _dt.UTC).strftime("%m-%d %H:%M")
                print(f"  {when} [{e['env']}] {e['kind']} {e['ticker'] or '-'}: "
                      f"{(e['detail'] or '')[:140]}")
        sys.exit(1 if s["critical_total"] else 0)
    elif args.cmd == "health":
        import os
        from . import store
        try:
            cfg = load_config()
        except Exception as e:
            print(f"config: FAILED to load ({e})")
            return
        print(f"env={cfg.env}  mode={cfg.mode}  gate_passed={cfg.gate_passed}")

        log_path = "logs/daemon.err"
        try:
            age_s = time.time() - os.path.getmtime(log_path)
            print(f"daemon log ({log_path}): last write {age_s:.0f}s ago")
        except OSError:
            print(f"daemon log ({log_path}): not found")

        try:
            conn = store.connect_ro(cfg.db_path)
        except Exception as e:
            print(f"db ({cfg.db_path}): unavailable ({e})")
            return
        try:
            try:
                open_orders = store.open_live_orders(conn, env=cfg.env)
                print(f"open live orders (DB, env={cfg.env}): {len(open_orders)}")
            except Exception as e:
                print(f"open live orders (DB): error ({e})")

            # API resting count: only attempted when creds are actually
            # configured for this env (never require network / never crash
            # when running e.g. on a box with no Kalshi credentials at all).
            if cfg.kalshi_key_id and cfg.kalshi_private_key_path:
                try:
                    from . import kalshi
                    kc = kalshi.from_config(cfg)
                    resting = kc.get_orders(status="resting").get("orders", [])
                    print(f"open live orders (API resting): {len(resting)}")
                except Exception as e:
                    print(f"open live orders (API resting): unavailable ({e})")
            else:
                print("open live orders (API resting): skipped (no credentials configured)")

            now = int(time.time())
            day_start = now - now % 86400
            for mode in ("paper", "live"):
                try:
                    row = conn.execute(
                        "SELECT COALESCE(SUM(pnl_cents),0) s FROM trades "
                        "WHERE status='settled' AND on_book=1 AND ts>=? AND mode=?",
                        (day_start, mode)).fetchone()
                    print(f"today's {mode}-book P&L: {row['s'] / 100:+.2f}")
                except Exception as e:
                    print(f"today's {mode}-book P&L: error ({e})")
        finally:
            conn.close()
    elif args.cmd == "leaderboard":
        from . import leaderboard, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        data = leaderboard.build(conn)
        if args.json:
            print(json.dumps(data, default=str))
        else:
            print(leaderboard.render(data, show_all=args.all, group=args.group))
    elif args.cmd == "promote":
        from . import promote as promote_mod, store
        cfg = load_config()
        conn = store.connect(cfg.db_path)
        print(promote_mod.promote(conn, args.name, force=args.force))
    elif args.cmd == "candidates":
        import time as time_mod
        from . import candidates as cand_mod, movestats, store
        cfg = load_config()
        settings, cands = cand_mod.load_candidates("candidates.toml")
        if args.stage == "train":
            if not cands:
                sys.exit("candidates.toml has no candidates")
            conn = store.connect(cfg.db_path)
            stats = movestats.load_stats("models/move_stats.json")
            out = cand_mod.train_stage(conn, settings, cands,
                                       now_ts=int(time_mod.time()), stats=stats,
                                       retrain=args.retrain)
            print(f"cutoff: {out['cutoff']}")
            print(f"trained: {len(out['trained'])}  skipped: {len(out['skipped'])}")
            for n in out["shrink_skipped"]:
                print(f"  SHRINK SKIPPED (OOF too thin): {n}")
        elif args.stage == "eval":
            conn = store.connect(cfg.db_path)
            stats = movestats.load_stats("models/move_stats.json")
            results = cand_mod.eval_stage(conn, cfg, stats=stats)
            print(cand_mod.render_eval(results))
            n_pass = sum(1 for m in results["candidates"].values()
                         if m.get("passes_bar"))
            print(f"\n{n_pass} candidate(s) clear the bar. "
                  f"Register with:  btc-edge candidates register")
        else:  # register
            results = cand_mod.read_results()
            added = cand_mod.register_stage(results, cfg)
            if not added:
                print("no new survivors to register")
            else:
                for n in added:
                    print(f"registered: {n}")
                print("-> restart the daemon to start their books")
