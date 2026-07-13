import asyncio
import dataclasses
import datetime as dt
import json
import logging
import math
import time
from typing import Callable
from . import broker as broker_mod
from . import decision as decision_mod
from . import features, fills, kalshi, movestats, quoter, store
from .backfill import to_epoch

log = logging.getLogger("btc_edge")

def next_mark(now_ts: int, interval_s: int = 900) -> int:
    return (now_ts // interval_s + 1) * interval_s

def missed_marks(last_mark, current_mark: int, interval_s: int = 900) -> list[int]:
    if last_mark is None:
        return []
    return list(range(int(last_mark) + interval_s, current_mark, interval_s))

def find_active_market(markets: list[dict], mark_close_ts: int):
    for m in markets:
        if to_epoch(m["close_time"]) == mark_close_ts:
            return m
    return None

def utc_midnight(ts: int) -> int:
    d = dt.datetime.fromtimestamp(ts, dt.UTC)
    return int(d.replace(hour=0, minute=0, second=0, microsecond=0).timestamp())

@dataclasses.dataclass
class Deps:
    conn: object; cfg: object; kc: object; model: object; stats: dict
    broker: object; kraken_close: Callable; now: Callable[[], int]
    model_v2: object = None

def _skip(deps, mark_ts, ticker, reason, p_up=None, baseline=None):
    store.insert_prediction(deps.conn, mark_ts=mark_ts, ticker=ticker or "",
        p_up=p_up or 0.0, baseline_p=baseline or 0.0, strike=0.0,
        typical_move_bps=0.0, features_json="{}",
        model_version=deps.model.version, decided="skip", reason=reason)

def _has_position(conn, ticker: str) -> bool:
    return conn.execute("SELECT 1 FROM trades WHERE ticker=? LIMIT 1", (ticker,)).fetchone() is not None

def run_cycle(deps: Deps, mark_ts: int) -> None:
    cfg = deps.cfg
    closes = store.recent_closes(deps.conn, "coinbase", mark_ts, 61)
    if len(closes) < 61:
        return _skip(deps, mark_ts, None, "stale_data")
    if closes[-1][0] < mark_ts - 120:
        return _skip(deps, mark_ts, None, "stale_data")
    kts, kclose = deps.kraken_close()
    from .prices import divergence_bps
    if kclose > 0 and divergence_bps(closes[-1][1], kclose) > cfg.divergence_bps:
        return _skip(deps, mark_ts, None, "source_divergence")
    feats = features.build_features(closes)
    if feats is None:
        return _skip(deps, mark_ts, None, "gapped_data")
    markets = deps.kc.get_markets(series_ticker=cfg.series_ticker, status="open")["markets"]
    market = find_active_market(markets, mark_ts + cfg.horizon_minutes * 60)
    if market is None:
        return _skip(deps, mark_ts, None, "no_market")
    ticker = market["ticker"]
    if _has_position(deps.conn, ticker):
        return _skip(deps, mark_ts, ticker, "position_exists")
    quote = deps.kc.get_quote(ticker)
    store.insert_quote(deps.conn, quote)
    p_up = deps.model.predict_p_up(feats)
    hour = dt.datetime.fromtimestamp(mark_ts, dt.UTC).hour
    baseline = movestats.baseline_prob(deps.stats, hour)
    typical = movestats.typical_move_bps(deps.stats, hour)
    strike = market.get("floor_strike") or closes[-1][1]
    risk = broker_mod.risk_state_from_db(deps.conn, utc_midnight(mark_ts),
                                         cfg.killswitch_path)
    d = decision_mod.decide(p_up, quote, cfg, risk)
    # Maker mode: run_cycle keeps recording its per-mark decision (the v1
    # diagnostic record) but never executes -- the quote loop is the ONLY
    # trader (its taker fallback covers big-edge cases with the v2 model).
    # Without this, run_cycle's fixed-timing taker entry (mark+entry_delay_s)
    # reliably claimed the position before the quote loop could rest an order
    # (observed live 2026-07-13), defeating the maker strategy entirely.
    suppressed = d.action != "skip" and cfg.execution == "maker"
    reason = "maker_mode_no_exec" if suppressed else d.reason
    pid = store.insert_prediction(deps.conn, mark_ts=mark_ts, ticker=ticker,
        p_up=p_up, baseline_p=baseline, strike=float(strike),
        typical_move_bps=typical, features_json=json.dumps(feats),
        model_version=deps.model.version, decided=d.action, reason=reason)
    log.info("mark=%s p_up=%.3f baseline=%.3f strike=%s typical=%.1fbps -> %s %s",
             mark_ts, p_up, baseline, strike, typical, d.action, reason)
    if d.action != "skip" and not suppressed:
        try:
            deps.broker.execute(d, quote, pid, deps.now())
        except Exception:
            log.exception("broker execute failed at %s", mark_ts)

def _v2_features(deps: Deps, market: dict, t0: int,
                  closes: list[tuple[int, float]], quote) -> tuple[dict, float, int] | None:
    """Build the v2 feature dict for a completed minute t0.

    Mirrors dataset_v2.build_v2's per-minute feature construction (same
    delta/minutes_left/baseline_p formulas) so the live model sees inputs
    shaped like training data. market_mid is taken from the live quote
    (not a persisted kalshi_candles row -- there is no "current" candle row
    yet at prediction time) which is the live analogue of the training-time
    candle mid.

    Returns (f2, strike, hour), or None if features couldn't be built. hour
    is returned for callers that also need a plain (non-delta-adjusted)
    baseline/typical for the predictions row, matching v1's convention.
    """
    feats = features.build_features(closes)
    if feats is None:
        return None
    px = closes[-1][1]
    strike = market.get("floor_strike") or px
    delta_bps = 1e4 * math.log(px / strike) if strike > 0 and px > 0 else 0.0
    minutes_left = (to_epoch(market["close_time"]) - t0) / 60
    hour = dt.datetime.fromtimestamp(t0, dt.UTC).hour
    f2 = dict(feats)
    f2["delta_bps"] = delta_bps
    f2["minutes_left"] = minutes_left
    f2["market_mid"] = (quote.yes_bid + quote.yes_ask) / 200
    f2["baseline_p"] = movestats.baseline_prob(deps.stats, hour, -delta_bps, minutes_left)
    return f2, float(strike), hour

def quote_iteration(deps: Deps, market: dict, now_ts: int) -> None:
    """One maker-loop body: poll prints, apply fills, then (if still flat)
    predict and either take the taker fallback or maintain resting orders.

    Synchronous, never raises (same hardening pattern as process_mark): the
    whole body runs under a single try/except so a bad tick can't kill the
    daemon's event loop.
    """
    try:
        cfg = deps.cfg
        conn = deps.conn
        ticker = market["ticker"]
        mark_ts = to_epoch(market["close_time"]) - cfg.horizon_minutes * 60

        quote = deps.kc.get_quote(ticker)
        store.insert_quote(conn, quote)

        # Poll trade prints since our last checkpoint (defaulting to the
        # market's open) so fills.print_fill has fresh data to work with.
        state_key = f"prints_ts:{ticker}"
        last = store.get_state(conn, state_key)
        last = int(last) if last is not None else mark_ts
        out = deps.kc.get_trades(ticker, min_ts=last)
        parsed = [kalshi.parse_print(t) for t in out.get("trades", [])]
        if parsed:
            store.insert_trade_prints(conn, parsed)
            store.set_state(conn, state_key, str(max(p[2] for p in parsed)))

        # Fills first, against orders resting from prior iterations.
        open_orders = store.open_paper_orders(conn, ticker)
        skip_ids = set()
        for order in open_orders:
            if order["id"] in skip_ids:
                continue
            resting = quoter.RestingOrder(order["id"], order["ticker"], order["side"],
                                          order["price_cents"], order["contracts"])
            prints = store.prints_since(conn, ticker, order["placed_ts"])
            newly = fills.print_fill(resting, prints, order["filled_contracts"])
            if newly > 0:
                broker_mod.apply_paper_fill(conn, order, newly, now_ts)
                if order["filled_contracts"] + newly >= order["contracts"]:
                    # One position per market: a completed fill on one side
                    # cancels any resting order on the other side.
                    for sib in open_orders:
                        if sib["side"] != order["side"] and sib["id"] not in skip_ids:
                            store.cancel_paper_order(conn, sib["id"], now_ts)
                            skip_ids.add(sib["id"])

        # Position check: a fill (this iteration or a prior one) means we
        # already hold a position in this market -- paper orders are beliefs,
        # not commitments, so tear down anything still resting and stop.
        if _has_position(conn, ticker):
            for o in store.open_paper_orders(conn, ticker):
                store.cancel_paper_order(conn, o["id"], now_ts)
            return

        # Risk halts gate the MAKER path too, not just the taker fallback
        # (spec: ALL v1 halts -- daily loss, consecutive losses, killswitch --
        # apply unchanged). Without this, decide()'s halt only stopped the
        # fallback, and resting orders kept being placed while halted
        # (observed live 2026-07-13: rest_no placed during daily_loss_halt).
        # Cancel anything resting and stop; log only, no prediction-row spam.
        risk = broker_mod.risk_state_from_db(conn, utc_midnight(now_ts), cfg.killswitch_path)
        if (risk.killswitch
                or risk.daily_loss_cents <= -cfg.max_daily_loss_cents
                or risk.consecutive_losses >= cfg.max_consecutive_losses):
            halt = ("killswitch" if risk.killswitch
                    else "daily_loss_halt"
                    if risk.daily_loss_cents <= -cfg.max_daily_loss_cents
                    else "consec_loss_halt")
            for o in store.open_paper_orders(conn, ticker):
                store.cancel_paper_order(conn, o["id"], now_ts)
            log.info("quote halt: %s -- orders cancelled for %s", halt, ticker)
            return

        # Features at the last completed minute.
        t0 = now_ts // 60 * 60
        closes = store.recent_closes(conn, "coinbase", t0, 61)
        if len(closes) < 61 or closes[-1][0] != t0:
            t0 -= 60
            closes = store.recent_closes(conn, "coinbase", t0, 61)
            if len(closes) < 61 or closes[-1][0] != t0:
                return  # stale; no prediction row spam
        built = _v2_features(deps, market, t0, closes, quote)
        if built is None:
            return
        f2, strike, hour = built
        p_hat = deps.model_v2.predict_p_up(f2)
        baseline = movestats.baseline_prob(deps.stats, hour)  # plain, as in v1 run_cycle
        typical = movestats.typical_move_bps(deps.stats, hour)

        # Taker fallback: only reachable when flat (position check above
        # already returned otherwise), so no separate has_position guard
        # here; `risk` was computed by the halt gate above (halted states
        # already returned, but decide() re-checks harmlessly).
        d = decision_mod.decide(p_hat, quote, cfg, risk)
        if d.action != "skip":
            pid = store.insert_prediction(conn, mark_ts=t0, ticker=ticker, p_up=p_hat,
                baseline_p=baseline, strike=strike, typical_move_bps=typical,
                features_json=json.dumps(f2), model_version=deps.model_v2.version,
                decided=d.action, reason="taker_fallback")
            try:
                deps.broker.execute(d, quote, pid, now_ts)
            except Exception:
                log.exception("taker fallback execute failed for %s", ticker)
            for o in store.open_paper_orders(conn, ticker):
                store.cancel_paper_order(conn, o["id"], now_ts)
            return

        # Maker: reconcile resting orders against the current prediction.
        open_orders = store.open_paper_orders(conn, ticker)
        resting_orders = [quoter.RestingOrder(o["id"], o["ticker"], o["side"],
                                              o["price_cents"], o["contracts"])
                          for o in open_orders]
        acts = quoter.desired_orders(p_hat, quote, resting_orders, False, cfg)
        for act in acts:
            if act.op == "cancel":
                store.cancel_paper_order(conn, act.order_id, now_ts)
            elif act.op == "place":
                pid = store.insert_prediction(conn, mark_ts=t0, ticker=ticker, p_up=p_hat,
                    baseline_p=baseline, strike=strike, typical_move_bps=typical,
                    features_json=json.dumps(f2), model_version=deps.model_v2.version,
                    decided=f"rest_{act.side}", reason="")
                store.insert_paper_order(conn, prediction_id=pid, ticker=ticker,
                    side=act.side, price_cents=act.price_cents,
                    contracts=act.contracts, placed_ts=now_ts)
    except Exception:
        log.exception("quote_iteration error for %s", market.get("ticker"))

async def _collector_loop(deps: Deps):
    import httpx
    from . import prices
    client = httpx.Client(timeout=10.0)
    while True:
        try:
            now = deps.now()
            candles = prices.fetch_coinbase_1m(client, now - 10 * 60, now)
            store.insert_candles(deps.conn, prices.completed_only(candles, now))
        except Exception:
            log.exception("collector error")
        await asyncio.sleep(60)

def process_mark(deps: Deps, mark: int) -> None:
    try:
        last = store.get_state(deps.conn, "last_mark")
        for gap in missed_marks(int(last) if last else None, mark):
            store.insert_gap(deps.conn, gap)
        try:
            run_cycle(deps, mark)
        except Exception:
            log.exception("cycle error at %s", mark)
            _skip(deps, mark, None, "cycle_error")
        store.set_state(deps.conn, "last_mark", str(mark))
    except Exception:
        log.exception("mark processing error at %s", mark)

async def _mark_loop(deps: Deps):
    cfg = deps.cfg
    while True:
        mark = next_mark(deps.now())
        await asyncio.sleep(max(0, mark + cfg.entry_delay_s - deps.now()))
        process_mark(deps, mark)

async def _reconcile_loop(deps: Deps):
    def result_of(ticker):
        try:
            return deps.kc.get_market(ticker).get("result") or None
        except Exception:
            log.exception("reconcile fetch %s", ticker)
            return None
    while True:
        try:
            for tid, pnl in deps.broker.reconcile(result_of):
                log.info("settled trade=%s pnl=%s¢", tid, pnl)
        except Exception:
            log.exception("reconcile error")
        await asyncio.sleep(60)

async def _quote_loop(deps: Deps):
    cfg = deps.cfg
    cached_mark = None
    cached_market = None
    while True:
        try:
            now = deps.now()
            mark = next_mark(now) - 900
            if (cfg.execution == "maker"
                    and mark + cfg.quote_window_start_s <= now <= mark + cfg.quote_window_end_s):
                if mark != cached_mark:
                    cached_mark = mark
                    markets = deps.kc.get_markets(series_ticker=cfg.series_ticker,
                                                  status="open")["markets"]
                    cached_market = find_active_market(markets, mark + 900)
                if cached_market is not None:
                    quote_iteration(deps, cached_market, now)
        except Exception:
            log.exception("quote loop error")
        await asyncio.sleep(cfg.quote_loop_seconds)

def run_daemon(cfg) -> None:
    import httpx
    from . import model as model_mod, prices
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    conn = store.connect(cfg.db_path)
    kc = kalshi.from_config(cfg)
    m = model_mod.load(cfg.models_dir)
    stats = movestats.load_stats(f"{cfg.models_dir}/move_stats.json")
    model_v2 = model_mod.load(cfg.models_v2_dir) if cfg.execution == "maker" else None
    if cfg.mode == "live":
        if not cfg.gate_passed:  # survives python -O, unlike assert
            raise RuntimeError("live mode requires gate_passed")
        br = broker_mod.LiveBroker(conn, kc)
    else:
        br = broker_mod.PaperBroker(conn)
    kraken_client = httpx.Client(timeout=10.0)
    # Startup hygiene: paper orders are beliefs, not commitments -- any still
    # marked open from a prior run reflect stale predictions, not live intent.
    conn.execute("UPDATE paper_orders SET status='cancelled', closed_ts=? WHERE status='open'",
                 (int(time.time()),))
    conn.commit()
    deps = Deps(conn=conn, cfg=cfg, kc=kc, model=m, stats=stats, broker=br,
                kraken_close=lambda: prices.fetch_kraken_last_close(kraken_client),
                now=lambda: int(time.time()), model_v2=model_v2)
    log.info("btc-edge daemon starting: mode=%s model=%s", cfg.mode, m.version)

    async def main():
        loops = [_collector_loop(deps), _mark_loop(deps), _reconcile_loop(deps)]
        if cfg.execution == "maker":
            loops.append(_quote_loop(deps))
        await asyncio.gather(*loops)
    asyncio.run(main())
