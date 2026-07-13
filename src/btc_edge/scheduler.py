import asyncio
import dataclasses
import datetime as dt
import json
import logging
import time
from typing import Callable
from . import broker as broker_mod
from . import decision as decision_mod
from . import features, movestats, store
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

def _skip(deps, mark_ts, ticker, reason, p_up=None, baseline=None):
    store.insert_prediction(deps.conn, mark_ts=mark_ts, ticker=ticker or "",
        p_up=p_up or 0.0, baseline_p=baseline or 0.0, strike=0.0,
        typical_move_bps=0.0, features_json="{}",
        model_version=deps.model.version, decided="skip", reason=reason)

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
    pid = store.insert_prediction(deps.conn, mark_ts=mark_ts, ticker=ticker,
        p_up=p_up, baseline_p=baseline, strike=float(strike),
        typical_move_bps=typical, features_json=json.dumps(feats),
        model_version=deps.model.version, decided=d.action, reason=d.reason)
    log.info("mark=%s p_up=%.3f baseline=%.3f strike=%s typical=%.1fbps -> %s %s",
             mark_ts, p_up, baseline, strike, typical, d.action, d.reason)
    if d.action != "skip":
        try:
            deps.broker.execute(d, quote, pid, deps.now())
        except Exception:
            log.exception("broker execute failed at %s", mark_ts)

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

def run_daemon(cfg) -> None:
    import httpx
    from . import kalshi, model as model_mod, prices
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    conn = store.connect(cfg.db_path)
    kc = kalshi.from_config(cfg)
    m = model_mod.load(cfg.models_dir)
    stats = movestats.load_stats(f"{cfg.models_dir}/move_stats.json")
    if cfg.mode == "live":
        if not cfg.gate_passed:  # survives python -O, unlike assert
            raise RuntimeError("live mode requires gate_passed")
        br = broker_mod.LiveBroker(conn, kc)
    else:
        br = broker_mod.PaperBroker(conn)
    kraken_client = httpx.Client(timeout=10.0)
    deps = Deps(conn=conn, cfg=cfg, kc=kc, model=m, stats=stats, broker=br,
                kraken_close=lambda: prices.fetch_kraken_last_close(kraken_client),
                now=lambda: int(time.time()))
    log.info("btc-edge daemon starting: mode=%s model=%s", cfg.mode, m.version)

    async def main():
        await asyncio.gather(_collector_loop(deps), _mark_loop(deps),
                             _reconcile_loop(deps))
    asyncio.run(main())
