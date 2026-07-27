import asyncio
import dataclasses
import datetime as dt
import json
import logging
import math
import time
from typing import Callable
from . import broker as broker_mod
from . import config as config_mod
from . import decision as decision_mod
from . import features, fills, kalshi, movestats, notify, ops, quoter, store, toxicity
from . import flow as flow_mod
from .backfill import to_epoch
from .live_engine import LiveOrderEngine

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
    engine: object = None
    challengers: list = dataclasses.field(default_factory=list)
    challenger_models: dict = dataclasses.field(default_factory=dict)

def _skip(deps, mark_ts, ticker, reason, p_up=None, baseline=None):
    store.insert_prediction(deps.conn, mark_ts=mark_ts, ticker=ticker or "",
        p_up=p_up or 0.0, baseline_p=baseline or 0.0, strike=0.0,
        typical_move_bps=0.0, features_json="{}",
        model_version=deps.model.version, decided="skip", reason=reason)

def _has_position(conn, ticker: str, mode: str | None = None) -> bool:
    if mode is not None:
        return conn.execute("SELECT 1 FROM trades WHERE ticker=? AND mode=? LIMIT 1",
                            (ticker, mode)).fetchone() is not None
    return conn.execute("SELECT 1 FROM trades WHERE ticker=? LIMIT 1", (ticker,)).fetchone() is not None

def run_cycle(deps: Deps, mark_ts: int) -> None:
    cfg = deps.cfg
    closes = store.recent_closes(deps.conn, "coinbase", mark_ts, 61)
    if len(closes) < 61:
        return _skip(deps, mark_ts, None, "stale_data")
    if closes[-1][0] < mark_ts - 120:
        return _skip(deps, mark_ts, None, "stale_data")
    kts, kclose = deps.kraken_close()
    if kclose > 0:
        try:  # retention: the cross-check read was fetched-and-dropped before
            store.insert_spot_price(deps.conn, "kraken", kts, kclose)
        except Exception:
            log.exception("kraken spot persist failed")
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
    # Paper: risk caps freeze the money book only; the model record continues
    # off-book (see quote_iteration's gate for the full rationale). Live keeps
    # full halt semantics; the operator killswitch halts in every mode.
    money_halted = (cfg.mode != "live"
                    and (risk.daily_loss_cents <= -cfg.max_daily_loss_cents
                         or risk.consecutive_losses >= cfg.max_consecutive_losses))
    d = decision_mod.decide(p_up, quote, cfg,
                            decision_mod.RiskState(killswitch=risk.killswitch)
                            if money_halted else risk)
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
            deps.broker.execute(d, quote, pid, deps.now(),
                                on_book=0 if money_halted else 1)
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
    # Flow features (trade_prints-derived) are only computed when model_v2
    # actually consumes at least one -- keeps the incumbent (non-flow)
    # model's live path byte-identical: no flow.py touched, no extra SQL,
    # gate check short-circuits before any flow query runs. Mirrors
    # replay_v2.run_maker_replay's needs_flow gate (same rationale, live
    # path instead of replay).
    m = getattr(deps, "model_v2", None)
    if m is not None and any(n in m.feature_names for n in flow_mod.FLOW_FEATURE_NAMES):
        open_ts = to_epoch(market["close_time"]) - 900
        f2.update(flow_mod.flow_features(deps.conn, deps.cfg.series_ticker,
                                         market["ticker"], open_ts, t0,
                                         f2["market_mid"]))
    return f2, float(strike), hour

def _poll_prints(deps: Deps, ticker: str, mark_ts: int) -> None:
    """Poll trade prints since our last checkpoint (defaulting to the
    market's open) so fills.print_fill has fresh data to work with."""
    conn = deps.conn
    state_key = f"prints_ts:{ticker}"
    last = store.get_state(conn, state_key)
    last = int(last) if last is not None else mark_ts
    out = deps.kc.get_trades(ticker, min_ts=last)
    parsed = [kalshi.parse_print(t) for t in out.get("trades", [])]
    if parsed:
        store.insert_trade_prints(conn, parsed)
        store.set_state(conn, state_key, str(max(p[2] for p in parsed)))

def _process_fills(deps: Deps, ticker: str, now_ts: int) -> None:
    """Apply fills against orders resting for `ticker`, from prints already
    polled into `trade_prints` (by `_poll_prints`, called by the caller).

    Any newly-filled quantity -- partial or complete -- cancels the resting
    order on the opposite side: one position per market, so once either
    side starts filling the other side must stop being live. (FIX 4: the
    sibling cancel previously only fired on a COMPLETE fill, so a partial
    fill left the opposite side's order open within the same iteration --
    risking two opposing positions if it also filled before the next
    position-teardown check.)
    """
    conn = deps.conn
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
            # One position per market: ANY fill on one side -- partial or
            # complete -- cancels the resting order on the other side.
            for sib in open_orders:
                if sib["side"] != order["side"] and sib["id"] not in skip_ids:
                    store.cancel_paper_order(conn, sib["id"], now_ts)
                    skip_ids.add(sib["id"])

def _cleanup_window_end(deps: Deps, market: dict, now_ts: int) -> None:
    """End-of-quote-window cleanup for orders still resting on `market`.

    Orders resting past `quote_window_end_s` were previously orphaned:
    `_quote_tick` only calls `quote_iteration` inside the window, and `mark`
    doesn't roll to the next interval until `now` crosses `mark+900`, so
    minutes 13-15 of every interval had no polling at all -- any still-open
    order stayed open until the daemon restarted (or, for live, until the
    NEXT startup sweep -- real orders stayed live-resting the whole gap).

    Live mode: poll real fills once more, then cancel every real order for
    this ticker -- mirrors the paper cancel path below, via the engine.
    Paper mode: poll prints once more (a fill can land in the final
    seconds), process it, then cancel whatever's left -- there's no more
    window left to fill it in.
    """
    conn = deps.conn
    cfg = deps.cfg
    ticker = market["ticker"]
    if cfg.mode == "live":
        deps.engine.poll_fills(ticker, now_ts)
        deps.engine.cancel_all(ticker=ticker, now_ts=now_ts)
        # Any order STILL working after the final cancel sweep is stuck: the
        # market is past its quote window and nothing else will touch it
        # until the next startup sweep (ops canary critical, spec 2026-07-16).
        for row in store.open_live_orders(conn, ticker, cfg.env):
            ops.record(conn, cfg.env, "stuck_order", ticker,
                       f"live_id={row['id']} kalshi_order_id="
                       f"{row['kalshi_order_id']} still working after "
                       f"window-end cancel sweep", now=now_ts)
        return
    if not store.open_paper_orders(conn, ticker):
        return
    mark_ts = to_epoch(market["close_time"]) - cfg.horizon_minutes * 60
    _poll_prints(deps, ticker, mark_ts)
    _process_fills(deps, ticker, now_ts)
    remaining = store.open_paper_orders(conn, ticker)
    for o in remaining:
        store.cancel_paper_order(conn, o["id"], now_ts)
    if remaining:
        log.info("window end: %d orders cancelled", len(remaining))

def _run_challengers(deps, market, now_ts, *, window_end: bool) -> None:
    """Additive, hardened challenger step. Computes shared features + one
    prediction per distinct enabled model bundle, then drives each book. Never
    raises; a per-book failure is isolated by a SAVEPOINT so siblings and the
    incumbent are unaffected. All writes for the tick commit once at the end."""
    from . import challengers as C
    active = [c for c in deps.challengers if c.enabled]
    if not active:
        return
    conn = deps.conn
    cfg = deps.cfg
    try:
        if window_end:
            prints = store.prints_since(conn, market["ticker"],
                                        to_epoch(market["close_time"]) - cfg.horizon_minutes * 60)
            for c in active:
                book = C.ChallengerBook(conn, c.name)
                conn.execute("SAVEPOINT chal")
                try:
                    C.cleanup_book_window_end(book, market=market, prints=list(prints), now_ts=now_ts)
                    conn.execute("RELEASE chal")
                except Exception:
                    conn.execute("ROLLBACK TO chal"); conn.execute("RELEASE chal")
                    log.exception("challenger cleanup failed: %s", c.name)
            conn.commit()
            return
        # in-window: shared inputs computed ONCE
        t0 = now_ts // 60 * 60
        closes = store.recent_closes(conn, "coinbase", t0, 61)
        if len(closes) < 61 or closes[-1][0] != t0:
            t0 -= 60
            closes = store.recent_closes(conn, "coinbase", t0, 61)
            if len(closes) < 61 or closes[-1][0] != t0:
                return
        # Use the SAME quote the incumbent just fetched + inserted this tick --
        # read it from the quotes table rather than calling kc.get_quote again
        # (a second API call would re-fire the client's book_sink / health_hook,
        # double-writing orderbook_snaps + api_health -- shared incumbent tables).
        qrow = conn.execute(
            "SELECT * FROM quotes WHERE ticker=? ORDER BY ts DESC LIMIT 1",
            (market["ticker"],)).fetchone()
        if qrow is None:
            return
        quote = store.Quote(qrow["ticker"], qrow["ts"], qrow["yes_bid"], qrow["yes_ask"],
                            qrow["no_bid"], qrow["no_ask"], qrow["yes_bid_qty"], qrow["no_bid_qty"])
        built = _v2_features(deps, market, t0, closes, quote)
        if built is None:
            return
        f2, strike, hour = built
        baseline = movestats.baseline_prob(deps.stats, hour)
        typical = movestats.typical_move_bps(deps.stats, hour)
        mark_ts = to_epoch(market["close_time"]) - cfg.horizon_minutes * 60
        prints = list(store.prints_since(conn, market["ticker"], mark_ts))
        # predict once per distinct bundle; a bundle whose model raises is
        # skipped (its books don't trade this tick) without taking down siblings.
        p_by_dir, ver_by_dir = {}, {}
        for c in active:
            if c.models_dir in p_by_dir:
                continue
            try:
                m = deps.challenger_models[c.models_dir]
                p_by_dir[c.models_dir] = m.predict_p_up(f2)
                ver_by_dir[c.models_dir] = m.version
            except Exception:
                log.exception("challenger predict failed for bundle %s", c.models_dir)
        # Toxicity signal: one shared lookup per market tick, computed only
        # when some active book has a pull knob enabled (default-off books
        # cost nothing; toxic_sides() is a no-op for them regardless).
        tox_raw = None
        if any(c.cfg.toxicity_pull_drift > 0 or c.cfg.toxicity_pull_mom_bps > 0
               for c in active):
            tox_raw = toxicity.raw_signals(conn, market["ticker"], now_ts,
                                           f2["market_mid"], f2["ret_1m"])
        for c in active:
            if c.models_dir not in p_by_dir:
                continue  # this bundle's prediction failed; skip its books
            book = C.ChallengerBook(conn, c.name)
            conn.execute("SAVEPOINT chal")
            try:
                C.run_maker_book(book, p_up=p_by_dir[c.models_dir], feats=f2,
                    strike=strike, baseline=baseline, typical=typical,
                    model_version=ver_by_dir[c.models_dir], cfg=c.cfg, market=market,
                    mark_ts=mark_ts, t0=t0, quote=quote, prints=prints, now_ts=now_ts,
                    killswitch_path=cfg.killswitch_path, tox_raw=tox_raw)
                conn.execute("RELEASE chal")
            except Exception:
                conn.execute("ROLLBACK TO chal"); conn.execute("RELEASE chal")
                log.exception("challenger tick failed: %s", c.name)
        conn.commit()
    except Exception:
        log.exception("challenger step failed for %s", market.get("ticker"))

def quote_iteration(deps: Deps, market: dict, now_ts: int) -> None:
    """One maker-loop body: poll fills, apply risk halts, then (if still
    flat) predict and either take the taker fallback or maintain resting
    orders.

    LIVE MATRIX (cfg.mode == "live"): fills come only from
    `deps.engine.poll_fills` (the paper trade-print matcher is never used
    for live); killswitch hard-stops (real cancel-all + return, matching
    paper's any-env killswitch semantics); a money-book breach (daily loss /
    consecutive losses, live-only ledger) cancels every real order for this
    ticker and stops REAL placement, but the tick still falls through and
    continues exactly like a paper daemon would -- off-book (on_book=0) --
    so the model record never stops; the one-position check reads live
    trades only; the taker fallback NEVER executes (live is maker/resting
    only -- config.py rejects live+taker outright) -- a taker-worthy edge
    is recorded (reason="live_taker_suppressed") and falls through to the
    maker section below rather than returning; normal resting-order
    placement diffs against `engine.open_as_resting` and applies via
    `engine.apply`, with each side's desired size capped to 25% of that
    side's displayed bid depth BEFORE the diff (via `desired_orders`'s
    `size_cap_fn`, floor 1 contract; an empty side caps to 0, dropping the
    place -- never be the only liquidity resting at $100 scale, and never
    churn cancel+place against an already-correctly-capped resting order).
    Paper mode (cfg.mode != "live") is completely unchanged from before
    this branching was added.

    Synchronous, never raises (same hardening pattern as process_mark): the
    whole body runs under a single try/except so a bad tick can't kill the
    daemon's event loop.
    """
    try:
        cfg = deps.cfg
        conn = deps.conn
        ticker = market["ticker"]
        mark_ts = to_epoch(market["close_time"]) - cfg.horizon_minutes * 60
        live = cfg.mode == "live"

        # Register the ACTIVE market (backfill only writes settled ones);
        # the signal endpoint's interval check needs this row. Never touch
        # an existing row -- settlement/backfill owns updates.
        if conn.execute("SELECT 1 FROM kalshi_markets WHERE ticker=?",
                        (ticker,)).fetchone() is None:
            store.upsert_kalshi_market(
                conn, ticker=ticker, series=cfg.series_ticker, open_ts=mark_ts,
                close_ts=mark_ts + cfg.horizon_minutes * 60,
                strike=market.get("floor_strike"), result=None,
                raw_json=json.dumps({k: v for k, v in market.items()
                                     if isinstance(v, (str, int, float, bool))}))

        quote = deps.kc.get_quote(ticker)
        store.insert_quote(conn, quote)

        if live:
            # Real fills only -- the paper trade-print matcher has nothing to
            # do with real money. Real fills are always on-book (on_book=1):
            # money that actually moved counts, regardless of this tick's
            # halt status (a halt cancels FUTURE placement, not a fill that
            # already landed).
            filled_trade_ids = deps.engine.poll_fills(ticker, now_ts, on_book=1)
            if filled_trade_ids:
                notify.notify(f"[{cfg.env}/live] fill recorded",
                              f"{ticker}: {len(filled_trade_ids)} fill(s)")
        else:
            _poll_prints(deps, ticker, mark_ts)
            _process_fills(deps, ticker, now_ts)

        # NOTE: the position check happens AFTER feature/model computation
        # below -- positions gate ORDERS, not evaluation. Every tick records
        # the model's current view so the model record is a continuous p-hat
        # stream and the signal page never goes stale mid-interval.

        # Risk caps halt the MONEY BOOK, not the daemon. The daemon's job in
        # paper mode is to test the model under load non-stop; what a live
        # account would halt is the flow of money. So: the operator
        # killswitch hard-stops in every mode. A daily-loss/consec-loss
        # breach freezes the on-book ledger exactly where a live account
        # would have frozen (Track B stays live-faithful) while
        # quoting/filling/settling continues OFF-BOOK for the model record
        # -- in LIVE mode that means real orders get cancelled and real
        # placement stops, but (unlike killswitch) the tick does NOT return:
        # it falls through and keeps testing the model as a paper daemon
        # would, off-book.
        risk = broker_mod.risk_state_from_db(conn, utc_midnight(now_ts), cfg.killswitch_path,
                                             mode="live" if live else "paper")
        money_halted = (risk.daily_loss_cents <= -cfg.max_daily_loss_cents
                        or risk.consecutive_losses >= cfg.max_consecutive_losses)
        if risk.killswitch:
            if live:
                deps.engine.cancel_all(ticker, now_ts=now_ts)
            else:
                for o in store.open_paper_orders(conn, ticker):
                    store.cancel_paper_order(conn, o["id"], now_ts)
            log.info("quote halt: killswitch -- orders cancelled for %s", ticker)
            return
        notify_key = f"live_money_halt_notified:{ticker}"
        if money_halted:
            if live:
                deps.engine.cancel_all(ticker, now_ts=now_ts)
                if store.get_state(conn, notify_key) is None:
                    halt = ("daily_loss_halt"
                            if risk.daily_loss_cents <= -cfg.max_daily_loss_cents
                            else "consec_loss_halt")
                    log.error("LIVE MONEY HALT: %s -- real orders cancelled for %s, "
                             "continuing paper off-book", halt, ticker)
                    notify.notify(f"[{cfg.env}/live] MONEY HALT: {halt}",
                                 f"{ticker}: real orders cancelled, continuing paper off-book")
                    store.set_state(conn, notify_key, "1")
            # Open on-book orders flip off-book: the money ledger treats them
            # as cancelled (live would have cancelled them); they keep working
            # for the model record. Idempotent across iterations.
            store.mark_open_orders_off_book(conn, ticker)
        elif live and store.get_state(conn, notify_key) is not None:
            # Halt cleared: reset the notify-once latch so a future halt
            # notifies again instead of staying silent forever.
            conn.execute("DELETE FROM state WHERE key=?", (notify_key,))
            conn.commit()
        on_book = 0 if money_halted else 1
        # Real (engine-backed) execution only fires in live mode while NOT
        # halted -- a live halt continues on the paper mechanism below, on
        # exactly the same on_book=0 footing a plain paper halt would use.
        use_engine = live and not money_halted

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

        def record_view(reason: str) -> int:
            return store.insert_prediction(conn, mark_ts=t0, ticker=ticker,
                p_up=p_hat, baseline_p=baseline, strike=strike,
                typical_move_bps=typical, features_json=json.dumps(f2),
                model_version=deps.model_v2.version, decided="skip", reason=reason)

        # Position check: a fill (this iteration or a prior one) means we
        # already hold a position in this market -- paper orders are beliefs,
        # not commitments, so tear down anything still resting. Evaluation
        # continues: record the view, place nothing. In live mode this reads
        # LIVE trades only (mode="live") -- the one-position rule is about
        # real exposure, and a stray off-book paper continuation trade for
        # the same ticker must not gate real quoting.
        if _has_position(conn, ticker, mode="live" if live else None):
            if live:
                deps.engine.cancel_all(ticker, now_ts=now_ts)
            for o in store.open_paper_orders(conn, ticker):
                store.cancel_paper_order(conn, o["id"], now_ts)
            record_view("position_held")
            return

        # quote_start_minute gate: before the configured interval minute,
        # record the view but place no money (taker OR maker) -- mirrors
        # replay_v2's action gate. t0 - mark_ts is the completed-minute
        # index, the same m the replay walk uses.
        if (t0 - mark_ts) // 60 < cfg.quote_start_minute:
            record_view("pre_quote_start")
            return

        # Taker fallback: only reachable when flat (position check above
        # already returned otherwise). When the money book is halted,
        # decide() gets a neutral RiskState so the model record continues;
        # the resulting trade lands off-book. Killswitch already returned
        # above, so neutralizing here is safe.
        d = decision_mod.decide(p_hat, quote, cfg,
                                decision_mod.RiskState() if money_halted else risk)
        if d.action != "skip":
            if live:
                # Live is maker/resting-only (config.py rejects live+taker
                # outright -- see load_config). The old code called
                # deps.broker.execute here, which in live mode is a real
                # LiveBroker: it POSTs a real GTC order AND immediately
                # inserts a trades row at our price assuming a full instant
                # fill -- no live_orders row, no confirmed real fill, and
                # uncancellable by halt/killswitch (CRITICAL bug: fabricated
                # fills). Suppress execution entirely, record that the
                # taker-worthy edge existed, and fall through to the maker
                # section below -- a resting order at the maker price for
                # this p_hat still gets placed/maintained there.
                record_view("live_taker_suppressed")
            else:
                pid = store.insert_prediction(conn, mark_ts=t0, ticker=ticker, p_up=p_hat,
                    baseline_p=baseline, strike=strike, typical_move_bps=typical,
                    features_json=json.dumps(f2), model_version=deps.model_v2.version,
                    decided=d.action, reason="taker_fallback")
                try:
                    deps.broker.execute(d, quote, pid, now_ts, on_book=on_book)
                except Exception:
                    log.exception("taker fallback execute failed for %s", ticker)
                for o in store.open_paper_orders(conn, ticker):
                    store.cancel_paper_order(conn, o["id"], now_ts)
                return

        # Maker: reconcile resting orders against the current prediction.
        # Real execution (use_engine) diffs against the live engine's own
        # resting-order view; paper mode (or a live halt continuing as
        # paper) diffs against paper_orders exactly as before.
        if use_engine:
            open_orders = deps.engine.open_as_resting(ticker)
        else:
            open_orders = [quoter.RestingOrder(o["id"], o["ticker"], o["side"],
                                               o["price_cents"], o["contracts"])
                          for o in store.open_paper_orders(conn, ticker)]
        # Depth cap (live only): never be the majority of displayed liquidity
        # on a side at $100 scale. Cap each side's size to 25% of its
        # displayed bid size (floor 1 contract; zero displayed depth caps to
        # 0, dropping the place -- never be the ONLY liquidity resting
        # there). Applied INSIDE desired_orders (size_cap_fn), before the
        # existing-order diff, so a resting order already at the capped
        # size/price is a no-op instead of churning (cancel+place) every
        # tick against an uncapped recomputation, which loses queue priority
        # on a thin book.
        def _depth_cap(side: str) -> int:
            bid_qty = quote.yes_bid_qty if side == "yes" else quote.no_bid_qty
            return (max(1, int(cfg.maker_depth_cap_fraction * bid_qty))
                    if bid_qty > 0 else 0)

        use_cap = use_engine and cfg.maker_depth_cap_fraction > 0
        acts = quoter.desired_orders(p_hat, quote, open_orders, False, cfg,
                                     size_cap_fn=_depth_cap if use_cap else None)
        # Toxicity pull (default-off knobs -> tox_raw stays None -> no-op).
        inc_tox_raw = None
        if cfg.toxicity_pull_drift > 0 or cfg.toxicity_pull_mom_bps > 0:
            inc_tox_raw = toxicity.raw_signals(conn, ticker, now_ts,
                                               f2["market_mid"], f2["ret_1m"])
        acts, tox_suppressed, tox_cancelled = toxicity.filter_acts(
            acts, open_orders, toxicity.toxic_sides(inc_tox_raw, cfg))

        if use_engine:
            placed = any(a.op == "place" for a in acts)

            def _pid_for_place(act) -> int:
                return store.insert_prediction(conn, mark_ts=t0, ticker=ticker, p_up=p_hat,
                    baseline_p=baseline, strike=strike, typical_move_bps=typical,
                    features_json=json.dumps(f2), model_version=deps.model_v2.version,
                    decided=f"rest_{act.side}", reason="")

            deps.engine.apply(acts, ticker, _pid_for_place, now_ts)
            if placed:
                desc = ", ".join(f"{a.side} {a.contracts}@{a.price_cents}c"
                                 for a in acts if a.op == "place")
                notify.notify(f"[{cfg.env}/live] order placed", f"{ticker}: {desc}")
            else:
                record_view("toxicity_pull" if (tox_cancelled or tox_suppressed)
                            else ("resting" if deps.engine.open_as_resting(ticker)
                                  else "no_edge"))
        else:
            placed = False
            for act in acts:
                if act.op == "cancel":
                    store.cancel_paper_order(conn, act.order_id, now_ts)
                elif act.op == "place":
                    placed = True
                    pid = store.insert_prediction(conn, mark_ts=t0, ticker=ticker, p_up=p_hat,
                        baseline_p=baseline, strike=strike, typical_move_bps=typical,
                        features_json=json.dumps(f2), model_version=deps.model_v2.version,
                        decided=f"rest_{act.side}", reason="")
                    store.insert_paper_order(conn, prediction_id=pid, ticker=ticker,
                        side=act.side, price_cents=act.price_cents,
                        contracts=act.contracts, placed_ts=now_ts, on_book=on_book)
            if not placed:
                # Heartbeat: no order churn this tick, but the view is recorded --
                # "resting" when orders are working, "no_edge" when nothing is.
                # A toxicity pull is a decision event and takes precedence.
                record_view("toxicity_pull" if (tox_cancelled or tox_suppressed)
                            else ("resting" if store.open_paper_orders(conn, ticker)
                                  else "no_edge"))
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

def _reconcile_tick(deps: Deps) -> None:
    """One `_reconcile_loop` iteration, factored out for unit testing (same
    pattern as `_quote_tick`/`_quote_loop`: an async `while True` loop can't
    be driven a step at a time otherwise).

    Settles paper/live trades via the broker's result-lookup reconcile
    (unchanged), then -- live mode only -- drives the live engine's own
    reconcile/age-out-phantom-orders pass for every ticker with an open
    local live order. Before this, `engine.reconcile` and
    `age_out_phantom_orders` ran ONLY inside `live_startup_sweep`: a
    long-lived daemon that never restarts never reconciled again, so a
    mid-run ack-loss was unhealable and phantom/orphaned orders could
    persist for the daemon's whole uptime. Each half is independently
    exception-hardened (mirrors `process_mark`/`quote_iteration`'s pattern):
    a bad pass here -- broker reconcile OR the live engine pass, or a single
    ticker within it -- never kills the 60s loop.
    """
    # Memoized per ticker for this tick only -- settle_challenger_trades calls
    # result_of once per OPEN challenger_trade row, so a ticker held by the
    # incumbent plus N challengers previously fired a real /markets/{ticker}
    # API call once for the incumbent's reconcile PLUS once per challenger
    # trade on that ticker (double-counting api_health, adding live API load
    # that scales with challenger count). The cache is local to this tick, so
    # the next tick re-fetches -- correct, since settlement state changes
    # over time.
    _result_cache: dict = {}
    def result_of(ticker):
        if ticker in _result_cache:
            return _result_cache[ticker]
        try:
            result = deps.kc.get_market(ticker).get("result") or None
        except Exception:
            log.exception("reconcile fetch %s", ticker)
            _result_cache[ticker] = None
            return None
        # Persist the observed settlement (previously fetched for trade
        # settling and dropped -- the live DB's kalshi_markets stayed
        # result-less until a manual backfill-kalshi run).
        if result in ("yes", "no"):
            try:
                store.set_market_result(deps.conn, ticker, result)
            except Exception:
                log.exception("persist result failed for %s", ticker)
        _result_cache[ticker] = result
        return result
    try:
        for tid, pnl in deps.broker.reconcile(result_of):
            log.info("settled trade=%s pnl=%s¢", tid, pnl)
    except Exception:
        log.exception("reconcile error")

    try:
        from . import challengers as C
        for model_id, tid, pnl in C.settle_challenger_trades(deps.conn, result_of):
            log.info("settled challenger %s trade=%s pnl=%s¢", model_id, tid, pnl)
    except Exception:
        log.exception("challenger settlement failed")

    if deps.cfg.mode == "live" and deps.engine is not None:
        # Hourly balance snapshot (retention: was read once at startup and
        # never again). PK(env, hour) makes re-runs within the hour no-ops.
        try:
            hour = deps.now() // 3600 * 3600
            if store.get_state(deps.conn, f"bal_snap:{hour}") is None:
                store.insert_balance_snap(deps.conn, deps.cfg.env, hour,
                                          deps.kc.get_balance())
                store.set_state(deps.conn, f"bal_snap:{hour}", "1")
        except Exception:
            log.exception("balance snapshot failed")
        try:
            now = deps.now()
            tickers = {row["ticker"]
                      for row in store.open_live_orders(deps.conn, env=deps.cfg.env)}
            for ticker in tickers:
                try:
                    deps.engine.reconcile(ticker, now)
                    deps.engine.age_out_phantom_orders(ticker, now)
                except Exception:
                    log.exception("live reconcile/age-out failed for %s", ticker)
        except Exception:
            log.exception("live reconcile pass error")

async def _reconcile_loop(deps: Deps):
    while True:
        _reconcile_tick(deps)
        await asyncio.sleep(60)

@dataclasses.dataclass
class _QuoteLoopState:
    cached_mark: int | None = None
    cached_market: dict | None = None

def _quote_tick(deps: Deps, state: _QuoteLoopState, now_ts: int) -> None:
    """One `_quote_loop` iteration, factored out for unit testing (an async
    `while True` loop can't be driven a step at a time otherwise).

    FIX 2: `cached_mark`/`cached_market` are only set TOGETHER, once the
    market lookup actually finds a market -- previously `cached_mark` was
    set unconditionally BEFORE the lookup, so a not-yet-listed market got
    cached as None for the market's entire interval and was never retried.
    Here, while `state.cached_mark != mark` the lookup re-runs every tick
    until it succeeds.
    """
    cfg = deps.cfg
    if cfg.execution != "maker":
        return
    mark = next_mark(now_ts) - 900
    if mark != state.cached_mark:
        markets = deps.kc.get_markets(series_ticker=cfg.series_ticker,
                                      status="open")["markets"]
        market = find_active_market(markets, mark + 900)
        if market is not None:
            state.cached_mark = mark
            state.cached_market = market
    have_current_market = state.cached_mark == mark and state.cached_market is not None
    if mark + cfg.quote_window_start_s <= now_ts <= mark + cfg.quote_window_end_s:
        if have_current_market:
            quote_iteration(deps, state.cached_market, now_ts)
            _run_challengers(deps, state.cached_market, now_ts, window_end=False)
    elif now_ts > mark + cfg.quote_window_end_s and state.cached_market is not None:
        # FIX 3: minutes 13-15 (past quote_window_end_s, before the next
        # interval's mark) previously had no polling at all -- resting
        # orders from this interval were orphaned until daemon restart.
        _cleanup_window_end(deps, state.cached_market, now_ts)
        _run_challengers(deps, state.cached_market, now_ts, window_end=True)

async def _quote_loop(deps: Deps):
    cfg = deps.cfg
    state = _QuoteLoopState()
    while True:
        try:
            _quote_tick(deps, state, deps.now())
        except Exception:
            log.exception("quote loop error")
        await asyncio.sleep(cfg.quote_loop_seconds)

def _live_gate_ok(cfg) -> bool:
    """Live-mode runtime gate: PROD live trading requires the F5 statistical
    gate to have passed first (real money). DEMO live (paper-money
    rehearsal against the real Kalshi API) carries no such requirement --
    a demo live daemon must be able to start without a gate pass. Paper
    mode is never gated here at all. Mirrors config.load_config's
    env-aware gate check (see config.py) so the two can't drift apart."""
    return not (cfg.mode == "live" and cfg.env == "prod" and not cfg.gate_passed)

def _balance_guard_ok(cfg, kc) -> bool:
    """Live-mode startup balance guard: config-drift protection. If the real
    API balance has fallen materially (>20%) below the configured
    `bankroll_cents`, sizing math (Kelly, bankroll caps) would be computed
    against a bankroll the account no longer actually has -- refuse to
    start rather than risk oversized live orders. Checked for both envs
    (demo and prod); there's no reason to skip it for demo."""
    return kc.get_balance() >= 0.8 * cfg.bankroll_cents

def live_startup_sweep(engine, conn, now_ts: int) -> None:
    """Startup crash-safety sweep for live mode: a daemon restart must leave
    no order resting unaccounted for. For every ticker with an open local
    row (this engine's env): reconcile against the API -- adopts orders
    whose create_order ack was lost but landed, flags genuinely lost ones,
    cancels be-% orphans the API knows about that we don't -- then
    phantom-ages-out any NULL-order-id row reconcile's resting-only
    snapshot couldn't reach (e.g. it already filled/cancelled before we
    ever saw it resting). Finally cancel-all: nothing should survive a
    restart still working, ours or orphaned.
    """
    tickers = {row["ticker"] for row in store.open_live_orders(conn, env=engine.cfg.env)}
    for ticker in tickers:
        engine.reconcile(ticker, now_ts)
        engine.age_out_phantom_orders(ticker, now_ts)
        # Notify hook: engine.reconcile/age_out_phantom_orders close a row
        # 'lost' (and log.error it) internally with closed_ts=now_ts -- this
        # sweep is the only caller of either, always with a single shared
        # now_ts per ticker, so a status='lost' row stamped with exactly this
        # now_ts was flagged by THIS pass. live_startup_sweep is itself only
        # ever invoked from run_daemon's `if cfg.mode == "live":` block, so
        # no extra mode check is needed here.
        for row in conn.execute(
                "SELECT id, kalshi_order_id FROM live_orders "
                "WHERE ticker=? AND env=? AND status='lost' AND closed_ts=?",
                (ticker, engine.cfg.env, now_ts)).fetchall():
            notify.notify(f"[{engine.cfg.env}/live] order lost",
                          f"{ticker}: live_id={row['id']} "
                          f"kalshi_order_id={row['kalshi_order_id']}")
    engine.cancel_all(now_ts=now_ts)

def run_daemon(cfg) -> None:
    import httpx
    import signal
    from . import model as model_mod, prices
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")
    conn = store.connect(cfg.db_path)
    kc = kalshi.from_config(cfg)
    # Fold every outbound Kalshi call into the api_health hourly buckets
    # (health page). Both modes: the paper daemon's calls matter just as
    # much for spotting API degradation as the demo/live daemon's.
    kc.health_hook = (lambda endpoint, status, ms:
                      store.record_api_call(conn, cfg.env, endpoint, status, ms))
    # Data-retention pass (2026-07-16): persist the full order book we
    # already fetch on every quote tick, instead of keeping only the top.
    kc.book_sink = (lambda ticker, ts, yes, no: store.insert_orderbook_snap(
        conn, ticker, ts, json.dumps(yes), json.dumps(no)))
    m = model_mod.load(cfg.models_dir)
    stats = movestats.load_stats(f"{cfg.models_dir}/move_stats.json")
    model_v2 = model_mod.load(cfg.models_v2_dir) if cfg.execution == "maker" else None
    from . import challengers as C
    challenger_list = C.load_challengers("challengers.toml", cfg)
    challenger_models: dict = {}
    for c in challenger_list:
        if c.models_dir not in challenger_models:
            challenger_models[c.models_dir] = model_mod.load(c.models_dir)
    if challenger_list:
        C.register_challengers(conn, challenger_list)
        log.info("challengers loaded: %d across %d model bundle(s)",
                 len(challenger_list), len(challenger_models))
    engine = None
    if cfg.mode == "live":
        if not _live_gate_ok(cfg):  # survives python -O, unlike assert
            raise RuntimeError("live mode requires gate_passed")
        if not _balance_guard_ok(cfg, kc):
            raise RuntimeError("live balance below configured bankroll")
        br = broker_mod.LiveBroker(conn, kc)
        engine = LiveOrderEngine(conn, kc, cfg)
        # Ops canary (spec 2026-07-16): classify client-level 429/5xx/
        # transport errors as ops_events. Live mode only -- the paper
        # daemon's client stays hook-free and byte-identical.
        kc.ops_hook = (lambda kind, ticker, detail:
                       ops.record(conn, cfg.env, kind, ticker, detail))
        live_startup_sweep(engine, conn, now_ts=int(time.time()))

        def _handle_shutdown(signum, frame):
            # Best-effort: a crash-safety net, not a place to raise further.
            # cancel_all is itself exception-hardened per-order, but guard
            # the call too so a signal never leaves the process hanging.
            try:
                engine.cancel_all(now_ts=int(time.time()))
            except Exception:
                log.exception("shutdown cancel_all failed")
            raise SystemExit(0)
        signal.signal(signal.SIGTERM, _handle_shutdown)
        signal.signal(signal.SIGINT, _handle_shutdown)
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
                now=lambda: int(time.time()), model_v2=model_v2, engine=engine,
                challengers=challenger_list, challenger_models=challenger_models)
    log.info("btc-edge daemon starting: mode=%s model=%s", cfg.mode, m.version)
    # Snapshot the UI-editable knobs as loaded, so the Settings page can show
    # when the file has drifted from what the running daemon actually uses.
    store.set_state(conn, "daemon_config", json.dumps(
        {k: getattr(cfg, k) for k in config_mod.UI_EDITABLE}
        | {"_started_ts": int(time.time())}))
    if cfg.mode == "live":
        notify.notify(f"[{cfg.env}/{cfg.mode}] daemon started", f"model={m.version}")

    async def main():
        loops = [_collector_loop(deps), _mark_loop(deps), _reconcile_loop(deps)]
        if cfg.execution == "maker":
            loops.append(_quote_loop(deps))
        await asyncio.gather(*loops)
    asyncio.run(main())
