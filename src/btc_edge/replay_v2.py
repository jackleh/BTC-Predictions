"""Maker replay: pessimistic candle-fill simulation of the v2 maker strategy.

The replay's default configuration is MAKER-ONLY (no taker fallback), which
keeps the long-standing gate replay byte-identical. The live daemon, however,
also runs a taker fallback in its quote loop (scheduler: decide() fires when
EV net of taker fee clears min_ev_cents -> cross the spread, cancel resting
orders, done) -- and that path produced the large majority of live paper
trades. Pass taker_fallback=True to simulate the live mechanism faithfully
(spec 2026-07-16 fee-aware selectivity design §1).

The per-market walk lives in simulate_market so the parameter-sweep harness
can drive it markets-outer/configs-inner (prints fetched once per market,
predictions cached across configs via p_lookup) without a second,
drift-prone implementation of the walk.
"""
import dataclasses
import datetime as dt
from . import dataset_v2
from . import flow as flow_mod
from .config import Config
from .decision import RiskState, decide
from .fees import taker_fee_cents
from .fills import candle_fill, print_fill
from .quoter import RestingOrder, desired_orders
from .replay import ReplayResult
from .store import Quote

@dataclasses.dataclass
class MarketSim:
    """Outcome of walking one market. position is
    (side, price_cents, contracts, p_hat, fee_cents, is_taker) or None."""
    scored: bool = False
    p_first: float = 0.0
    mid_first: float = 0.0
    orders_placed: int = 0
    position: tuple | None = None
    unfilled_cf_cents: int = 0
    fills: list = dataclasses.field(default_factory=list)

def bucket_prints(market_prints, open_ts: int, close_ts: int) -> dict[int, list]:
    """Pre-bucket a market's prints by walk minute, using the exact window
    the walk's fill step uses: minute m's orders fill from prints in
    (minute_ts, min(minute_ts+60, close_ts-120)]. Lets the sweep filter each
    market's prints once instead of once per config per minute."""
    buckets: dict[int, list] = {}
    for m in range(1, 14):
        minute_ts = open_ts + m * 60
        window_end = min(minute_ts + 60, close_ts - 120)
        buckets[m] = [p for p in market_prints if minute_ts < p["ts"] <= window_end]
    return buckets

def simulate_market(conn, mkt, cfg: Config, *, model=None, stats=None,
                    price_source="binance", needs_flow=False,
                    fill_mode="prints", market_prints=None,
                    taker_fallback=False, p_lookup=None,
                    prints_by_minute=None, candles=None,
                    collect_rows=False) -> MarketSim:
    """Walk one settled market minute-by-minute exactly as run_maker_replay
    always has. Predictions come from `model` + sample_features unless
    `p_lookup(ticker, minute_ts, mid) -> p | None` is given (sweep caching);
    a None return means "no valid data this minute", same as sample_features
    returning None. prints_by_minute (from bucket_prints) and candles
    ({ts: row}) are optional prefetches that skip the per-minute filtering/
    queries; results are identical with or without them.
    """
    sim = MarketSim()
    open_ts = mkt["close_ts"] - cfg.horizon_minutes * 60
    outcome_yes = mkt["result"] == "yes"
    open_orders: dict[str, RestingOrder] = {}
    position = None
    next_id = 1
    # p_hat/quote persist across minutes: fills report the values active when
    # the filled order was last placed/repriced, even if a later minute had
    # no valid data (pre-refactor comment preserved).
    p_hat = None
    quote = None
    for m in range(1, 14):
        minute_ts = open_ts + m * 60
        c = (candles.get(minute_ts) if candles is not None else conn.execute(
            "SELECT * FROM kalshi_candles WHERE ticker=? AND ts=?",
            (mkt["ticker"], minute_ts)).fetchone())
        p_new = None
        if c is not None:
            if p_lookup is not None:
                p_new = p_lookup(mkt["ticker"], minute_ts,
                                 (c["yes_bid"] + c["yes_ask"]) / 200)
            else:
                feats = dataset_v2.sample_features(
                    conn, stats, mkt, minute_ts, price_source,
                    flow=needs_flow, series=cfg.series_ticker)
                if feats is not None:
                    p_new = model.predict_p_up(feats)
        if p_new is not None:
            p_hat = p_new
            quote = Quote(mkt["ticker"], minute_ts, c["yes_bid"], c["yes_ask"],
                          100 - c["yes_ask"], 100 - c["yes_bid"])
            # Brier diagnostics anchor on the first minute in the walk with
            # valid data for this market (almost always minute 1 -- the spec's
            # "p_hat at minute 1" -- but a data hiccup at minute 1 alone
            # shouldn't zero out an otherwise-scorable market's contribution).
            if not sim.scored:
                sim.scored = True
                sim.p_first = p_hat
                sim.mid_first = (quote.yes_bid + quote.yes_ask) / 200
            # quote_start_minute gates MONEY ACTIONS only (taker + quoting);
            # scoring above still anchors at the first minute with valid
            # data so Brier stays comparable across configs, mirroring the
            # live daemon which records predictions every tick regardless.
            if m < cfg.quote_start_minute:
                continue
            # Taker fallback runs BEFORE maker quoting, mirroring the
            # scheduler's order of operations: decide() -> execute at the ask
            # -> cancel all resting orders -> return. Cancelled orders do not
            # count toward the unfilled counterfactual (only the final
            # resting state does).
            if taker_fallback:
                d = decide(p_hat, quote, cfg, RiskState())
                if d.action != "skip":
                    side = "yes" if d.action == "buy_yes" else "no"
                    fee = taker_fee_cents(d.contracts, d.price_cents)
                    position = (side, d.price_cents, d.contracts, p_hat, fee, True)
                    if collect_rows:
                        sim.fills.append({
                            "ts": minute_ts, "ticker": mkt["ticker"],
                            "minute": m, "side": side, "type": "taker",
                            "price_cents": d.price_cents,
                            "contracts": d.contracts,
                            "p_hat": round(p_hat, 4),
                            "market_mid": round(
                                (quote.yes_bid + quote.yes_ask) / 200, 4),
                            "result": mkt["result"],
                            "won": (side == "yes") == outcome_yes,
                        })
                    open_orders.clear()
                    break
            actions = desired_orders(p_hat, quote, list(open_orders.values()),
                                     False, cfg)
            for a in actions:
                if a.op == "cancel":
                    for side, o in list(open_orders.items()):
                        if o.id == a.order_id:
                            del open_orders[side]
                elif a.op == "place":
                    sim.orders_placed += 1
                    open_orders[a.side] = RestingOrder(
                        next_id, mkt["ticker"], a.side, a.price_cents, a.contracts)
                    next_id += 1
        # Fills evaluate against minute m+1's candle ONLY -- an order never
        # fills on the candle that priced it. Additionally (FIX 3, replay
        # alignment with the live loop): the fill candle must satisfy
        # candle_ts <= close_ts - 120 (i.e. no later than minute 13's own
        # candle). The live quote loop only observes prints through
        # quote_window_end_s (minute 13) -- minutes 13-15 are polled once
        # more at window-end and then orders are cancelled (see
        # scheduler._cleanup_window_end), so an order placed at minute 13
        # never gets a live chance to fill against minute 14's prints.
        # Without this, replay was more optimistic than live: it would
        # let a minute-13 order fill on minute 14's candle, a fill the
        # live loop can never observe.
        fill_candle_ts = minute_ts + 60
        can_fill = fill_candle_ts <= mkt["close_ts"] - 120

        if can_fill and open_orders:
            for side in ("yes", "no"):
                order = open_orders.get(side)
                if order is None:
                    continue

                if fill_mode == "prints":
                    # Filter prints for the window (minute_ts, min(next_minute_ts, close_ts-120)]
                    if prints_by_minute is not None:
                        window_prints = prints_by_minute.get(m, [])
                    else:
                        next_minute_ts = fill_candle_ts
                        window_end = min(next_minute_ts, mkt["close_ts"] - 120)
                        window_prints = [p for p in (market_prints or [])
                                         if minute_ts < p["ts"] <= window_end]
                    # already_filled is intentionally a literal 0: replay does
                    # NOT accumulate partial fills across minute steps, because
                    # the live quoter cancels ALL resting orders at the first
                    # tick after any fill creates a position (see
                    # quoter.desired_orders' has_position branch) -- a partially
                    # filled order's remainder never survives more than ~30s
                    # live. First-fill-wins here mirrors that, at minute
                    # granularity instead of 30s.
                    filled = print_fill(order, window_prints, 0,
                                       participation=cfg.replay_print_participation)
                else:  # fill_mode == "candles"
                    nxt = (candles.get(fill_candle_ts) if candles is not None
                           else conn.execute(
                        "SELECT * FROM kalshi_candles WHERE ticker=? AND ts=?",
                        (mkt["ticker"], fill_candle_ts)).fetchone())
                    if nxt is None:
                        continue
                    filled = candle_fill(order, nxt["yes_low"], nxt["yes_high"],
                                         nxt["volume"], cfg.replay_fill_volume_fraction)

                if filled > 0:
                    # First fill wins: one position per market.
                    # Include p_hat for traded-subset brier calculation.
                    position = (side, order.price_cents, filled, p_hat, 0, False)
                    if collect_rows:
                        # p_hat/quote here are whatever the most recent minute
                        # with valid features set them to -- i.e. the values
                        # active when this order was last placed/repriced,
                        # even if that was an earlier minute than the fill.
                        sim.fills.append({
                            "ts": fill_candle_ts,
                            "ticker": mkt["ticker"],
                            "minute": m + 1,
                            "side": side,
                            "price_cents": order.price_cents,
                            "contracts": filled,
                            "p_hat": round(p_hat, 4),
                            "market_mid": round(
                                (quote.yes_bid + quote.yes_ask) / 200, 4),
                            "result": mkt["result"],
                            "won": (side == "yes") == outcome_yes,
                        })
                    del open_orders[side]
                    break
        if position is not None:
            break
    sim.position = position
    # Orders still open (zero fills) when this market's walk ends: what
    # they WOULD have earned, had they filled -- adverse-selection measure.
    # Orders cancelled mid-interval (repriced away before ever filling)
    # don't count; only the final resting state does.
    for side, order in open_orders.items():
        side_wins = (side == "yes") == outcome_yes
        cf = ((100 - order.price_cents) * order.contracts if side_wins
              else -order.price_cents * order.contracts)
        sim.unfilled_cf_cents += cf
    return sim

def run_maker_replay(conn, model, stats: dict, cfg: Config, price_source="binance",
                     collect: list | None = None, fill_mode: str = "prints",
                     min_close_ts: int | None = None,
                     max_close_ts: int | None = None,
                     taker_fallback: bool = False,
                     p_lookup=None) -> ReplayResult:
    r = ReplayResult()
    r.fill_mode = fill_mode
    sq_m, sq_k, n_scored = 0.0, 0.0, 0
    sq_m_traded, sq_p_traded = 0.0, 0.0
    # Same no-leakage boundary as v1's replay (see replay.run_replay's
    # comment): a market whose close_ts == train_end_ts + horizon carries the
    # exact (feature, label) pair the model's isotonic calibrator was last
    # fit on, so it must be excluded even though a bare `close_ts > train_end_ts`
    # filter would admit it. min_close_ts (e.g. a pinned holdout start) can
    # only raise this boundary further, never lower it. With p_lookup and no
    # model (sweep caching), the caller owns the boundary via min_close_ts.
    train_end_ts = model.train_end_ts if model is not None else 0
    train_boundary_close_ts = max(train_end_ts + cfg.horizon_minutes * 60,
                                  (min_close_ts or 0))
    # Flow features (trade_prints-derived) are only computed when the model
    # actually consumes at least one -- keeps non-flow models' replay path
    # byte-identical (no flow.py touched, no extra queries per minute).
    needs_flow = (model is not None
                  and any(n in model.feature_names
                          for n in flow_mod.FLOW_FEATURE_NAMES))
    sql = """SELECT * FROM kalshi_markets WHERE result IN ('yes','no')
             AND strike IS NOT NULL AND close_ts > ?"""
    params: list = [train_boundary_close_ts]
    if max_close_ts is not None:
        sql += " AND close_ts <= ?"
        params.append(max_close_ts)
    markets = conn.execute(sql + " ORDER BY close_ts", params).fetchall()
    for mkt in markets:
        # For prints mode, pre-fetch all prints for this market and check emptiness
        market_prints = None
        if fill_mode == "prints":
            market_prints = conn.execute(
                "SELECT * FROM trade_prints WHERE ticker=? ORDER BY ts",
                (mkt["ticker"],)).fetchall()
            if not market_prints:
                r.skipped["no_prints"] = r.skipped.get("no_prints", 0) + 1
                continue
        sim = simulate_market(
            conn, mkt, cfg, model=model, stats=stats, price_source=price_source,
            needs_flow=needs_flow, fill_mode=fill_mode,
            market_prints=market_prints, taker_fallback=taker_fallback,
            p_lookup=p_lookup, collect_rows=collect is not None)
        outcome_yes = mkt["result"] == "yes"
        r.orders_placed += sim.orders_placed
        if collect is not None:
            collect.extend(sim.fills)
        if sim.scored:
            outcome = 1.0 if outcome_yes else 0.0
            sq_m += (sim.p_first - outcome) ** 2
            sq_k += (sim.mid_first - outcome) ** 2
            n_scored += 1
            if r.first_close_ts == 0:
                r.first_close_ts = mkt["close_ts"]
            r.last_close_ts = mkt["close_ts"]
        else:
            r.skipped["no_price_data"] = r.skipped.get("no_price_data", 0) + 1
        if sim.position is not None:
            side, price, qty, p_hat, fee, is_taker = sim.position
            won = (side == "yes") == outcome_yes
            pnl = qty * 100 - qty * price - fee if won else -(qty * price + fee)
            r.trades += 1
            r.wins += won
            r.pnl_cents += pnl
            if is_taker:
                r.taker_trades += 1
            else:
                r.orders_filled += 1
            month = dt.datetime.fromtimestamp(mkt["close_ts"], dt.UTC).strftime("%Y-%m")
            r.monthly_pnl[month] = r.monthly_pnl.get(month, 0) + pnl
            # Traded-subset Brier: p_side from the model, p_price from our
            # entry price. p_hat is always YES-denominated, so the NO side
            # takes 1-p_hat; price_cents is ALREADY denominated in our own
            # traded side's terms ("NO at price_cents ⇔ YES at
            # 100-price_cents" -- fills.py; decide() likewise returns the
            # chosen side's own ask), so it is used as-is with no side flip,
            # same reason the pnl line above is side-agnostic. Taker entries
            # use the ask actually paid, fee excluded from the probability
            # proxy (consistent with v1 replay's price-as-probability
            # convention).
            outcome = 1.0 if won else 0.0
            p_side = p_hat if side == "yes" else 1 - p_hat
            sq_m_traded += (p_side - outcome) ** 2
            p_price = price / 100
            sq_p_traded += (p_price - outcome) ** 2
            r.n_traded += 1
        r.unfilled_counterfactual_cents += sim.unfilled_cf_cents
    if n_scored:
        r.brier_model = sq_m / n_scored
        r.brier_market = sq_k / n_scored
    if r.n_traded:
        r.brier_traded_model = sq_m_traded / r.n_traded
        r.brier_traded_price = sq_p_traded / r.n_traded
    return r
