"""Maker replay: pessimistic candle-fill simulation of the v2 maker strategy.

Replay is MAKER-ONLY by design (no taker fallback): v1's replay already
measures taker-style entries against the same historical markets, so mixing
a taker fallback in here would blur what the market-anchored maker strategy
earns on its own. See docs/superpowers/specs/2026-07-13-btc-edge-v2-maker-design.md.
"""
import dataclasses
import datetime as dt
from . import dataset_v2
from . import flow as flow_mod
from .config import Config
from .fills import candle_fill, print_fill
from .quoter import RestingOrder, desired_orders
from .replay import ReplayResult
from .store import Quote

def run_maker_replay(conn, model, stats: dict, cfg: Config, price_source="binance",
                     collect: list | None = None, fill_mode: str = "prints",
                     min_close_ts: int | None = None) -> ReplayResult:
    r = ReplayResult()
    r.fill_mode = fill_mode
    sq_m, sq_k, n_scored = 0.0, 0.0, 0
    sq_m_traded, sq_p_traded = 0.0, 0.0
    # Same no-leakage boundary as v1's replay (see replay.run_replay's
    # comment): a market whose close_ts == train_end_ts + horizon carries the
    # exact (feature, label) pair the model's isotonic calibrator was last
    # fit on, so it must be excluded even though a bare `close_ts > train_end_ts`
    # filter would admit it. min_close_ts (e.g. a pinned holdout start) can
    # only raise this boundary further, never lower it.
    train_boundary_close_ts = max(model.train_end_ts + cfg.horizon_minutes * 60,
                                  (min_close_ts or 0))
    # Flow features (trade_prints-derived) are only computed when the model
    # actually consumes at least one -- keeps non-flow models' replay path
    # byte-identical (no flow.py touched, no extra queries per minute).
    needs_flow = any(n in model.feature_names for n in flow_mod.FLOW_FEATURE_NAMES)
    markets = conn.execute(
        """SELECT * FROM kalshi_markets WHERE result IN ('yes','no') AND strike IS NOT NULL
           AND close_ts > ? ORDER BY close_ts""",
        (train_boundary_close_ts,)).fetchall()
    for mkt in markets:
        open_ts = mkt["close_ts"] - cfg.horizon_minutes * 60
        outcome_yes = mkt["result"] == "yes"

        # For prints mode, pre-fetch all prints for this market and check emptiness
        market_prints = None
        if fill_mode == "prints":
            market_prints = conn.execute(
                "SELECT * FROM trade_prints WHERE ticker=? ORDER BY ts",
                (mkt["ticker"],)).fetchall()
            if not market_prints:
                r.skipped["no_prints"] = r.skipped.get("no_prints", 0) + 1
                continue

        open_orders: dict[str, RestingOrder] = {}
        position = None  # (side, price_cents, filled_contracts, p_hat_at_fill) once any order fills
        scored = False
        next_id = 1
        for m in range(1, 14):
            minute_ts = open_ts + m * 60
            feats = dataset_v2.sample_features(conn, stats, mkt, minute_ts, price_source,
                                               flow=needs_flow, series=cfg.series_ticker)
            if feats is not None:
                c = conn.execute(
                    "SELECT * FROM kalshi_candles WHERE ticker=? AND ts=?",
                    (mkt["ticker"], minute_ts)).fetchone()
                quote = Quote(mkt["ticker"], minute_ts, c["yes_bid"], c["yes_ask"],
                              100 - c["yes_ask"], 100 - c["yes_bid"])
                p_hat = model.predict_p_up(feats)
                # Brier diagnostics anchor on the first minute in the walk with
                # valid data for this market (almost always minute 1 -- the spec's
                # "p_hat at minute 1" -- but a data hiccup at minute 1 alone
                # shouldn't zero out an otherwise-scorable market's contribution).
                if not scored:
                    outcome = 1.0 if outcome_yes else 0.0
                    sq_m += (p_hat - outcome) ** 2
                    sq_k += ((quote.yes_bid + quote.yes_ask) / 200 - outcome) ** 2
                    n_scored += 1
                    scored = True
                    if r.first_close_ts == 0:
                        r.first_close_ts = mkt["close_ts"]
                    r.last_close_ts = mkt["close_ts"]
                actions = desired_orders(p_hat, quote, list(open_orders.values()), False, cfg)
                for a in actions:
                    if a.op == "cancel":
                        for side, o in list(open_orders.items()):
                            if o.id == a.order_id:
                                del open_orders[side]
                    elif a.op == "place":
                        r.orders_placed += 1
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
                        next_minute_ts = fill_candle_ts
                        window_end = min(next_minute_ts, mkt["close_ts"] - 120)
                        window_prints = [p for p in market_prints if minute_ts < p["ts"] <= window_end]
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
                        nxt = conn.execute(
                            "SELECT * FROM kalshi_candles WHERE ticker=? AND ts=?",
                            (mkt["ticker"], fill_candle_ts)).fetchone()
                        if nxt is None:
                            continue
                        filled = candle_fill(order, nxt["yes_low"], nxt["yes_high"],
                                             nxt["volume"], cfg.replay_fill_volume_fraction)

                    if filled > 0:
                        # First fill wins: one position per market.
                        # Include p_hat for traded-subset brier calculation.
                        position = (side, order.price_cents, filled, p_hat)
                        r.orders_filled += 1
                        if collect is not None:
                            # p_hat/quote here are whatever the most recent minute
                            # with valid features set them to -- i.e. the values
                            # active when this order was last placed/repriced,
                            # even if that was an earlier minute than the fill.
                            collect.append({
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
        if not scored:
            r.skipped["no_price_data"] = r.skipped.get("no_price_data", 0) + 1
        if position is not None:
            side, price, qty, p_hat = position
            won = (side == "yes") == outcome_yes
            pnl = qty * 100 - qty * price if won else -qty * price
            r.trades += 1
            r.wins += won
            r.pnl_cents += pnl
            month = dt.datetime.fromtimestamp(mkt["close_ts"], dt.UTC).strftime("%Y-%m")
            r.monthly_pnl[month] = r.monthly_pnl.get(month, 0) + pnl
            # Traded-subset Brier: p_side from the model, p_price from our
            # entry price. p_hat is always YES-denominated, so the NO side
            # takes 1-p_hat; price_cents is ALREADY denominated in our own
            # traded side's terms ("NO at price_cents ⇔ YES at
            # 100-price_cents" -- fills.py), so it is used as-is with no
            # side flip, same reason the pnl line above is side-agnostic.
            outcome = 1.0 if won else 0.0
            p_side = p_hat if side == "yes" else 1 - p_hat
            sq_m_traded += (p_side - outcome) ** 2
            p_price = price / 100
            sq_p_traded += (p_price - outcome) ** 2
            r.n_traded += 1
        # Orders still open (zero fills) when this market's walk ends: what
        # they WOULD have earned, had they filled -- adverse-selection measure.
        # Orders cancelled mid-interval (repriced away before ever filling)
        # don't count; only the final resting state does.
        for side, order in open_orders.items():
            side_wins = (side == "yes") == outcome_yes
            cf = ((100 - order.price_cents) * order.contracts if side_wins
                  else -order.price_cents * order.contracts)
            r.unfilled_counterfactual_cents += cf
    if n_scored:
        r.brier_model = sq_m / n_scored
        r.brier_market = sq_k / n_scored
    if r.n_traded:
        r.brier_traded_model = sq_m_traded / r.n_traded
        r.brier_traded_price = sq_p_traded / r.n_traded
    return r
