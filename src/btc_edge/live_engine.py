import logging
from typing import Callable
from . import ops, store
from .fees import taker_fee_cents
from .kalshi import parse_fill
from .quoter import QuoteAction, RestingOrder

log = logging.getLogger("btc_edge")


class LiveOrderEngine:
    """Places/cancels real Kalshi orders, polls/dedupes fills, and reconciles
    our local `live_orders` view against the API's resting-order truth.

    Every public method is exception-hardened: an API (or unexpected local)
    failure is logged and never propagates out. Where a specific outcome is
    ambiguous (e.g. did a cancel actually land?), the local row is left in
    'working' status for `reconcile` to resolve against the API on the next
    pass -- API state always wins.
    """

    def __init__(self, conn, kc, cfg):
        self.conn = conn
        self.kc = kc
        self.cfg = cfg

    # -- helpers -----------------------------------------------------------

    def _do_cancel(self, live_id: int, now_ts: int) -> None:
        row = self.conn.execute(
            "SELECT * FROM live_orders WHERE id=?", (live_id,)).fetchone()
        if row is None or row["status"] != "working":
            return
        if row["kalshi_order_id"] is None:
            # Never got an ack from the API (create_order raised) -- but the
            # real order may still exist server-side. Closing locally here
            # would permanently foreclose adoption: if the order then fills,
            # the fill is silently dropped and siblings stay unhedged. Leave
            # it 'working'; reconcile adopts it by client id next pass, and
            # the following quoter diff cancels it with a real order id.
            log.info("cancel deferred: unacked order live_id=%s awaits reconcile",
                     live_id)
            return
        try:
            self.kc.cancel_order(row["kalshi_order_id"])
        except Exception as e:
            log.exception("cancel_order failed for live_id=%s kalshi_order_id=%s",
                          live_id, row["kalshi_order_id"])
            ops.record(self.conn, self.cfg.env, "cancel_failed", row["ticker"],
                       f"live_id={live_id} kalshi_order_id={row['kalshi_order_id']}: "
                       f"{type(e).__name__}: {e}", now=now_ts)
            return  # API error: leave 'working' for reconcile
        store.close_live_order(self.conn, live_id, "cancelled", now_ts)
        if 0 < row["filled_contracts"] < row["contracts"]:
            ops.record(self.conn, self.cfg.env, "partial_fill", row["ticker"],
                       f"live_id={live_id} filled {row['filled_contracts']}/"
                       f"{row['contracts']} then cancelled", now=now_ts)

    def _do_place(self, act: QuoteAction, ticker: str,
                  prediction_id_for_place: Callable[[QuoteAction], int],
                  now_ts: int) -> None:
        pid = prediction_id_for_place(act)
        client_order_id = f"be-{pid}"
        kalshi_order_id = None
        try:
            resp = self.kc.create_order(ticker, act.side, act.contracts, act.price_cents,
                                        client_order_id=client_order_id)
            # LIVE-VERIFIED 2026-07-13 (Live-Stack Task 8 demo smoke, real
            # POST /portfolio/events/orders against a funded demo account):
            # the response is a FLAT dict -- order_id is top-level, there is
            # NO nested "order" wrapper. The original resp["order"]["order_id"]
            # was a docs-derived guess that turned out wrong: every create
            # call KeyError'd, was swallowed by this except block, and every
            # placed order was misfiled as ack-lost (kalshi_order_id=None)
            # even though it landed for real on the exchange. See
            # config.toml's discovery notes for the verbatim response.
            kalshi_order_id = resp["order_id"]
        except Exception as e:
            log.exception("create_order failed for ticker=%s side=%s price_cents=%s "
                          "contracts=%s client_order_id=%s",
                          ticker, act.side, act.price_cents, act.contracts, client_order_id)
            ops.record(self.conn, self.cfg.env, "order_rejected", ticker,
                       f"{act.side} {act.contracts}@{act.price_cents}c "
                       f"client_order_id={client_order_id}: {type(e).__name__}: {e}",
                       now=now_ts)
            # ack lost: insert with kalshi_order_id=None, status stays
            # 'working' -- reconcile adopts-or-cancels it by client id.
        store.insert_live_order(
            self.conn, kalshi_order_id=kalshi_order_id, client_order_id=client_order_id,
            prediction_id=pid, ticker=ticker, env=self.cfg.env, side=act.side,
            price_cents=act.price_cents, contracts=act.contracts, placed_ts=now_ts)

    def _cancel_siblings(self, filled_row, now_ts: int) -> None:
        """One-position rule: a full fill on one side cancels every other
        working order for the same ticker (across sides) -- within this
        engine's env only; the other env's rows belong to another engine."""
        for sib in store.open_live_orders(self.conn, filled_row["ticker"], self.cfg.env):
            if sib["id"] == filled_row["id"]:
                continue
            try:
                self._do_cancel(sib["id"], now_ts)
            except Exception:
                log.exception("sibling cancel failed for live_id=%s", sib["id"])

    def _process_one_fill(self, f: dict, now_ts: int, on_book: int) -> int | None:
        pf = parse_fill(f)
        state_key = f"live_fill:{pf['trade_id']}"
        if store.get_state(self.conn, state_key) is not None:
            return None  # fills endpoint may repeat -- dedupe via state key
        row = self.conn.execute(
            "SELECT * FROM live_orders WHERE kalshi_order_id=?",
            (pf["kalshi_order_id"],)).fetchone()
        if row is None:
            # Not (yet) one of ours -- e.g. an ack-lost order reconcile hasn't
            # adopted by client id yet. Do NOT claim the dedupe key: the fill
            # retries every poll and matches naturally once adoption fills in
            # the kalshi_order_id. Loud -- real money moved somewhere we can't
            # yet account for.
            log.error("unmatched live fill trade_id=%s order_id=%s ticker=%s "
                      "count=%s -- no local order (yet); awaiting reconcile adoption",
                      pf["trade_id"], pf["kalshi_order_id"], pf["ticker"], pf["count"])
            ops.record(self.conn, self.cfg.env, "unreconciled_fill", pf["ticker"],
                       f"trade_id={pf['trade_id']} order_id={pf['kalshi_order_id']} "
                       f"count={pf['count']} -- no local order (yet)", now=now_ts)
            return None
        fee = taker_fee_cents(pf["count"], pf["price_cents"]) if pf["is_taker"] else 0
        # One transaction: dedupe claim + fill increment + trades row commit
        # together or roll back together (a crash mid-way must never leave the
        # ledger credited but the dedupe key unclaimed -> eternal double-credit).
        trade_id = store.apply_live_fill_txn(
            self.conn, live_id=row["id"], state_key=state_key,
            prediction_id=row["prediction_id"], ticker=pf["ticker"], side=pf["side"],
            contracts=pf["count"], price_cents=pf["price_cents"], fee_cents=fee,
            ts=pf["ts"], on_book=on_book)
        updated = self.conn.execute(
            "SELECT * FROM live_orders WHERE id=?", (row["id"],)).fetchone()
        if updated is not None and updated["status"] == "filled":
            self._cancel_siblings(updated, now_ts)
        return trade_id

    # -- public surface ------------------------------------------------------

    def open_as_resting(self, ticker: str) -> list[RestingOrder]:
        try:
            rows = store.open_live_orders(self.conn, ticker, self.cfg.env)
            return [RestingOrder(r["id"], r["ticker"], r["side"], r["price_cents"],
                                 r["contracts"]) for r in rows]
        except Exception:
            log.exception("open_as_resting failed for ticker=%s", ticker)
            return []

    def apply(self, acts: list[QuoteAction], ticker: str,
              prediction_id_for_place: Callable[[QuoteAction], int], now_ts: int) -> None:
        try:
            for act in acts:
                try:
                    if act.op == "cancel":
                        self._do_cancel(act.order_id, now_ts)
                    elif act.op == "place":
                        self._do_place(act, ticker, prediction_id_for_place, now_ts)
                    else:
                        log.error("apply: unknown QuoteAction op=%r", act.op)
                except Exception:
                    log.exception("apply: action failed op=%s ticker=%s", act.op, ticker)
        except Exception:
            log.exception("apply: fatal error for ticker=%s", ticker)

    def poll_fills(self, ticker: str, now_ts: int, on_book: int = 1) -> list[int]:
        trade_ids: list[int] = []
        try:
            resp = self.kc.get_fills(ticker=ticker)
        except Exception:
            log.exception("poll_fills: get_fills failed for %s", ticker)
            return trade_ids
        try:  # mirror reconcile: a malformed response must not raise out
            for f in resp.get("fills", []):
                try:
                    trade_id = self._process_one_fill(f, now_ts, on_book)
                    if trade_id is not None:
                        trade_ids.append(trade_id)
                except Exception:
                    log.exception("poll_fills: failed processing fill %r", f)
        except Exception:
            log.exception("poll_fills: fatal error for %s", ticker)
        return trade_ids

    def reconcile(self, ticker: str, now_ts: int, max_age_s: int = 120) -> None:
        try:
            resp = self.kc.get_orders(ticker=ticker, status="resting")
        except Exception:
            log.exception("reconcile: get_orders failed for %s", ticker)
            return
        try:
            api_orders = resp.get("orders", [])
            api_ids = {o.get("order_id") for o in api_orders if o.get("order_id")}

            # (a) ours 'working' (this env only) with a kalshi_order_id NOT
            # in the API's resting set: poll for a fill we might have missed;
            # if it's still not fully filled after that, the API no longer
            # has it resting and it's not ours anymore -- flag it lost, loudly.
            #
            # AGE GRACE (matches age_out_phantom_orders' max_age_s): now that
            # reconcile runs concurrently with the quote loop (C2), an order
            # placed within Kalshi's ~1s resting-list propagation window can
            # momentarily be absent from a status=resting read. Closing such
            # a fresh order 'lost' on a single not-in-resting read would
            # false-alarm AND leave the quoter free to place a duplicate
            # same-side real order (transiently breaking one-per-side). Only
            # close 'lost' once the order is also older than the grace; a
            # younger one is left 'working' for the next pass (by then either
            # resting-list-propagated, filled, or genuinely gone -> lost).
            for row in store.open_live_orders(self.conn, ticker, self.cfg.env):
                if row["kalshi_order_id"] is None or row["kalshi_order_id"] in api_ids:
                    continue
                try:
                    self.poll_fills(ticker, now_ts)
                except Exception:
                    log.exception("reconcile: poll_fills failed for %s", ticker)
                refreshed = self.conn.execute(
                    "SELECT * FROM live_orders WHERE id=?", (row["id"],)).fetchone()
                if refreshed is None or refreshed["status"] != "working":
                    continue
                if now_ts - refreshed["placed_ts"] < max_age_s:
                    continue  # too fresh: within the resting-list propagation window
                store.close_live_order(self.conn, row["id"], "lost", now_ts)
                log.error("LIVE ORDER LOST: live_id=%s kalshi_order_id=%s ticker=%s "
                          "-- API no longer resting it and it never filled",
                          row["id"], row["kalshi_order_id"], ticker)
                ops.record(self.conn, self.cfg.env, "order_lost", ticker,
                           f"live_id={row['id']} kalshi_order_id="
                           f"{row['kalshi_order_id']} -- not resting, never filled",
                           now=now_ts)

            # (b) an API resting order with a be-% client_order_id that we
            # don't already track by kalshi_order_id: either adopt it (we
            # have a 'working' row with that client id and no kalshi_order_id
            # yet -- the create_order ack was lost but the order landed) or,
            # if we have no such claim on it, it's an orphan -- cancel it.
            known_ids = {r["kalshi_order_id"]
                         for r in store.open_live_orders(self.conn, ticker, self.cfg.env)
                         if r["kalshi_order_id"]}
            for o in api_orders:
                order_id = o.get("order_id")
                coid = o.get("client_order_id") or ""
                if not order_id or order_id in known_ids or not coid.startswith("be-"):
                    continue
                existing = store.live_order_by_client_id(self.conn, coid)
                if (existing is not None and existing["kalshi_order_id"] is None
                        and existing["status"] == "working"
                        and existing["env"] == self.cfg.env):
                    try:
                        self.conn.execute(
                            "UPDATE live_orders SET kalshi_order_id=? WHERE id=?",
                            (order_id, existing["id"]))
                        self.conn.commit()
                    except Exception:
                        log.exception("reconcile: adopt failed for client_order_id=%s", coid)
                else:
                    try:
                        self.kc.cancel_order(order_id)
                    except Exception:
                        log.exception("reconcile: orphan cancel failed for order_id=%s", order_id)
        except Exception:
            log.exception("reconcile: fatal error for %s", ticker)

    def age_out_phantom_orders(self, ticker: str, now_ts: int, max_age_s: int = 120) -> None:
        """Backstop for NULL-kalshi_order_id 'working' rows (create_order's ack
        was lost) that `reconcile`'s resting-only adoption check can't reach --
        e.g. the order already filled or was cancelled at the exchange before
        we ever observed it in a `status="resting"` snapshot, so it never
        appeared there to be adopted.

        Only acts on rows older than `max_age_s`: a fresh unacked order
        deserves a normal reconcile pass first, not an immediate verdict.
        For aged rows, queries the API across ALL statuses (no status filter)
        for this ticker: if a `be-{pid}`-matching order exists ANYWHERE --
        resting, filled, cancelled, whatever -- adopt it (fill in
        kalshi_order_id) and let the fill/reconcile machinery take it from
        there; any fill logged as "unmatched" while it was NULL-id will match
        naturally and credit on the next poll. NEVER close it 'lost' just
        because it isn't resting -- that would misfile a filled order as a
        lost one. Only when the API has genuinely never heard of it, and it's
        old enough that this isn't just an ack racing the next poll, close it
        'lost' with a loud log.
        """
        stale = [row for row in store.open_live_orders(self.conn, ticker, self.cfg.env)
                 if row["kalshi_order_id"] is None and now_ts - row["placed_ts"] >= max_age_s]
        if not stale:
            return
        try:
            resp = self.kc.get_orders(ticker=ticker)
        except Exception:
            log.exception("age_out_phantom_orders: get_orders failed for %s", ticker)
            return
        try:
            by_coid = {o.get("client_order_id"): o.get("order_id")
                      for o in resp.get("orders", []) if o.get("client_order_id")}
            for row in stale:
                order_id = by_coid.get(row["client_order_id"])
                if order_id:
                    try:
                        self.conn.execute(
                            "UPDATE live_orders SET kalshi_order_id=? WHERE id=?",
                            (order_id, row["id"]))
                        self.conn.commit()
                        log.info("age_out: adopted phantom order live_id=%s "
                                 "client_order_id=%s kalshi_order_id=%s (found in API, "
                                 "any status)", row["id"], row["client_order_id"], order_id)
                    except Exception:
                        log.exception("age_out: adopt failed for client_order_id=%s",
                                      row["client_order_id"])
                else:
                    store.close_live_order(self.conn, row["id"], "lost", now_ts)
                    log.error("LIVE ORDER LOST (phantom age-out): live_id=%s "
                              "client_order_id=%s ticker=%s -- API has no record of it "
                              "anywhere after %ss, ack was never received and it never "
                              "landed", row["id"], row["client_order_id"], ticker,
                              now_ts - row["placed_ts"])
                    ops.record(self.conn, self.cfg.env, "order_lost", ticker,
                               f"phantom age-out: live_id={row['id']} "
                               f"client_order_id={row['client_order_id']} -- API has "
                               f"no record anywhere after {now_ts - row['placed_ts']}s",
                               now=now_ts)
        except Exception:
            log.exception("age_out_phantom_orders: fatal error for %s", ticker)

    def cancel_all(self, ticker: str | None = None, *, now_ts: int) -> None:
        try:
            rows = store.open_live_orders(self.conn, ticker, self.cfg.env)
        except Exception:
            log.exception("cancel_all: failed listing open orders for ticker=%s", ticker)
            return
        for row in rows:
            try:
                self._do_cancel(row["id"], now_ts)
            except Exception:
                log.exception("cancel_all: cancel failed for live_id=%s", row["id"])
