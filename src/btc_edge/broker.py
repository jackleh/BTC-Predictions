import os
from typing import Callable
from . import store
from .decision import Decision, RiskState
from .fees import taker_fee_cents
from .store import Quote

class _BaseBroker:
    mode = "paper"

    def __init__(self, conn):
        self.conn = conn

    def execute(self, decision: Decision, quote: Quote, prediction_id: int,
                mode_ts: int, on_book: int = 1):
        if decision.action == "skip" or decision.contracts <= 0:
            return None
        self._place(decision, quote, prediction_id)
        fee = taker_fee_cents(decision.contracts, decision.price_cents)
        return store.insert_trade(
            self.conn, prediction_id=prediction_id, ticker=quote.ticker,
            mode=self.mode, side="yes" if decision.action == "buy_yes" else "no",
            contracts=decision.contracts, price_cents=decision.price_cents,
            fee_cents=fee, ts=mode_ts, on_book=on_book)

    def _place(self, decision, quote, prediction_id):  # paper: no-op
        pass

    def reconcile(self, get_result: Callable[[str], str | None]):
        settled = []
        for t in store.open_trades(self.conn):
            result = get_result(t["ticker"])
            if result not in ("yes", "no"):
                continue
            cost = t["contracts"] * t["price_cents"] + t["fee_cents"]
            won = (t["side"] == result)
            pnl = t["contracts"] * 100 - cost if won else -cost
            store.settle_trade(self.conn, t["id"], result, pnl)
            settled.append((t["id"], pnl))
        return settled

class PaperBroker(_BaseBroker):
    mode = "paper"

class LiveBroker(_BaseBroker):
    mode = "live"

    def __init__(self, conn, kc):
        super().__init__(conn)
        self.kc = kc

    def _place(self, decision, quote, prediction_id):
        side = "yes" if decision.action == "buy_yes" else "no"
        self.kc.create_order(quote.ticker, side, decision.contracts,
                             decision.price_cents,
                             client_order_id=f"be-{prediction_id}")

def apply_paper_fill(conn, order_row, add_contracts: int, ts: int) -> int:
    """Record a maker fill against an open paper order and link it to a trade.

    Trades produced here are linked to the ORDER's prediction_id (not a fresh
    prediction row) since the fill is a consequence of a resting order placed
    earlier, not a new decision.
    """
    store.record_order_fill(conn, order_row["id"], add_contracts, ts)
    return store.insert_trade(
        conn, prediction_id=order_row["prediction_id"], ticker=order_row["ticker"],
        mode="paper", side=order_row["side"], contracts=add_contracts,
        price_cents=order_row["price_cents"], fee_cents=0, ts=ts,
        on_book=order_row["on_book"])

def risk_state_from_db(conn, day_start_ts: int, killswitch_path: str,
                       mode: str = "paper") -> RiskState:
    """Money-book risk state, scoped to one ledger (`mode`).

    Live and paper P&L must never mix: a live account's risk halt has to be
    driven by real settled losses only (paper history can't trip -- or mask
    -- a live halt), and vice versa. Defaults to "paper" so every existing
    caller (the v1/paper daemon, and every pre-mode-filter test) keeps its
    prior unfiltered-within-paper behavior unchanged.

    Both the daily-loss sum and the consecutive-loss streak are scoped to
    trades at/after `day_start_ts` so a halt rolls over at the same UTC
    midnight the daily-loss cap resets at. Without that, a halt tripped near
    end-of-day would freeze on-book placement forever: on_book flips to 0
    the moment the halt trips, so no further on-book trades ever settle to
    shift the streak window -- the count would be stuck at the trip value
    with no trades left to push it out (2026-07-14 incident: 6-loss streak
    froze the money book for the next ~28h with no self-clear).
    """
    row = conn.execute(
        "SELECT COALESCE(SUM(pnl_cents),0) s FROM trades "
        "WHERE status='settled' AND on_book=1 AND ts>=? AND mode=?",
        (day_start_ts, mode)).fetchone()
    daily = min(0, row["s"])
    consec = 0
    for t in conn.execute(
            "SELECT pnl_cents FROM trades WHERE status='settled' AND on_book=1 "
            "AND ts>=? AND mode=? ORDER BY id DESC LIMIT 20", (day_start_ts, mode)):
        if t["pnl_cents"] < 0:
            consec += 1
        else:
            break
    return RiskState(daily_loss_cents=daily, consecutive_losses=consec,
                     killswitch=os.path.exists(killswitch_path))
