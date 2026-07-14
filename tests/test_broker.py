import os
from btc_edge import broker, store
from btc_edge.decision import Decision
from btc_edge.store import Quote

def _setup(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    pid = store.insert_prediction(conn, mark_ts=900, ticker="M1", p_up=0.6,
        baseline_p=0.5, strike=1.0, typical_move_bps=8.0, features_json="{}",
        model_version="v1", decided="buy_yes", reason="")
    return conn, pid

def test_paper_fill_and_settle_win(tmp_path):
    conn, pid = _setup(tmp_path)
    b = broker.PaperBroker(conn)
    d = Decision("buy_yes", contracts=10, price_cents=52, ev_cents=6.0)
    q = Quote("M1", 900, 48, 52, 46, 54)
    tid = b.execute(d, q, pid, 905)
    assert tid is not None
    settled = b.reconcile(lambda t: "yes")
    # cost=520, fee=ceil(0.07*10*0.52*0.48*100)=18 → pnl = 1000-520-18 = 462
    assert settled == [(tid, 462)]

def test_paper_settle_loss_and_pending(tmp_path):
    conn, pid = _setup(tmp_path)
    b = broker.PaperBroker(conn)
    d = Decision("buy_no", contracts=5, price_cents=54, ev_cents=6.0)
    tid = b.execute(d, Quote("M1", 900, 48, 52, 46, 54), pid, 905)
    assert b.reconcile(lambda t: None) == []          # still pending
    settled = b.reconcile(lambda t: "yes")            # bought NO, result yes → loss
    fee = 9  # ceil(0.07*5*0.54*0.46*100)=8.694 → 9
    assert settled == [(tid, -(5 * 54 + fee))]

def test_skip_returns_none(tmp_path):
    conn, pid = _setup(tmp_path)
    assert broker.PaperBroker(conn).execute(
        Decision("skip", reason="no_edge"), Quote("M1", 900, 48, 52, 46, 54), pid, 905) is None

def test_live_broker_places_order_and_records_mode_live(tmp_path):
    conn, pid = _setup(tmp_path)

    class FakeKC:
        def __init__(self):
            self.calls = []

        def create_order(self, ticker, side, count, price_cents, client_order_id):
            self.calls.append((ticker, side, count, price_cents, client_order_id))
            return {"order": {"order_id": "o1"}}

    kc = FakeKC()
    b = broker.LiveBroker(conn, kc)
    d = Decision("buy_yes", contracts=3, price_cents=52, ev_cents=6.0)
    q = Quote("M1", 900, 48, 52, 46, 54)
    tid = b.execute(d, q, pid, 905)
    assert tid is not None
    assert kc.calls == [("M1", "yes", 3, 52, f"be-{pid}")]
    row = conn.execute("SELECT * FROM trades WHERE id=?", (tid,)).fetchone()
    assert row["mode"] == "live"
    assert row["side"] == "yes"
    assert row["fee_cents"] == 6  # ceil(0.07*3*0.52*0.48*100)=5.2416 → 6
    # skip decision places no order and records nothing
    assert b.execute(Decision("skip", reason="no_edge"), q, pid, 906) is None
    assert kc.calls == [("M1", "yes", 3, 52, f"be-{pid}")]

def test_risk_state(tmp_path):
    conn, pid = _setup(tmp_path)
    for pnl in (100, -50, -60):
        tid = store.insert_trade(conn, prediction_id=pid, ticker="M1", mode="paper",
            side="yes", contracts=1, price_cents=50, fee_cents=2, ts=1000)
        store.settle_trade(conn, tid, "no", pnl)
    ks = str(tmp_path / "KILL")
    rs = broker.risk_state_from_db(conn, day_start_ts=0, killswitch_path=ks)
    assert rs.daily_loss_cents == -10   # 100-50-60
    assert rs.consecutive_losses == 2
    assert rs.killswitch is False
    open(ks, "w").close()
    assert broker.risk_state_from_db(conn, 0, ks).killswitch is True

def test_risk_state_ignores_off_book_trades(tmp_path):
    conn, pid = _setup(tmp_path)
    for pnl, on_book in ((-3000, 1), (-9000, 0), (-1000, 1)):
        tid = store.insert_trade(conn, prediction_id=pid, ticker="M1", mode="paper",
            side="yes", contracts=1, price_cents=50, fee_cents=2, ts=1000,
            on_book=on_book)
        store.settle_trade(conn, tid, "no", pnl)
    rs = broker.risk_state_from_db(conn, day_start_ts=0,
                                   killswitch_path=str(tmp_path / "KILL"))
    assert rs.daily_loss_cents == -4000        # off-book -9000 excluded
    assert rs.consecutive_losses == 2          # on-book run only

def test_risk_state_mode_filter(tmp_path):
    conn, pid = _setup(tmp_path)
    for mode, pnl in (("paper", -9000), ("live", -1000)):
        tid = store.insert_trade(conn, prediction_id=pid, ticker="M1", mode=mode,
            side="yes", contracts=1, price_cents=50, fee_cents=0, ts=1000)
        store.settle_trade(conn, tid, "no", pnl)
    rs = broker.risk_state_from_db(conn, 0, str(tmp_path / "K"), mode="live")
    assert rs.daily_loss_cents == -1000            # paper -9000 invisible

def test_apply_paper_fill_inherits_order_book_flag(tmp_path):
    conn, pid = _setup(tmp_path)
    oid = store.insert_paper_order(conn, prediction_id=pid, ticker="M1", side="yes",
                                   price_cents=47, contracts=5, placed_ts=100, on_book=0)
    order = store.open_paper_orders(conn, "M1")[0]
    tid = broker.apply_paper_fill(conn, order, 5, 130)
    row = conn.execute("SELECT on_book, fee_cents FROM trades WHERE id=?", (tid,)).fetchone()
    assert (row["on_book"], row["fee_cents"]) == (0, 0)
