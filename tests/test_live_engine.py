import dataclasses
import logging
from btc_edge import store
from btc_edge.config import Config
from btc_edge.live_engine import LiveOrderEngine
from btc_edge.quoter import QuoteAction

class FakeKC:
    def __init__(self):
        self.created, self.cancelled = [], []
        self.fills, self.resting = [], []
        self.next_id = 100
    def create_order(self, ticker, side, count, price_cents, client_order_id):
        self.created.append((ticker, side, count, price_cents, client_order_id))
        self.next_id += 1
        return {"order": {"order_id": f"k{self.next_id}", "client_order_id": client_order_id}}
    def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        return {"order": {"order_id": order_id, "status": "canceled"}}
    def get_fills(self, ticker=None, min_ts=None, limit=100):
        return {"fills": self.fills}
    def get_orders(self, ticker=None, status=None):
        return {"orders": self.resting}

CFG = dataclasses.replace(Config(), env="demo")

def _eng(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    return LiveOrderEngine(conn, kc, CFG), conn, kc

def test_apply_place_and_cancel(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    acts = [QuoteAction(op="place", side="yes", price_cents=47, contracts=5)]
    eng.apply(acts, "M1", lambda a: 7, 1000)
    assert kc.created == [("M1", "yes", 5, 47, "be-7")]
    o = store.open_live_orders(conn, "M1")[0]
    assert (o["kalshi_order_id"], o["status"]) == ("k101", "working")
    eng.apply([QuoteAction(op="cancel", order_id=o["id"])], "M1", lambda a: 0, 1030)
    assert kc.cancelled == ["k101"]
    assert store.open_live_orders(conn, "M1") == []

def test_poll_fills_dedupes_and_writes_real_price(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    eng.apply([QuoteAction(op="place", side="no", price_cents=40, contracts=5)],
              "M1", lambda a: 9, 1000)
    kc.fills = [{"order_id": "k101", "trade_id": "f1", "ticker": "M1", "side": "no",
                 "count": "3", "yes_price_dollars": "0.58", "created_time": 1030,
                 "is_taker": False}]
    ids1 = eng.poll_fills("M1", 1030)
    ids2 = eng.poll_fills("M1", 1060)          # same fill again -> deduped
    assert len(ids1) == 1 and ids2 == []
    t = conn.execute("SELECT * FROM trades").fetchone()
    assert (t["mode"], t["side"], t["contracts"], t["price_cents"], t["fee_cents"]) \
        == ("live", "no", 3, 42, 0)             # 100-58: real NO fill price
    o = store.open_live_orders(conn, "M1")[0]
    assert o["filled_contracts"] == 3           # partial: still working

def test_reconcile_adopts_by_client_id_and_flags_lost(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    # ack lost: create_order raised -> row with kalshi_order_id None
    class BoomKC(FakeKC):
        def create_order(self, *a, **k):
            raise RuntimeError("timeout")
    eng.kc = BoomKC()
    eng.apply([QuoteAction(op="place", side="yes", price_cents=47, contracts=5)],
              "M1", lambda a: 7, 1000)
    row = store.open_live_orders(conn, "M1")[0]
    assert row["kalshi_order_id"] is None
    eng.kc = kc
    kc.resting = [{"order_id": "k777", "client_order_id": "be-7", "ticker": "M1"}]
    eng.reconcile("M1", 1060)
    assert store.open_live_orders(conn, "M1")[0]["kalshi_order_id"] == "k777"  # adopted
    # now API loses it without a fill -> lost + loud
    kc.resting = []
    eng.reconcile("M1", 1120)
    assert store.open_live_orders(conn, "M1") == []
    assert conn.execute("SELECT status FROM live_orders WHERE kalshi_order_id='k777'").fetchone()[0] == "lost"

def test_cancel_all(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    eng.apply([QuoteAction(op="place", side="yes", price_cents=47, contracts=5)],
              "M1", lambda a: 1, 1000)
    eng.apply([QuoteAction(op="place", side="no", price_cents=40, contracts=5)],
              "M2", lambda a: 2, 1000)
    eng.cancel_all(now_ts=1100)
    assert store.open_live_orders(conn) == [] and len(kc.cancelled) == 2

class FlakyConn:
    """Delegates to a real sqlite3 connection, but when `boom` is set the
    trades INSERT raises -- simulating a crash in the middle of applying a
    fill. Everything before it in the same transaction must roll back."""
    def __init__(self, real):
        self._real = real
        self.boom = False
    def execute(self, sql, *args):
        if self.boom and "INSERT INTO trades" in sql:
            raise RuntimeError("simulated crash mid-fill-txn")
        return self._real.execute(sql, *args)
    def __getattr__(self, name):
        return getattr(self._real, name)

def test_fill_application_is_atomic_under_midtxn_crash(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    eng.apply([QuoteAction(op="place", side="no", price_cents=40, contracts=5)],
              "M1", lambda a: 9, 1000)
    kc.fills = [{"order_id": "k101", "trade_id": "f1", "ticker": "M1", "side": "no",
                 "count": "3", "yes_price_dollars": "0.58", "created_time": 1030,
                 "is_taker": False}]
    flaky = FlakyConn(conn)
    flaky.boom = True
    eng.conn = flaky
    assert eng.poll_fills("M1", 1030) == []     # hardened: no raise out
    # the whole fill application rolled back: NO dedupe claim, NO fill
    # increment, NO trade -- a crash must never leave a partial fill behind
    assert store.get_state(conn, "live_fill:f1") is None
    assert store.open_live_orders(conn, "M1")[0]["filled_contracts"] == 0
    assert conn.execute("SELECT COUNT(*) c FROM trades").fetchone()["c"] == 0
    # clean reprocess credits exactly once
    flaky.boom = False
    assert len(eng.poll_fills("M1", 1060)) == 1
    assert store.open_live_orders(conn, "M1")[0]["filled_contracts"] == 3
    assert conn.execute("SELECT COUNT(*) c FROM trades").fetchone()["c"] == 1
    # and the plain double-poll dedupe still holds after recovery
    assert eng.poll_fills("M1", 1090) == []
    assert conn.execute("SELECT COUNT(*) c FROM trades").fetchone()["c"] == 1

def test_cancel_of_unacked_order_defers_to_reconcile(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    class BoomKC(FakeKC):
        def create_order(self, *a, **k):
            raise RuntimeError("timeout")
    eng.kc = BoomKC()
    eng.apply([QuoteAction(op="place", side="yes", price_cents=47, contracts=5)],
              "M1", lambda a: 7, 1000)
    row = store.open_live_orders(conn, "M1")[0]
    assert row["kalshi_order_id"] is None
    eng.kc = kc
    eng.apply([QuoteAction(op="cancel", order_id=row["id"])], "M1", lambda a: 0, 1030)
    # NOT closed locally: the real order may exist server-side; it stays
    # 'working' so reconcile can adopt it, and no API cancel was attempted
    # (there is no order id to cancel with yet).
    assert store.open_live_orders(conn, "M1")[0]["id"] == row["id"]
    assert kc.cancelled == []

def test_unmatched_fill_logs_error_and_credits_after_adoption(tmp_path, caplog):
    eng, conn, kc = _eng(tmp_path)
    class BoomKC(FakeKC):
        def create_order(self, *a, **k):
            raise RuntimeError("timeout")
    eng.kc = BoomKC()
    eng.apply([QuoteAction(op="place", side="yes", price_cents=47, contracts=5)],
              "M1", lambda a: 7, 1000)
    eng.kc = kc
    # the real (unacked) order filled server-side before adoption
    kc.fills = [{"order_id": "k777", "trade_id": "f9", "ticker": "M1", "side": "yes",
                 "count": "5", "yes_price_dollars": "0.47", "created_time": 1030,
                 "is_taker": False}]
    with caplog.at_level(logging.ERROR, logger="btc_edge"):
        assert eng.poll_fills("M1", 1030) == []
    assert "unmatched live fill" in caplog.text
    # nothing written, dedupe key NOT claimed -> the fill retries every poll
    assert store.get_state(conn, "live_fill:f9") is None
    assert conn.execute("SELECT COUNT(*) c FROM trades").fetchone()["c"] == 0
    # adoption fills in the kalshi_order_id; the same fill now matches
    kc.resting = [{"order_id": "k777", "client_order_id": "be-7", "ticker": "M1"}]
    eng.reconcile("M1", 1060)
    assert store.open_live_orders(conn, "M1")[0]["kalshi_order_id"] == "k777"
    assert len(eng.poll_fills("M1", 1090)) == 1  # credits exactly once
    assert conn.execute("SELECT COUNT(*) c FROM trades").fetchone()["c"] == 1
    assert store.open_live_orders(conn, "M1") == []  # 5/5 -> auto-'filled'
    assert eng.poll_fills("M1", 1120) == []      # now deduped

def test_poll_fills_tolerates_malformed_response(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    class WeirdKC(FakeKC):
        def get_fills(self, ticker=None, min_ts=None, limit=100):
            return None  # non-dict: .get would raise
    eng.kc = WeirdKC()
    assert eng.poll_fills("M1", 1000) == []      # no raise, empty result

def test_reconcile_scopes_to_engine_env(tmp_path):
    eng, conn, kc = _eng(tmp_path)  # CFG env="demo"
    store.insert_live_order(conn, kalshi_order_id="kd1", client_order_id="be-11",
        prediction_id=11, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    store.insert_live_order(conn, kalshi_order_id="kp1", client_order_id="be-12",
        prediction_id=12, ticker="M1", env="prod", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    kc.resting = []  # demo API has nothing resting
    eng.reconcile("M1", 1100)
    statuses = {r["env"]: r["status"]
                for r in conn.execute("SELECT env, status FROM live_orders")}
    # demo row: lost (API state wins); prod row: NOT this engine's to touch
    assert statuses == {"demo": "lost", "prod": "working"}

def test_sibling_cancel_scopes_to_engine_env(tmp_path):
    eng, conn, kc = _eng(tmp_path)  # CFG env="demo"
    store.insert_live_order(conn, kalshi_order_id="kd1", client_order_id="be-21",
        prediction_id=21, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    store.insert_live_order(conn, kalshi_order_id="kp1", client_order_id="be-22",
        prediction_id=22, ticker="M1", env="prod", side="no", price_cents=40,
        contracts=5, placed_ts=1000)
    kc.fills = [{"order_id": "kd1", "trade_id": "f21", "ticker": "M1", "side": "yes",
                 "count": "5", "yes_price_dollars": "0.47", "created_time": 1030,
                 "is_taker": False}]
    eng.poll_fills("M1", 1030)  # full fill on the demo order
    # one-position rule fires only within this engine's env
    assert kc.cancelled == []
    assert conn.execute("SELECT status FROM live_orders WHERE env='prod'"
                        ).fetchone()["status"] == "working"
