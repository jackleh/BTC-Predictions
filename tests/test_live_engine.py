import dataclasses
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
