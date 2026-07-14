import dataclasses
import logging
from helpers import FakeKC
from btc_edge import store
from btc_edge.config import Config
from btc_edge.live_engine import LiveOrderEngine
from btc_edge.quoter import QuoteAction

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

def test_do_place_reads_order_id_from_flat_response_not_nested_wrapper(tmp_path):
    """LIVE-DISCOVERED bug (Live-Stack Task 8 demo smoke, 2026-07-13, real
    funded demo account): the real POST /portfolio/events/orders response is
    a FLAT dict (order_id top-level), not {"order": {"order_id": ...}}. The
    original resp["order"]["order_id"] parse was a docs-derived guess that
    was simply wrong -- every real create_order call KeyError'd, was
    swallowed by _do_place's except block, and every order that actually
    landed on the exchange was misfiled locally as ack-lost
    (kalshi_order_id=None), relying entirely on reconcile's slower adoption
    path to ever notice it. This test pins the correct flat-shape parse
    directly (independent of FakeKC's default fixture) so a regression back
    to the nested guess fails loudly here."""
    eng, conn, kc = _eng(tmp_path)
    class FlatKC(FakeKC):
        def create_order(self, ticker, side, count, price_cents, client_order_id):
            self.created.append((ticker, side, count, price_cents, client_order_id))
            # verbatim shape of a real response (order_id/client_order_id/
            # fill_count/remaining_count/ts_ms, no "order" wrapper)
            return {"order_id": "real-abc-123", "client_order_id": client_order_id,
                    "fill_count": "0.00", "remaining_count": "1.00", "ts_ms": 123}
    eng.kc = FlatKC()
    eng.apply([QuoteAction(op="place", side="yes", price_cents=47, contracts=1)],
              "M1", lambda a: 7, 1000)
    o = store.open_live_orders(conn, "M1")[0]
    assert (o["kalshi_order_id"], o["status"]) == ("real-abc-123", "working")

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
    eng.reconcile("M1", 1000 + 121)  # past the lost-closure age grace (see below)
    statuses = {r["env"]: r["status"]
                for r in conn.execute("SELECT env, status FROM live_orders")}
    # demo row: lost (API state wins); prod row: NOT this engine's to touch
    assert statuses == {"demo": "lost", "prod": "working"}

def test_reconcile_lost_closure_respects_age_grace(tmp_path):
    # Follow-up (final-review Minor->Important): now that reconcile runs
    # concurrently with the quote loop (C2), an order placed within Kalshi's
    # ~1s resting-list propagation window can momentarily be absent from a
    # status=resting read. reconcile's step-(a) lost-closure must NOT close
    # such a fresh order 'lost' on a single not-in-resting read (false alarm
    # + duplicate same-side real order); it must honor the SAME age grace
    # (max_age_s=120) age_out_phantom_orders already uses. A young order
    # absent from resting + no fill is left 'working' for the next pass; the
    # same order once aged past the grace is closed 'lost'.
    eng, conn, kc = _eng(tmp_path)  # CFG env="demo"
    store.insert_live_order(conn, kalshi_order_id="kd1", client_order_id="be-11",
        prediction_id=11, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    kc.resting = []  # API resting list doesn't (yet) show it, no fill either
    eng.reconcile("M1", 1010)  # only 10s old -> propagation window, leave working
    assert store.open_live_orders(conn, "M1")[0]["status"] == "working"
    eng.reconcile("M1", 1130)  # now 130s old, still absent -> genuinely lost
    assert store.open_live_orders(conn, "M1") == []
    assert conn.execute("SELECT status FROM live_orders WHERE kalshi_order_id='kd1'"
                        ).fetchone()["status"] == "lost"

def test_reconcile_adoption_never_writes_a_different_envs_row(tmp_path):
    # Two 'working' NULL-id rows share a client_order_id across envs (a
    # pathological collision -- in real operation prediction ids are a
    # single global sequence so this can't happen naturally, but the DAO's
    # live_order_by_client_id has no env filter, so a leftover/adversarial
    # collision must never let one engine's reconcile stamp a real exchange
    # order id onto a DIFFERENT env's bookkeeping row). The prod row is
    # inserted first so it's the row SQLite's unindexed lookup returns --
    # without the env-scoping fix this reproduces the contamination bug
    # directly: the demo engine's reconcile would adopt into the prod row.
    eng, conn, kc = _eng(tmp_path)  # CFG env="demo"
    prod_id = store.insert_live_order(conn, kalshi_order_id=None, client_order_id="be-7",
        prediction_id=7, ticker="M1", env="prod", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    store.insert_live_order(conn, kalshi_order_id=None, client_order_id="be-7",
        prediction_id=7, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    assert store.live_order_by_client_id(conn, "be-7")["id"] == prod_id  # confirms setup
    kc.resting = [{"order_id": "k777", "client_order_id": "be-7", "ticker": "M1"}]
    eng.reconcile("M1", 1100)
    prod_row = conn.execute("SELECT kalshi_order_id FROM live_orders WHERE id=?",
                            (prod_id,)).fetchone()
    assert prod_row["kalshi_order_id"] is None  # never contaminated by the demo engine

def test_reconcile_adopts_matching_env_row_when_it_is_the_one_found(tmp_path):
    # The straightforward case the directive names directly: with the
    # matching-env row is the one the DAO returns, only that row adopts --
    # the other env's row (untouched) proves adoption didn't leak across.
    eng, conn, kc = _eng(tmp_path)  # CFG env="demo"
    demo_id = store.insert_live_order(conn, kalshi_order_id=None, client_order_id="be-7",
        prediction_id=7, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    prod_id = store.insert_live_order(conn, kalshi_order_id=None, client_order_id="be-7",
        prediction_id=7, ticker="M1", env="prod", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    assert store.live_order_by_client_id(conn, "be-7")["id"] == demo_id  # confirms setup
    kc.resting = [{"order_id": "k777", "client_order_id": "be-7", "ticker": "M1"}]
    eng.reconcile("M1", 1100)
    demo_row = conn.execute("SELECT kalshi_order_id FROM live_orders WHERE id=?",
                            (demo_id,)).fetchone()
    prod_row = conn.execute("SELECT kalshi_order_id FROM live_orders WHERE id=?",
                            (prod_id,)).fetchone()
    assert demo_row["kalshi_order_id"] == "k777"
    assert prod_row["kalshi_order_id"] is None

def test_age_out_adopts_when_found_in_any_status(tmp_path):
    # The order landed and already filled at the exchange before we ever saw
    # it in a resting snapshot -- reconcile's resting-only adoption can't
    # reach it, so age_out must find it via an unfiltered (any-status) query
    # and adopt it, never mislabel it 'lost'.
    eng, conn, kc = _eng(tmp_path)
    store.insert_live_order(conn, kalshi_order_id=None, client_order_id="be-7",
        prediction_id=7, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    kc.resting = [{"order_id": "k777", "client_order_id": "be-7", "ticker": "M1",
                   "status": "filled"}]
    eng.age_out_phantom_orders("M1", now_ts=1000 + 121)
    row = store.open_live_orders(conn, "M1")[0]
    assert row["kalshi_order_id"] == "k777"
    assert row["status"] == "working"

def test_age_out_closes_lost_when_absent_everywhere(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    store.insert_live_order(conn, kalshi_order_id=None, client_order_id="be-7",
        prediction_id=7, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    kc.resting = []  # the API has never heard of it, anywhere
    eng.age_out_phantom_orders("M1", now_ts=1000 + 121)
    assert store.open_live_orders(conn, "M1") == []
    assert conn.execute("SELECT status FROM live_orders WHERE client_order_id='be-7'"
                        ).fetchone()["status"] == "lost"

def test_age_out_leaves_young_rows_untouched(tmp_path):
    eng, conn, kc = _eng(tmp_path)
    store.insert_live_order(conn, kalshi_order_id=None, client_order_id="be-7",
        prediction_id=7, ticker="M1", env="demo", side="yes", price_cents=47,
        contracts=5, placed_ts=1000)
    kc.resting = []  # even absent everywhere, too young to act on yet
    eng.age_out_phantom_orders("M1", now_ts=1000 + 60)
    row = store.open_live_orders(conn, "M1")[0]
    assert row["status"] == "working" and row["kalshi_order_id"] is None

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
