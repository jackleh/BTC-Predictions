import json
from btc_edge import scheduler, store
from btc_edge.config import Config

def test_next_mark():
    assert scheduler.next_mark(900) == 1800      # exactly on a mark → next one
    assert scheduler.next_mark(901) == 1800
    assert scheduler.next_mark(1799) == 1800

def test_missed_marks():
    assert scheduler.missed_marks(900, 3600) == [1800, 2700]
    assert scheduler.missed_marks(2700, 3600) == []
    assert scheduler.missed_marks(None, 3600) == []

def test_find_active_market():
    ms = [{"ticker": "A", "close_time": 1800}, {"ticker": "B", "close_time": 2700}]
    assert scheduler.find_active_market(ms, 2700)["ticker"] == "B"
    assert scheduler.find_active_market(ms, 9999) is None

class FakeKC:
    def get_markets(self, **kw):
        return {"markets": [{"ticker": "M1", "close_time": 1783869300,
                             "floor_strike": 118000.0}]}
    def get_quote(self, ticker):
        return store.Quote(ticker, 1783868405, 48, 52, 46, 54)

class FakeModel:
    version = "vtest"
    train_end_ts = 0
    def predict_p_up(self, feats):
        return 0.60

def test_run_cycle_trades(tmp_path):
    # execution="taker": v1 behavior -- run_cycle itself executes the trade.
    # (Under the default execution="maker", run_cycle records but does not
    # execute; see test_scheduler_v2.test_run_cycle_maker_mode_records_but_
    # does_not_execute.)
    import dataclasses
    import math
    conn = store.connect(str(tmp_path / "t.db"))
    mark = 1783868400
    rows = [store.Candle("coinbase", mark - (60 - i) * 60,
                         100.0 * math.exp(i / 1e4), 0, 0, 100.0 * math.exp(i / 1e4), 1)
            for i in range(61)]
    store.insert_candles(conn, rows)
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
             "std_bps": 10.0, "mean_abs_bps": 8.0, "p_up": 0.5}}}
    from btc_edge.broker import PaperBroker
    deps = scheduler.Deps(conn=conn, cfg=dataclasses.replace(Config(), execution="taker"),
                          kc=FakeKC(), model=FakeModel(),
                          stats=stats, broker=PaperBroker(conn),
                          kraken_close=lambda: (mark, rows[-1].close),
                          now=lambda: mark + 5)
    scheduler.run_cycle(deps, mark)
    preds = conn.execute("SELECT * FROM predictions").fetchall()
    assert len(preds) == 1 and preds[0]["decided"] == "buy_yes"
    assert len(store.open_trades(conn)) == 1

def test_process_mark_survives_store_error(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    conn.close()
    from btc_edge.broker import PaperBroker
    deps = scheduler.Deps(conn=conn, cfg=Config(), kc=FakeKC(), model=FakeModel(),
                          stats={"horizon_min": 15, "buckets": {"_all":
                          {"n": 1, "mean_bps": 0, "std_bps": 1, "mean_abs_bps": 1, "p_up": .5}}},
                          broker=PaperBroker(conn),
                          kraken_close=lambda: (0, 0.0), now=lambda: 905)
    scheduler.process_mark(deps, 900)  # must not raise despite closed connection

def test_execute_failure_leaves_single_prediction_row(tmp_path):
    # execution="taker" so run_cycle actually reaches broker.execute (under
    # the default "maker" it would be suppressed and never hit the broker).
    import dataclasses
    import math
    conn = store.connect(str(tmp_path / "t.db"))
    mark = 1783868400
    rows = [store.Candle("coinbase", mark - (60 - i) * 60,
                         100.0 * math.exp(i / 1e4), 0, 0, 100.0 * math.exp(i / 1e4), 1)
            for i in range(61)]
    store.insert_candles(conn, rows)
    stats = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
             "std_bps": 10.0, "mean_abs_bps": 8.0, "p_up": 0.5}}}

    class ExplodingBroker:
        def execute(self, decision, quote, prediction_id, ts):
            raise RuntimeError("boom")

    deps = scheduler.Deps(conn=conn, cfg=dataclasses.replace(Config(), execution="taker"),
                          kc=FakeKC(), model=FakeModel(),
                          stats=stats, broker=ExplodingBroker(),
                          kraken_close=lambda: (mark, rows[-1].close),
                          now=lambda: mark + 5)
    scheduler.run_cycle(deps, mark)  # must not raise
    preds = conn.execute("SELECT * FROM predictions WHERE mark_ts=?", (mark,)).fetchall()
    assert len(preds) == 1 and preds[0]["decided"] == "buy_yes"
    assert conn.execute("SELECT * FROM trades").fetchall() == []

def test_run_cycle_stale_data_skips(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    from btc_edge.broker import PaperBroker
    deps = scheduler.Deps(conn=conn, cfg=Config(), kc=FakeKC(), model=FakeModel(),
                          stats={"horizon_min": 15, "buckets": {"_all":
                          {"n": 1, "mean_bps": 0, "std_bps": 1, "mean_abs_bps": 1, "p_up": .5}}},
                          broker=PaperBroker(conn),
                          kraken_close=lambda: (0, 0.0), now=lambda: 905)
    scheduler.run_cycle(deps, 900)
    preds = conn.execute("SELECT decided, reason FROM predictions").fetchall()
    assert preds[0]["reason"] == "stale_data" and store.open_trades(conn) == []

def test_run_cycle_stale_data_skips_when_window_lags_mark(tmp_path):
    # A full 61-row window exists (passes the len<61 guard) but its newest
    # close is well behind mark_ts -- e.g. the collector stalled. Without a
    # freshness check this would silently score/trade on stale prices instead
    # of skipping as stale_data.
    import math
    conn = store.connect(str(tmp_path / "t.db"))
    mark = 1783868400
    stale_end = mark - 300  # newest close is 300s (>120s) behind the mark
    rows = [store.Candle("coinbase", stale_end - (60 - i) * 60,
                         100.0 * math.exp(i / 1e4), 0, 0, 100.0 * math.exp(i / 1e4), 1)
            for i in range(61)]
    store.insert_candles(conn, rows)
    from btc_edge.broker import PaperBroker
    deps = scheduler.Deps(conn=conn, cfg=Config(), kc=FakeKC(), model=FakeModel(),
                          stats={"horizon_min": 15, "buckets": {"_all":
                          {"n": 1, "mean_bps": 0, "std_bps": 1, "mean_abs_bps": 1, "p_up": .5}}},
                          broker=PaperBroker(conn),
                          kraken_close=lambda: (mark, rows[-1].close),
                          now=lambda: mark + 5)
    scheduler.run_cycle(deps, mark)
    preds = conn.execute("SELECT decided, reason FROM predictions").fetchall()
    assert len(preds) == 1
    assert preds[0]["reason"] == "stale_data" and store.open_trades(conn) == []
