import httpx
from btc_edge import backfill, store

class PrintsKC:
    def __init__(self):
        self.calls = []
        # two pages for M1, none for M2 (retention gap)
        self.pages = {
            ("M1", None): {"trades": [
                {"trade_id": "t1", "ticker": "M1", "created_time": 1000,
                 "yes_price_dollars": "0.47", "count_fp": "5", "taker_side": "no"}],
                "cursor": "c1"},
            ("M1", "c1"): {"trades": [
                {"trade_id": "t2", "ticker": "M1", "created_time": 1060,
                 "yes_price_dollars": "0.48", "count_fp": "3", "taker_side": "yes"}],
                "cursor": ""},
            ("M2", None): {"trades": [], "cursor": ""},
        }
    def get_trades(self, ticker, min_ts=None, cursor=None, limit=100):
        self.calls.append((ticker, cursor, limit))
        return self.pages[(ticker, cursor)]

def _seed(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    for tk, close in (("M1", 2000), ("M2", 3000)):
        store.upsert_kalshi_market(conn, ticker=tk, series="S", open_ts=close - 900,
            close_ts=close, strike=100.0, result="yes", raw_json="{}")
    return conn

def test_backfill_paginates_parses_and_counts(tmp_path):
    conn = _seed(tmp_path)
    done, inserted, empty = backfill.backfill_prints_history(PrintsKC(), conn, "S")
    assert (done, inserted, empty) == (1, 2, 1)
    rows = conn.execute("SELECT trade_id, yes_price, count, taker_side "
                        "FROM trade_prints ORDER BY ts").fetchall()
    assert [(r["trade_id"], r["yes_price"], r["count"], r["taker_side"]) for r in rows] \
        == [("t1", 47, 5, "no"), ("t2", 48, 3, "yes")]

def test_backfill_idempotent_skips_markets_with_prints(tmp_path):
    conn = _seed(tmp_path)
    kc = PrintsKC()
    backfill.backfill_prints_history(kc, conn, "S")
    calls_before = len(kc.calls)
    done2, inserted2, _ = backfill.backfill_prints_history(kc, conn, "S")
    assert inserted2 == 0
    # M1 skipped without any API call; only M2 (still empty) re-attempted
    assert [c for c in kc.calls[calls_before:] if c[0] == "M1"] == []

def test_backfill_scopes_to_series(tmp_path):
    conn = _seed(tmp_path)
    # settled market in a DIFFERENT series; earliest close_ts so an unscoped
    # query would attempt it first (PrintsKC has no pages for it -> KeyError)
    store.upsert_kalshi_market(conn, ticker="MX", series="OTHER", open_ts=100,
        close_ts=1000, strike=100.0, result="no", raw_json="{}")
    kc = PrintsKC()
    done, inserted, empty = backfill.backfill_prints_history(kc, conn, "S")
    # MX never fetched and counted in no counter: totals identical to the S-only run
    assert [c for c in kc.calls if c[0] == "MX"] == []
    assert (done, inserted, empty) == (1, 2, 1)
    assert conn.execute("SELECT COUNT(*) c FROM trade_prints WHERE ticker='MX'") \
        .fetchone()["c"] == 0

class FailMidM1KC:
    """M1 page 1 succeeds, M1 page 2 raises HTTP 500; M2 serves one full page."""
    def __init__(self):
        self.calls = []
        self.pages = {
            ("M1", None): {"trades": [
                {"trade_id": "t1", "ticker": "M1", "created_time": 1000,
                 "yes_price_dollars": "0.47", "count_fp": "5", "taker_side": "no"}],
                "cursor": "c1"},
            ("M2", None): {"trades": [
                {"trade_id": "t3", "ticker": "M2", "created_time": 2500,
                 "yes_price_dollars": "0.52", "count_fp": "2", "taker_side": "yes"}],
                "cursor": ""},
        }
    def get_trades(self, ticker, min_ts=None, cursor=None, limit=100):
        self.calls.append((ticker, cursor, limit))
        if (ticker, cursor) == ("M1", "c1"):
            req = httpx.Request("GET", "https://api.test/markets/trades")
            resp = httpx.Response(500, request=req)
            raise httpx.HTTPStatusError("server error", request=req, response=resp)
        return self.pages[(ticker, cursor)]

def test_backfill_midmarket_failure_contained(tmp_path):
    conn = _seed(tmp_path)
    kc = FailMidM1KC()
    done, inserted, empty = backfill.backfill_prints_history(kc, conn, "S")
    # M1's partial page rolled back; M1 counted as not-covered-this-run
    assert conn.execute("SELECT COUNT(*) c FROM trade_prints WHERE ticker='M1'") \
        .fetchone()["c"] == 0
    # M2 unaffected: fully inserted despite M1's mid-pagination failure
    rows = conn.execute("SELECT trade_id FROM trade_prints WHERE ticker='M2'").fetchall()
    assert [r["trade_id"] for r in rows] == ["t3"]
    assert (done, inserted, empty) == (1, 1, 1)
    # second run: M1 has no rows, so it is re-attempted (not falsely "done")
    backfill.backfill_prints_history(kc, conn, "S")
    assert any(c[0:2] == ("M1", None) for c in kc.calls[3:])

class TimeoutMidM1KC(FailMidM1KC):
    """Same shape as FailMidM1KC, but M1 page 2 dies with a transport error
    (ReadTimeout carries a request but NO response attribute)."""
    def get_trades(self, ticker, min_ts=None, cursor=None, limit=100):
        if (ticker, cursor) == ("M1", "c1"):
            self.calls.append((ticker, cursor, limit))
            raise httpx.ReadTimeout("boom", request=httpx.Request("GET", "http://x"))
        return super().get_trades(ticker, min_ts=min_ts, cursor=cursor, limit=limit)

def test_backfill_midmarket_transport_error_contained(tmp_path):
    conn = _seed(tmp_path)
    kc = TimeoutMidM1KC()
    done, inserted, empty = backfill.backfill_prints_history(kc, conn, "S")
    # M1's partial page rolled back; M1 counted as not-covered-this-run
    assert conn.execute("SELECT COUNT(*) c FROM trade_prints WHERE ticker='M1'") \
        .fetchone()["c"] == 0
    # M2 unaffected: fully inserted despite M1's mid-pagination timeout
    rows = conn.execute("SELECT trade_id FROM trade_prints WHERE ticker='M2'").fetchall()
    assert [r["trade_id"] for r in rows] == ["t3"]
    assert (done, inserted, empty) == (1, 1, 1)

def test_backfill_uses_limit_1000(tmp_path):
    conn = _seed(tmp_path)
    kc = PrintsKC()
    backfill.backfill_prints_history(kc, conn, "S")
    # Every get_trades call should have limit=1000 (200K headroom with 200 pages)
    for ticker, cursor, limit in kc.calls:
        assert limit == 1000, f"Expected limit=1000 but got limit={limit} for ticker={ticker}"
