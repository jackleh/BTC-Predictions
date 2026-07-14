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
        self.calls.append((ticker, cursor))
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
