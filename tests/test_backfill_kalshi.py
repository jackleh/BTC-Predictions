from btc_edge import backfill, store

class FakeKC:
    def __init__(self):
        self.market = {"ticker": "KXBTC15M-26JUL12-1500", "series_ticker": "KXBTC15M",
                       "open_time": "2026-07-12T14:45:00Z", "close_time": "2026-07-12T15:00:00Z",
                       "floor_strike": 118250.5, "result": "yes"}
    def get_markets(self, series_ticker=None, status=None, cursor=None, limit=200):
        return {"markets": [] if cursor else [self.market], "cursor": ""}
    def get_candlesticks(self, series, ticker, start_ts, end_ts, period_interval=1):
        # Live shape (confirmed 2026-07-12 against a real settled KXBTC15M market): nested
        # yes_bid/yes_ask/price dicts carry dollar-denominated STRING fields named
        # "close_dollars" (not the brief-assumed integer-cent "close"), and volume is a
        # fixed-point string field "volume_fp" at the item's top level (not "volume"). The
        # price dict also carries "low_dollars"/"high_dollars" (V2 Task 3) for the candle's
        # intra-period range.
        return [{"end_period_ts": 1783867560,
                 "yes_bid": {"close_dollars": "0.4700"}, "yes_ask": {"close_dollars": "0.5200"},
                 "price": {"close_dollars": "0.5000", "low_dollars": "0.4400",
                          "high_dollars": "0.5600"},
                 "volume_fp": "120.00"}]

def test_parse_market_row():
    kc = FakeKC()
    row = backfill.parse_market_row(kc.market)
    assert row["ticker"] == "KXBTC15M-26JUL12-1500"
    assert row["close_ts"] == 1783868400  # 2026-07-12T15:00:00Z
    assert row["strike"] == 118250.5 and row["result"] == "yes"

def test_backfill_kalshi(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    n_markets, n_candles = backfill.backfill_kalshi(FakeKC(), conn, "KXBTC15M")
    assert (n_markets, n_candles) == (1, 1)
    row = conn.execute("SELECT yes_low, yes_high FROM kalshi_candles").fetchone()
    assert (row["yes_low"], row["yes_high"]) == (44, 56)
    # idempotent second run adds nothing
    n_markets, n_candles = backfill.backfill_kalshi(FakeKC(), conn, "KXBTC15M")
    assert n_candles == 0

def test_cs_row_converts_dollar_strings_to_cents():
    # Real candlestick items nest dollar-string prices under "close_dollars" and volume under
    # "volume_fp" (fixed-point string) -- not the brief's assumed integer-cent "close"/"volume".
    # price also carries low_dollars/high_dollars (V2 Task 3).
    item = {"end_period_ts": 1783867560,
            "yes_bid": {"close_dollars": "0.4700"}, "yes_ask": {"close_dollars": "0.5200"},
            "price": {"close_dollars": "0.5000", "low_dollars": "0.4400", "high_dollars": "0.5600"},
            "volume_fp": "120.00"}
    row = backfill._cs_row("TICK", item)
    assert row == ("TICK", 1783867560, 47, 52, 50, 120, 44, 56)

def test_cs_row_none_safe_when_price_missing():
    # Guard the None-safety the brief calls out explicitly: an item with no "price" dict at
    # all (or a price dict missing low/high) must not raise -- yes_close/yes_low/yes_high
    # should all come back None rather than a KeyError/AttributeError.
    item = {"end_period_ts": 1783867560, "yes_bid": {"close_dollars": "0.4700"},
            "yes_ask": {"close_dollars": "0.5200"}, "volume_fp": "120.00"}
    row = backfill._cs_row("TICK", item)
    assert row == ("TICK", 1783867560, 47, 52, None, 120, None, None)

def test_refresh_repulls_null_lows(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    kc = FakeKC()
    ticker = kc.market["ticker"]
    store.upsert_kalshi_market(
        conn, ticker=ticker, series="KXBTC15M",
        open_ts=backfill.to_epoch(kc.market["open_time"]),
        close_ts=backfill.to_epoch(kc.market["close_time"]),
        strike=kc.market["floor_strike"], result=kc.market["result"], raw_json="{}")
    # Legacy 6-field candle row (pre-V2-Task-3 shape) -- yes_low/yes_high NULL by omission.
    conn.execute(
        "INSERT INTO kalshi_candles(ticker, ts, yes_bid, yes_ask, yes_close, volume) "
        "VALUES(?,?,?,?,?,?)", (ticker, 1783867560, 47, 52, 50, 120))
    conn.commit()
    n = backfill.refresh_kalshi_candles(kc, conn, "KXBTC15M")
    assert n == 1
    row = conn.execute("SELECT yes_low, yes_high FROM kalshi_candles WHERE ticker=?",
                       (ticker,)).fetchone()
    assert (row["yes_low"], row["yes_high"]) == (44, 56)
    # Idempotent: already-refreshed markets (yes_low no longer NULL) are skipped.
    assert backfill.refresh_kalshi_candles(kc, conn, "KXBTC15M") == 0
