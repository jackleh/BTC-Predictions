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
        # fixed-point string field "volume_fp" at the item's top level (not "volume").
        return [{"end_period_ts": 1783867560,
                 "yes_bid": {"close_dollars": "0.4700"}, "yes_ask": {"close_dollars": "0.5200"},
                 "price": {"close_dollars": "0.5000"}, "volume_fp": "120.00"}]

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
    # idempotent second run adds nothing
    n_markets, n_candles = backfill.backfill_kalshi(FakeKC(), conn, "KXBTC15M")
    assert n_candles == 0

def test_cs_row_converts_dollar_strings_to_cents():
    # Real candlestick items nest dollar-string prices under "close_dollars" and volume under
    # "volume_fp" (fixed-point string) -- not the brief's assumed integer-cent "close"/"volume".
    item = {"end_period_ts": 1783867560,
            "yes_bid": {"close_dollars": "0.4700"}, "yes_ask": {"close_dollars": "0.5200"},
            "price": {"close_dollars": "0.5000"}, "volume_fp": "120.00"}
    row = backfill._cs_row("TICK", item)
    assert row == ("TICK", 1783867560, 47, 52, 50, 120)
