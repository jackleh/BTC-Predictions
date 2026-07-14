import math
import pytest
from btc_edge import dataset_v2, flow, store

STATS = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
         "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
SERIES = "KXBTC15M"

def _seed_market(conn, mark, ticker, result="yes"):
    rows = [store.Candle("binance", mark - 3600 + i * 60, 100, 100, 100,
                         100.0, 1) for i in range(80)]
    store.insert_candles(conn, rows)
    store.upsert_kalshi_market(conn, ticker=ticker, series=SERIES, open_ts=mark,
        close_ts=mark + 900, strike=100.0, result=result, raw_json="{}")
    store.insert_kalshi_candles(conn, [
        (ticker, mark + m * 60, 48, 52, 50, 100, 44, 56) for m in range(1, 14)])

@pytest.fixture
def tmp_db_with_market_minute(tmp_path):
    """Single settled market + trailing price data + a valid decision minute.
    Copies the fixture pattern from tests/test_dataset_v2.py / test_replay_v2.py."""
    conn = store.connect(str(tmp_path / "t.db"))
    mark = 1783868400
    _seed_market(conn, mark, "M1")
    mkt = conn.execute("SELECT * FROM kalshi_markets WHERE ticker='M1'").fetchone()
    ts = mark + 5 * 60
    return conn, STATS, mkt, ts

@pytest.fixture
def tmp_db_two_markets(tmp_path):
    """Two settled markets with distinct close_ts, far enough apart that each
    has its own full trailing price window (no overlap needed)."""
    conn = store.connect(str(tmp_path / "t.db"))
    early_mark = 1783868400
    late_mark = early_mark + 3600
    lo = early_mark - 3600
    hi = late_mark + 900 + 60
    rows = [store.Candle("binance", lo + i * 60, 100, 100, 100, 100.0, 1)
            for i in range((hi - lo) // 60 + 1)]
    store.insert_candles(conn, rows)
    for mark, ticker in ((early_mark, "EARLY"), (late_mark, "LATE")):
        store.upsert_kalshi_market(conn, ticker=ticker, series=SERIES, open_ts=mark,
            close_ts=mark + 900, strike=100.0, result="yes", raw_json="{}")
        store.insert_kalshi_candles(conn, [
            (ticker, mark + m * 60, 48, 52, 50, 100, 44, 56) for m in range(1, 14)])
    return conn, STATS, early_mark + 900, late_mark + 900

def test_v2_flow_feature_names_order():
    assert dataset_v2.V2_FLOW_FEATURE_NAMES == (
        dataset_v2.V2_FEATURE_NAMES + flow.FLOW_FEATURE_NAMES)

def test_sample_features_flow_parity(tmp_db_with_market_minute):
    """flow=True output equals base features + a direct flow_features call
    with the same market_mid (parity by construction)."""
    conn, stats, mkt, ts = tmp_db_with_market_minute
    base = dataset_v2.sample_features(conn, stats, mkt, ts)
    flowed = dataset_v2.sample_features(conn, stats, mkt, ts, flow=True)
    direct = flow.flow_features(conn, "KXBTC15M", mkt["ticker"],
                                mkt["close_ts"] - 900, ts, base["market_mid"])
    assert {k: flowed[k] for k in base} == base
    assert {k: flowed[k] for k in flow.FLOW_FEATURE_NAMES} == direct

def test_build_v2_max_close_ts_filters(tmp_db_two_markets):
    conn, stats, early_close, late_close = tmp_db_two_markets
    X, y, ts, meta = dataset_v2.build_v2(conn, stats, flow=True,
                                         max_close_ts=early_close)
    assert set(t for t in ts) == {early_close}
    assert X.shape[1] == len(dataset_v2.V2_FLOW_FEATURE_NAMES)
