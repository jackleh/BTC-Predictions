import math
import numpy as np
from btc_edge import dataset_v2, store

STATS = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
         "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}

def _seed(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    mark = 1783868400
    # 90 minutes of BTC candles around the interval
    rows = [store.Candle("binance", mark - 3600 + i * 60, 100, 100, 100,
                         100 * math.exp((i - 60) * 2 / 1e4), 1) for i in range(90)]
    store.insert_candles(conn, rows)
    store.upsert_kalshi_market(conn, ticker="M1", series="KXBTC15M", open_ts=mark,
        close_ts=mark + 900, strike=100.0, result="yes", raw_json="{}")
    store.insert_kalshi_candles(conn, [
        ("M1", mark + m * 60, 48, 52, 50, 100, 44, 56) for m in range(1, 14)])
    return conn, mark

def test_shapes_names_and_grouping(tmp_path):
    conn, mark = _seed(tmp_path)
    X, y, split_ts, meta = dataset_v2.build_v2(conn, STATS)
    assert X.shape == (13, len(dataset_v2.V2_FEATURE_NAMES))
    assert set(y) == {1}
    assert set(split_ts) == {mark + 900}          # one market → one split key
    assert meta[0] == ("M1", mark + 60)

def test_anchored_feature_values(tmp_path):
    conn, mark = _seed(tmp_path)
    X, y, split_ts, meta = dataset_v2.build_v2(conn, STATS)
    names = dataset_v2.V2_FEATURE_NAMES
    i5 = [m for m, (_, ts) in enumerate(meta) if ts == mark + 5 * 60][0]
    row = dict(zip(names, X[i5]))
    assert abs(row["minutes_left"] - 10.0) < 1e-9
    assert abs(row["market_mid"] - 0.50) < 1e-9
    # price at minute 5: close = 100*exp((65-60)*2/1e4) → delta ≈ +10 bps
    assert abs(row["delta_bps"] - 10.0) < 0.01
    assert row["baseline_p"] > 0.5               # above strike → baseline favors YES

def test_leakage_features_use_only_past(tmp_path):
    conn, mark = _seed(tmp_path)
    # corrupt FUTURE btc candles; features for minute 5 must not change
    X1, *_ = dataset_v2.build_v2(conn, STATS)
    conn.execute("UPDATE candles SET close = 999 WHERE ts > ?", (mark + 5 * 60,))
    conn.commit()
    X2, _, _, meta = dataset_v2.build_v2(conn, STATS)
    i5 = [m for m, (_, ts) in enumerate(meta) if ts == mark + 5 * 60][0]
    assert np.allclose(X1[i5], X2[i5])
