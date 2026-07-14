import pytest
from btc_edge import flow, store

SERIES = "KXBTC15M"
OPEN = 10_000
T = OPEN + 240          # decision at minute 4
PREV_CLOSE = OPEN       # prev market closes when ours opens
MID = 0.50

def _conn(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    conn.execute("INSERT INTO kalshi_markets(ticker, series, close_ts, strike, result)"
                 " VALUES ('PREV', ?, ?, 100.0, 'yes')", (SERIES, PREV_CLOSE))
    conn.execute("INSERT INTO kalshi_markets(ticker, series, close_ts, strike, result)"
                 " VALUES ('CUR', ?, ?, 100.0, NULL)", (SERIES, OPEN + 900))
    return conn

def _print(conn, ticker, ts, yes_price, count, taker_side, tid):
    store.insert_trade_prints(conn, [(tid, ticker, ts, yes_price, count, taker_side)])

def test_flow_features_hand_computed(tmp_path):
    conn = _conn(tmp_path)
    # current market: 3 prints inside (OPEN, T]
    _print(conn, "CUR", OPEN + 30, 48, 10, "yes", "a1")   # yes-bought 10 @48
    _print(conn, "CUR", OPEN + 90, 52, 30, "no", "a2")    # no-bought 30 @52
    _print(conn, "CUR", T, 51, 20, "yes", "a3")           # boundary ts==T INCLUDED
    # outside-window prints that must be ignored:
    _print(conn, "CUR", OPEN, 40, 99, "yes", "a0")        # ts==OPEN excluded (strict >)
    _print(conn, "CUR", T + 1, 60, 99, "no", "a4")        # future print excluded (leak)
    # prev market: one print in final 5 min, one before it
    _print(conn, "PREV", PREV_CLOSE - 100, 45, 40, "no", "p1")   # in final-5min window
    _print(conn, "PREV", PREV_CLOSE - 400, 55, 60, "yes", "p2")  # outside final-5min
    f = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    assert set(f) == set(flow.FLOW_FEATURE_NAMES)
    # imb_open: (10+20 yes - 30 no) / 60 = 0.0
    assert f["flow_imb_open"] == pytest.approx(0.0)
    # imb_3m: window (T-180, T] holds a2(ts=OPEN+90? OPEN+90 = T-150 -> inside) and a3
    # yes 20 - no 30 over 50 -> -0.2
    assert f["flow_imb_3m"] == pytest.approx(-0.2)
    # vol_rate: 60 contracts over 4 minutes
    assert f["flow_vol_rate"] == pytest.approx(15.0)
    assert f["flow_print_count"] == 3.0
    # vwap: (48*10 + 52*30 + 51*20)/60 = 51.0 cents -> 0.51 - 0.50
    assert f["flow_vwap_dev"] == pytest.approx(0.01)
    # last print @51 -> 0.51 - 0.50
    assert f["flow_last_dev"] == pytest.approx(0.01)
    assert f["flow_last_age_s"] == pytest.approx(0.0)     # last print at exactly T
    # prev final-5min: only p1 -> (0 yes - 40 no)/40 = -1.0
    assert f["flow_prev_imb_close"] == pytest.approx(-1.0)
    # prev volume: log1p(40 + 60)
    import math
    assert f["flow_prev_volume"] == pytest.approx(math.log1p(100))

def test_flow_features_empty_and_missing_prev(tmp_path):
    conn = _conn(tmp_path)
    conn.execute("DELETE FROM kalshi_markets WHERE ticker='PREV'")
    f = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    assert f["flow_imb_open"] == 0.0 and f["flow_imb_3m"] == 0.0
    assert f["flow_vol_rate"] == 0.0 and f["flow_print_count"] == 0.0
    assert f["flow_vwap_dev"] == 0.0 and f["flow_last_dev"] == 0.0
    assert f["flow_last_age_s"] == 900.0
    assert f["flow_prev_imb_close"] == 0.0 and f["flow_prev_volume"] == 0.0
    assert all(isinstance(v, float) for v in f.values())

def test_flow_features_leak_guard(tmp_path):
    """Adding prints at/after t must not change any feature value."""
    conn = _conn(tmp_path)
    _print(conn, "CUR", OPEN + 30, 48, 10, "yes", "b1")
    before = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    _print(conn, "CUR", T + 1, 99, 500, "yes", "b2")
    _print(conn, "CUR", T + 300, 1, 500, "no", "b3")
    after = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    assert before == after

def test_flow_last_age_capped(tmp_path):
    conn = _conn(tmp_path)
    _print(conn, "CUR", OPEN + 1, 48, 10, "yes", "c1")
    f = flow.flow_features(conn, SERIES, "CUR", OPEN, OPEN + 940, MID)
    assert f["flow_last_age_s"] == 900.0

def test_flow_imb_3m_boundary_excluded(tmp_path):
    """A print at EXACTLY ts == t-180 is excluded from flow_imb_3m (strict >)
    but still counts in flow_imb_open and flow_print_count. Pins the strict
    inequality: a future > -> >= swap makes imb_3m 0.0 here and fails red."""
    conn = _conn(tmp_path)
    _print(conn, "CUR", T - 180, 50, 10, "no", "d1")   # exactly at 3m boundary: EXCLUDED
    _print(conn, "CUR", T - 60, 50, 10, "yes", "d2")   # inside 3m window
    f = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    # imb_open sees both: (10 yes - 10 no) / 20 = 0.0
    assert f["flow_imb_open"] == pytest.approx(0.0)
    assert f["flow_print_count"] == 2.0
    # imb_3m sees only d2: (10 - 0) / 10 = 1.0; a >= swap would give 0.0
    assert f["flow_imb_3m"] == pytest.approx(1.0)

def test_flow_prev_exists_but_printless_close_window(tmp_path):
    """Prev market row EXISTS and has prints, but none inside
    (close_ts-300, close_ts]: imb_close stays 0.0 while prev_volume still
    counts ALL its prints at ts <= close_ts. Distinct from deleted-row test."""
    import math
    conn = _conn(tmp_path)
    _print(conn, "PREV", PREV_CLOSE - 300, 55, 25, "yes", "e1")  # ts == close-300: window EXCLUDED (strict >)
    _print(conn, "PREV", PREV_CLOSE - 400, 45, 15, "no", "e2")   # well before window
    f = flow.flow_features(conn, SERIES, "CUR", OPEN, T, MID)
    assert f["flow_prev_imb_close"] == 0.0
    assert f["flow_prev_volume"] == pytest.approx(math.log1p(40))
