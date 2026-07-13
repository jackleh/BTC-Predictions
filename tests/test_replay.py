import json
import math
from btc_edge import replay, store
from btc_edge.config import Config

class StubModel:
    version = "vstub"
    train_end_ts = 0
    def __init__(self, p): self.p = p
    def predict_p_up(self, feats): return self.p

def _seed(tmp_path, result="yes"):
    conn = store.connect(str(tmp_path / "t.db"))
    mark = 1783868400  # 15-min aligned (2026-07-12 15:00 UTC)
    close_ts = mark + 900
    rows = [store.Candle("binance", mark - (60 - i) * 60, 100, 100, 100,
                         100 * math.exp(i / 1e4), 1) for i in range(61)]
    store.insert_candles(conn, rows)
    store.upsert_kalshi_market(conn, ticker="M1", series="KXBTC15M", open_ts=mark,
        close_ts=close_ts, strike=100.0, result=result, raw_json="{}")
    store.insert_kalshi_candles(conn, [("M1", mark + 60, 48, 52, 50, 10, None, None)])
    return conn

def test_replay_win(tmp_path):
    conn = _seed(tmp_path, result="yes")
    r = replay.run_replay(conn, StubModel(0.60), Config())
    assert r.trades == 1 and r.wins == 1
    # buys yes at 52; kelly sizing (defaults, bankroll cap 5% of $1000):
    # fee1=2, cost=54, kelly→60 contracts, cap 5000//54=92 → 60
    # fee(60@52)=ceil(0.07*60*.52*.48*100)=105; pnl=6000-3120-105=2775
    assert r.pnl_cents == 2775
    assert r.monthly_pnl == {"2026-07": 2775}
    assert r.brier_market is not None and r.brier_model is not None
    # single scored market -> span collapses to its own close_ts
    assert r.first_close_ts == r.last_close_ts == 1783868400 + 900

def test_replay_close_ts_span_is_min_max_of_scored_markets(tmp_path):
    conn = _seed(tmp_path, result="yes")
    # Second, later settled market so the span reflects min/max close_ts
    # across all scored markets, not just whichever happened to be last
    # written by a naive "always overwrite" implementation.
    mark2 = 1783868400 + 86400  # one day later, still 15-min aligned
    close_ts2 = mark2 + 900
    rows2 = [store.Candle("binance", mark2 - (60 - i) * 60, 100, 100, 100,
                          100 * math.exp(i / 1e4), 1) for i in range(61)]
    store.insert_candles(conn, rows2)
    store.upsert_kalshi_market(conn, ticker="M2", series="KXBTC15M", open_ts=mark2,
        close_ts=close_ts2, strike=100.0, result="yes", raw_json="{}")
    store.insert_kalshi_candles(conn, [("M2", mark2 + 60, 48, 52, 50, 10, None, None)])
    r = replay.run_replay(conn, StubModel(0.60), Config())
    assert r.brier_model is not None  # both markets reached scoring
    assert r.first_close_ts == 1783868400 + 900
    assert r.last_close_ts == close_ts2

def test_replay_no_leakage_and_skips(tmp_path):
    conn = _seed(tmp_path)
    m = StubModel(0.60)
    m.train_end_ts = 2_000_000_000  # after the market → excluded
    r = replay.run_replay(conn, m, Config())
    assert r.trades == 0

def test_replay_skip_reasons(tmp_path):
    conn = _seed(tmp_path)
    conn.execute("DELETE FROM kalshi_candles")
    conn.commit()
    r = replay.run_replay(conn, StubModel(0.60), Config())
    assert r.skipped.get("no_quote") == 1

def test_replay_skips_stale_price_archive(tmp_path):
    # recent_closes filters only ts<=end_ts, so when the price archive ends
    # before mark_ts it still returns the latest 61 (stale) rows. The guard
    # must notice the window doesn't reach mark_ts and skip as no_price_data
    # instead of scoring out-of-date features.
    conn = _seed(tmp_path)
    mark = 1783868400
    # Truncate the archive 5 minutes short of mark_ts...
    conn.execute("DELETE FROM candles WHERE ts > ?", (mark - 300,))
    # ...but extend it backwards so a full, contiguous, gapless 61-row window
    # still exists (ending at mark-300). len(closes)==61 alone would accept
    # it, and build_features would succeed on it — only the
    # closes[-1][0]==mark_ts staleness check stands between these out-of-date
    # features and a scored trade.
    rows = [store.Candle("binance", mark - 3600 - i * 60, 100, 100, 100, 100.0, 1)
            for i in range(1, 6)]
    store.insert_candles(conn, rows)
    conn.commit()
    r = replay.run_replay(conn, StubModel(0.60), Config())
    assert r.trades == 0
    assert r.skipped.get("no_price_data") == 1

def test_replay_excludes_boundary_market_used_in_training(tmp_path):
    # This market's mark_ts (1783868400) is the feature timestamp whose
    # label the model's isotonic calibrator was fit on last (train_end_ts).
    # close_ts (1783869300) > train_end_ts passes a naive filter, but the
    # market must still be excluded: replaying it re-scores a data point
    # the model already trained on, not an out-of-sample one.
    conn = _seed(tmp_path)
    m = StubModel(0.60)
    m.train_end_ts = 1783868400
    r = replay.run_replay(conn, m, Config())
    assert r.trades == 0
