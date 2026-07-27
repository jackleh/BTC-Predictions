import sqlite3

import pytest

from analysis.regime import extract

AS_OF = 1785189134  # new Track B epoch instant -- freezes every window below
MODEL = "v202607142217"
DB = "data/btc_edge.db"


@pytest.fixture(scope="module")
def conn():
    return extract.connect_ro(DB)


def test_connect_is_readonly(conn):
    with pytest.raises(sqlite3.OperationalError):
        conn.execute("CREATE TABLE _scratch(x)")


def test_calibration_rows_score_correctly(conn):
    rows = extract.load_calibration(conn, MODEL, AS_OF)
    assert len(rows) > 800  # ~1,042 markets existed at recon time
    # squared errors must be consistent with p/outcome on every row
    for r in rows:
        assert r["outcome"] in (0.0, 1.0)
        assert abs(r["sq_model"] - (r["p_up"] - r["outcome"]) ** 2) < 1e-12
        assert abs(r["sq_market"] - (r["market_mid"] - r["outcome"]) ** 2) < 1e-12
        assert 0.0 < r["market_mid"] < 1.0
        assert "vol_15m" in r and "delta_bps" in r and "dow" in r
    # one row per ticker (first-eval only)
    tickers = [r["ticker"] for r in rows]
    assert len(tickers) == len(set(tickers))


def test_calibration_matches_independent_sql(conn):
    rows = extract.load_calibration(conn, MODEL, AS_OF)
    n = conn.execute(
        """SELECT COUNT(*) c FROM (
             SELECT p.ticker FROM predictions p
             JOIN kalshi_markets m ON m.ticker=p.ticker
             WHERE p.model_version=? AND m.result IN ('yes','no')
               AND p.mark_ts < ? AND p.features IS NOT NULL
             GROUP BY p.ticker)""", (MODEL, AS_OF)).fetchone()["c"]
    assert len(rows) == n


def test_trades_reconcile_with_direct_sums(conn):
    trades = extract.load_trades(conn, AS_OF)
    inc = [t for t in trades if t["book"] == "incumbent"]
    # independent SQL total for the incumbent, same bound
    row = conn.execute(
        """SELECT COUNT(*) c, SUM(t.pnl_cents) s FROM trades t
           JOIN predictions p ON p.id=t.prediction_id
           WHERE t.status='settled' AND t.mode='paper' AND t.on_book=1
             AND t.ts < ?""", (AS_OF,)).fetchone()
    assert len(inc) == row["c"]
    assert sum(t["pnl_cents"] for t in inc) == row["s"]
    # every trade classifies as exactly one path, and paths partition the total
    assert all(t["path"] in ("maker", "taker") for t in trades)
    maker = sum(t["pnl_cents"] for t in inc if t["path"] == "maker")
    taker = sum(t["pnl_cents"] for t in inc if t["path"] == "taker")
    assert maker + taker == row["s"]


def test_trades_include_challenger_books(conn):
    trades = extract.load_trades(conn, AS_OF)
    books = {t["book"] for t in trades}
    assert "incumbent" in books
    assert any(b.startswith("v2-mm") for b in books)
