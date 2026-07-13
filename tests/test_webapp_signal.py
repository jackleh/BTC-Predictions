import dataclasses

import pytest

from btc_edge import store, webapp
from btc_edge.config import Config

FIXED_NOW = 1_800_000_000
TICKER = "KXBTC15M-26JUL13TEST"


def _make_app(tmp_path, *, close_ts, quote_ts, p_up, decided, created_ts, reason=None,
             with_quote=True):
    """Seed a tmp DB with a market/quote/prediction triple and return a wired app.

    open_ts is derived from close_ts using the default horizon (15 min = 900s), and
    the prediction's mark_ts is pinned to that open_ts (interval-open consistency,
    per the brief's Step 1 fixture note).

    with_quote=False skips seeding a quotes row entirely, for the "no quotes row for
    the ticker" staleness case.
    """
    db = str(tmp_path / "t.db")
    conn = store.connect(db)
    open_ts = close_ts - 900
    store.upsert_kalshi_market(
        conn, ticker=TICKER, series="KXBTC15M", open_ts=open_ts, close_ts=close_ts,
        strike=118250.5, result=None, raw_json="{}")
    if with_quote:
        store.insert_quote(conn, store.Quote(
            ticker=TICKER, ts=quote_ts, yes_bid=47, yes_ask=48, no_bid=52, no_ask=53,
            yes_bid_qty=250, no_bid_qty=90))
    # Raw INSERT (not store.insert_prediction) because that helper hardcodes
    # created_ts=time.time(); the staleness fixtures need a controlled created_ts.
    conn.execute(
        """INSERT INTO predictions(mark_ts,ticker,p_up,baseline_p,strike,typical_move_bps,
           features,model_version,decided,reason,created_ts)
           VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (open_ts, TICKER, p_up, 0.5, 118250.5, 15.0, "{}", "v2", decided, reason, created_ts))
    conn.commit()
    conn.close()
    cfg = dataclasses.replace(Config(), db_path=db)
    app = webapp.create_app(cfg, now_fn=lambda: FIXED_NOW)
    app.testing = True
    return app


def _fresh_app(tmp_path):
    return _make_app(
        tmp_path, close_ts=FIXED_NOW + 540, quote_ts=FIXED_NOW - 10,
        p_up=0.40, decided="rest_no", created_ts=FIXED_NOW - 10)


def test_signal_fresh_buy_no_action_and_edge(tmp_path):
    c = _fresh_app(tmp_path).test_client()
    r = c.get("/api/signal?bankroll=1000&fraction=0.25&flat=50")
    assert r.status_code == 200
    body = r.get_json()
    assert body["stale"] is False
    assert body["p_hat"] == pytest.approx(0.40)
    assert body["ticker"] == TICKER
    assert body["quote"] == {
        "yes_bid": 47, "yes_ask": 48, "no_bid": 52, "no_ask": 53,
        "yes_bid_qty": 250, "no_bid_qty": 90,
    }
    assert body["signal"]["action"] == "buy_no"


def test_signal_kelly_maker_sizing_hand_math(tmp_path):
    c = _fresh_app(tmp_path).test_client()
    body = c.get("/api/signal?bankroll=1000&fraction=0.25&flat=50").get_json()
    maker = body["sizing"]["maker"]
    assert maker["side"] == "no"
    assert maker["price"] == 53  # min(no_bid 52 + 1, 99)
    assert maker["contracts"] == 70
    assert maker["cost_cents"] == 70 * 53
    assert maker["capped_by"] is None


def test_signal_kelly_taker_sizing_hand_math(tmp_path):
    c = _fresh_app(tmp_path).test_client()
    body = c.get("/api/signal?bankroll=1000&fraction=0.25&flat=50").get_json()
    taker = body["sizing"]["taker"]
    assert taker["side"] == "no"
    assert taker["price"] == 53  # ask_no
    assert taker["fee"] == 2  # taker_fee_cents(1, 53)
    assert taker["contracts"] == 50
    assert taker["cost_cents"] == 50 * 55
    assert taker["capped_by"] is None


def test_signal_flat_sizing_hand_math(tmp_path):
    c = _fresh_app(tmp_path).test_client()
    body = c.get("/api/signal?bankroll=1000&fraction=0.25&flat=50").get_json()
    assert body["sizing"]["flat"]["contracts"] == 94  # 5000 // 53, capped by 100


def test_signal_stale_when_prediction_aged(tmp_path):
    app = _make_app(
        tmp_path, close_ts=FIXED_NOW + 540, quote_ts=FIXED_NOW - 10,
        p_up=0.40, decided="rest_no", created_ts=FIXED_NOW - 120)
    c = app.test_client()
    r = c.get("/api/signal?bankroll=1000&fraction=0.25&flat=50")
    assert r.status_code == 200
    body = r.get_json()
    assert body["stale"] is True
    assert "signal" not in body


def test_signal_no_data_is_stale_and_does_not_crash(tmp_path):
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db)
    app = webapp.create_app(cfg, now_fn=lambda: FIXED_NOW)
    app.testing = True
    r = app.test_client().get("/api/signal")
    assert r.status_code == 200
    body = r.get_json()
    assert body["stale"] is True
    assert "signal" not in body


def test_signal_reports_gate_and_mode(tmp_path):
    c = _fresh_app(tmp_path).test_client()
    body = c.get("/api/signal?bankroll=1000&fraction=0.25&flat=50").get_json()
    assert body["gate"] == {"passed": False, "mode": "paper"}


def test_signal_stale_when_market_interval_already_closed(tmp_path):
    # Prediction and quote are both fresh by age (created/quoted 10s ago, well under
    # the 60s staleness threshold), but the market's own interval has already ended
    # (now >= close_ts) -- must still report stale.
    app = _make_app(
        tmp_path, close_ts=FIXED_NOW - 10, quote_ts=FIXED_NOW - 10,
        p_up=0.40, decided="rest_no", created_ts=FIXED_NOW - 10)
    c = app.test_client()
    r = c.get("/api/signal?bankroll=1000&fraction=0.25&flat=50")
    assert r.status_code == 200
    body = r.get_json()
    assert body["stale"] is True
    assert "signal" not in body


def test_signal_stale_when_no_quote_row_for_ticker(tmp_path):
    # Prediction and market are both fresh, but no quotes row exists at all for the
    # ticker -- must still report stale rather than crashing on a None quote.
    app = _make_app(
        tmp_path, close_ts=FIXED_NOW + 540, quote_ts=FIXED_NOW - 10,
        p_up=0.40, decided="rest_no", created_ts=FIXED_NOW - 10, with_quote=False)
    c = app.test_client()
    r = c.get("/api/signal?bankroll=1000&fraction=0.25&flat=50")
    assert r.status_code == 200
    body = r.get_json()
    assert body["stale"] is True
    assert "signal" not in body
