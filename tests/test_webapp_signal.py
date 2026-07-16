import dataclasses

import pytest

from btc_edge import store, webapp
from btc_edge.config import Config
from btc_edge.webapp import _size_side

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
    assert body["gate"] == {"passed": False, "mode": "paper", "env": "prod"}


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


def test_signal_includes_model_version_from_matched_prediction_row(tmp_path):
    c = _fresh_app(tmp_path).test_client()
    body = c.get("/api/signal?bankroll=1000&fraction=0.25&flat=50").get_json()
    assert body["model_version"] == "v2"  # _make_app inserts predictions with model_version="v2"


# --- _size_side bankroll-pct cap parity (FIX 3): mirrors decision.size_for's
# two caps (max_contracts, max_bankroll_pct of bankroll at this price+fee).
# Hand-verified via python -c against decision.kelly_contracts directly.

def test_size_side_bankroll_cap_not_binding():
    # bankroll $1000 (100000c), maker no@53 fee0, p=0.60:
    # kelly_contracts(0.60, 53, 0, 100000, 0.25) == 70.
    # bankroll cap = int(0.05*100000)//53 = 5000//53 = 94 -- looser than the
    # kelly stake, so it doesn't bind and capped_by stays None.
    r = _size_side(p_side=0.60, price_cents=53, fee_cents=0, bankroll_cents=100_000,
                   fraction=0.25, max_contracts=100, max_bankroll_pct=0.05)
    assert r["contracts"] == 70
    assert r["capped_by"] is None


def test_size_side_capped_by_max_contracts_when_it_is_the_tighter_cap():
    # p=0.90@20 fee0: f*=0.875 -> stake 21875c -> kelly_contracts == 1093
    # (verified via python -c). bankroll $1000 (100000c) -> bankroll cap =
    # int(0.05*100000)//20 = 5000//20 = 250. min(max_contracts=100, cap=250)
    # is max_contracts, and 1093 > 100, so capped_by="max_contracts", contracts=100.
    r = _size_side(p_side=0.90, price_cents=20, fee_cents=0, bankroll_cents=100_000,
                   fraction=0.25, max_contracts=100, max_bankroll_pct=0.05)
    assert r["contracts"] == 100
    assert r["capped_by"] == "max_contracts"


def test_size_side_capped_by_max_bankroll_pct_when_it_is_the_tighter_cap():
    # Same p=0.90@20 fee0, smaller bankroll ($200 = 20000c): kelly_contracts(0.90,
    # 20, 0, 20000, 0.25) == 218 (verified via python -c), still well above the
    # bankroll cap = int(0.05*20000)//20 = 1000//20 = 50, which is also tighter
    # than max_contracts=100, so capped_by="max_bankroll_pct", contracts=50.
    r = _size_side(p_side=0.90, price_cents=20, fee_cents=0, bankroll_cents=20_000,
                   fraction=0.25, max_contracts=100, max_bankroll_pct=0.05)
    assert r["contracts"] == 50
    assert r["capped_by"] == "max_bankroll_pct"


def test_signal_carries_risk_status_even_when_stale(tmp_path):
    # Stale by age, but the risk block must still show cap/usage/halted.
    app = _make_app(
        tmp_path, close_ts=FIXED_NOW + 540, quote_ts=FIXED_NOW - 10,
        p_up=0.40, decided="rest_no", created_ts=FIXED_NOW - 120)
    conn = store.connect(app.config["BTC_CFG"].db_path)
    pid = store.insert_prediction(conn, mark_ts=FIXED_NOW - 900, ticker="OLD",
        p_up=0.5, baseline_p=0.5, strike=1.0, typical_move_bps=1.0,
        features_json="{}", model_version="v", decided="skip", reason="x")
    tid = store.insert_trade(conn, prediction_id=pid, ticker="OLD", mode="paper",
        side="no", contracts=10, price_cents=50, fee_cents=0, ts=FIXED_NOW - 60)
    store.settle_trade(conn, tid, "yes", -6000)  # beyond the 5000c default cap
    conn.close()
    data = app.test_client().get("/api/signal").get_json()
    assert data["stale"] is True
    assert data["risk"]["max_daily_loss_cents"] == 5000
    assert data["risk"]["daily_loss_cents_today"] == -6000
    assert data["risk"]["halted"] is True
    assert data["risk"]["mode"] == "paper"
    assert data["risk"]["off_book_trades_today"] == 0


def test_signal_risk_not_halted_when_within_cap(tmp_path):
    app = _fresh_app(tmp_path)
    data = app.test_client().get("/api/signal").get_json()
    assert data["stale"] is False
    assert data["risk"] == {"max_daily_loss_cents": 5000,
                            "daily_loss_cents_today": 0,
                            "max_consecutive_losses": 6, "consecutive_losses": 0,
                            "halted": False,
                            "off_book_trades_today": 0, "mode": "paper"}

def test_signal_fresh_from_position_held_row(tmp_path):
    # The continuous-evaluation heartbeat rows (skip/position_held, skip/resting)
    # count as fresh model views for the signal page.
    app = _make_app(
        tmp_path, close_ts=FIXED_NOW + 540, quote_ts=FIXED_NOW - 10,
        p_up=0.40, decided="skip", created_ts=FIXED_NOW - 10,
        reason="position_held")
    data = app.test_client().get("/api/signal").get_json()
    assert data["stale"] is False
    assert data["p_hat"] == 0.40
