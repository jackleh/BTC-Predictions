import pytest
from btc_edge import report, store
from btc_edge.replay import ReplayResult

def _paper(days=15, settled=310, pnl=5000, bm=0.24, bk=0.25):
    return {"days": days, "settled": settled, "wins": 160, "pnl_cents": pnl,
            "brier_model": bm, "brier_market": bk, "gaps": 2, "daily": []}

def _replay(months_pnl, span_days=100):
    r = ReplayResult()
    r.monthly_pnl = months_pnl
    r.pnl_cents = sum(months_pnl.values())
    r.trades = 100
    r.brier_model, r.brier_market = 0.24, 0.25
    r.first_close_ts = 1_778_000_000
    r.last_close_ts = r.first_close_ts + span_days * 86400
    return r

def test_gate_all_pass_strong():
    g = report.evaluate_gate(_paper(days=8, settled=160),
                             _replay({"2026-04": 100, "2026-05": 200, "2026-06": 50}))
    assert g["track_a_pass"] and g["track_a_strong"]
    assert g["track_b_required_days"] == 7
    assert g["track_b_pass"] and g["overall"]

def test_gate_weak_a_needs_full_paper():
    g = report.evaluate_gate(_paper(days=8, settled=160),
                             _replay({"2026-04": -100, "2026-05": 300, "2026-06": 50}))
    assert g["track_a_pass"] and not g["track_a_strong"]
    assert g["track_b_required_days"] == 14
    assert not g["track_b_pass"] and not g["overall"]

def test_gate_fails_on_short_replay_span():
    # Span-based check: two monthly buckets straddling only ~60 days of
    # coverage is still < 90 days, so track A must fail even though
    # len(monthly_pnl) would have passed the old "≥3 buckets" rule's cousin.
    g = report.evaluate_gate(_paper(),
                             _replay({"2026-05": 300, "2026-06": 50}, span_days=60))
    assert not g["track_a_pass"] and not g["overall"]

def test_gate_fails_on_negative_paper():
    g = report.evaluate_gate(_paper(pnl=-100),
                             _replay({"2026-04": 1, "2026-05": 1, "2026-06": 1}))
    assert not g["track_b_pass"]

def test_render_contains_key_lines():
    text = report.render(_paper())
    assert "P&L" in text and "Brier" in text and "gaps" in text.lower()

def _settled_paper_trade(conn, *, ts, p_up, side, price_cents, result, pnl_cents):
    pid = store.insert_prediction(
        conn, mark_ts=ts, ticker="T", p_up=p_up, baseline_p=0.5, strike=100.0,
        typical_move_bps=10.0, features_json="{}", model_version="v1",
        decided="trade", reason="")
    tid = store.insert_trade(
        conn, prediction_id=pid, ticker="T", mode="paper", side=side,
        contracts=1, price_cents=price_cents, fee_cents=1, ts=ts)
    store.settle_trade(conn, tid, result, pnl_cents)

def test_paper_summary_brier_semantics(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    ts1 = 1_750_000_000
    ts2 = ts1 + 60_000  # 60000 s apart -> 0.6944... days, unrounded
    # (a) YES side, p_up=0.6, entry 52c, result yes -> win.
    _settled_paper_trade(conn, ts=ts1, p_up=0.6, side="yes", price_cents=52,
                         result="yes", pnl_cents=47)
    # (b) NO side, p_up=0.3 (side prob 0.7), entry 54c (NO price, already
    # the market's probability of our side), result yes -> loss.
    _settled_paper_trade(conn, ts=ts2, p_up=0.3, side="no", price_cents=54,
                         result="yes", pnl_cents=-55)
    s = report.paper_summary(conn)
    assert s["settled"] == 2 and s["wins"] == 1
    assert s["pnl_cents"] == 47 - 55
    # model: ((0.6-1)^2 + (0.7-0)^2)/2 ; market: ((0.52-1)^2 + (0.54-0)^2)/2
    assert s["brier_model"] == pytest.approx(0.325)
    assert s["brier_market"] == pytest.approx(0.261)
    assert s["days"] == pytest.approx(60_000 / 86400)  # unrounded span
    assert s["gaps"] == 0
