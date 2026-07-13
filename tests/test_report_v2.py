import pytest
from btc_edge import report, store

def test_fill_quality_counts(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    a = store.insert_paper_order(conn, prediction_id=1, ticker="M", side="yes",
                                 price_cents=47, contracts=10, placed_ts=100)
    store.record_order_fill(conn, a, 10, 130)
    b = store.insert_paper_order(conn, prediction_id=1, ticker="M", side="no",
                                 price_cents=40, contracts=5, placed_ts=100)
    store.cancel_paper_order(conn, b, 140)
    store.insert_paper_order(conn, prediction_id=1, ticker="M", side="yes",
                             price_cents=45, contracts=5, placed_ts=150)
    fq = report.fill_quality(conn)
    assert (fq["placed"], fq["filled"], fq["cancelled"], fq["open"]) == (3, 1, 1, 1)
    assert abs(fq["fill_rate"] - 1 / 3) < 1e-9

def test_render_includes_fill_section_when_present(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    store.insert_paper_order(conn, prediction_id=1, ticker="M", side="yes",
                             price_cents=47, contracts=10, placed_ts=100)
    s = report.paper_summary(conn)
    s["fill_quality"] = report.fill_quality(conn)
    out = report.render(s)
    assert "fill" in out.lower()
    # No fills yet -> avg_fill_vs_mid_cents is None -> rendered as "n/a",
    # never the "Nonec" artifact of formatting None with a unit suffix.
    assert "n/a" in out and "Nonec" not in out

def _pred(conn, *, mark_ts, p_up, decided="rest_yes"):
    return store.insert_prediction(
        conn, mark_ts=mark_ts, ticker="M", p_up=p_up, baseline_p=0.5, strike=100.0,
        typical_move_bps=10.0, features_json="{}", model_version="v2",
        decided=decided, reason="")

def _settled(conn, *, pid, ts, side, price_cents, result, pnl_cents):
    tid = store.insert_trade(
        conn, prediction_id=pid, ticker="M", mode="paper", side=side,
        contracts=1, price_cents=price_cents, fee_cents=0, ts=ts)
    store.settle_trade(conn, tid, result, pnl_cents)

def test_minute_brier_buckets_by_minute_since_prediction_mark(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    # Trade 1: order's prediction placed at mark_ts=1000, filled/settled at
    # ts=1060 -> minute = (1060-1000)//60 = 1. YES side, p_up=0.6, result yes
    # -> won. p_model = 0.6, sq = (0.6-1)^2 = 0.16.
    pid1 = _pred(conn, mark_ts=1000, p_up=0.6)
    _settled(conn, pid=pid1, ts=1060, side="yes", price_cents=52,
            result="yes", pnl_cents=47)
    # Trade 2: prediction placed at mark_ts=2000, settled at ts=2180 ->
    # minute = (2180-2000)//60 = 3. NO side, p_up=0.3, result yes -> loss.
    # p_model = 1-0.3 = 0.7, sq = (0.7-0)^2 = 0.49.
    pid2 = _pred(conn, mark_ts=2000, p_up=0.3)
    _settled(conn, pid=pid2, ts=2180, side="no", price_cents=54,
            result="yes", pnl_cents=-54)
    # Trade 3: a v1-style TAKER trade (decided="buy_yes") settled at what
    # would be minute 5 -- must be EXCLUDED: minute_brier is maker-only
    # (rest_%-originated trades), matching fill_quality's convention, since
    # it renders under the "fill quality (maker orders)" header.
    pid3 = _pred(conn, mark_ts=3000, p_up=0.9, decided="buy_yes")
    _settled(conn, pid=pid3, ts=3300, side="yes", price_cents=60,
            result="no", pnl_cents=-60)
    mb = report.minute_brier(conn)
    assert mb["overall"] == pytest.approx((0.16 + 0.49) / 2)
    assert mb["by_minute"][1] == {"n": 1, "brier": pytest.approx(0.16)}
    assert mb["by_minute"][3] == {"n": 1, "brier": pytest.approx(0.49)}
    assert 5 not in mb["by_minute"] and len(mb["by_minute"]) == 2

def test_minute_brier_none_when_no_settled_trades(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    assert report.minute_brier(conn) is None
    # Only v1 taker trades settled -> still None (no maker-originated data).
    pid = _pred(conn, mark_ts=1000, p_up=0.6, decided="buy_yes")
    _settled(conn, pid=pid, ts=1060, side="yes", price_cents=52,
            result="yes", pnl_cents=47)
    assert report.minute_brier(conn) is None
