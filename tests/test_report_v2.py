import pytest
from btc_edge import report, store

def _paper(days=15, settled=10, pnl_cents=100, brier_model=0.10, brier_market=0.20):
    """Helper to create a paper summary dict for gate testing."""
    return {
        "days": days,
        "settled": settled,
        "wins": 5,
        "pnl_cents": pnl_cents,
        "brier_model": brier_model,
        "brier_market": brier_market,
        "gaps": 0,
        "daily": [],
        "mkt_score_fallbacks": 0,
        "off_book_settled": 0,
    }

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

def test_paper_summary_rest_trade_scores_against_quote_mid(tmp_path):
    # FIX 1: a rest_%-originated trade's price_cents is OUR model-derived
    # limit price, not a market observation -- it can be stale by the time
    # the order actually fills (first live fill was -8.5c vs mid), so
    # scoring brier_market against it systematically flatters the model on
    # the b_brier_ok gate criterion. For rest_% trades, brier_market must
    # instead use the quotes-table mid nearest the trade's ts (within +/-90s),
    # side-adjusted.
    conn = store.connect(str(tmp_path / "t.db"))
    ts = 1_750_000_000
    pid = _pred(conn, mark_ts=ts - 100, p_up=0.4, decided="rest_no")
    _settled(conn, pid=pid, ts=ts, side="no", price_cents=56,
            result="no", pnl_cents=44)  # won: side=no, result=no
    # Quote 30s before the fill: mid = (47+48)/200 = 0.475 -> no-side p_mkt
    # = 1 - 0.475 = 0.525 (hand-checked in the fix spec).
    store.insert_quote(conn, store.Quote("M", ts - 30, 47, 48, 52, 53))
    s = report.paper_summary(conn)
    # p_model = 1 - p_up = 0.6 (no side); won -> sq_m = (0.6-1)^2 = 0.16
    assert s["brier_model"] == pytest.approx(0.16)
    # p_mkt = 0.525; won -> sq_k = (0.525-1)^2 = 0.225625
    assert s["brier_market"] == pytest.approx(0.225625)
    assert s["mkt_score_fallbacks"] == 0

def test_paper_summary_rest_trade_falls_back_without_nearby_quote(tmp_path):
    # No quotes row at all within +/-90s -> falls back to the pre-fix
    # price_cents/100 behavior, and the fallback is counted so it stays
    # visible rather than silently reintroducing the bias.
    conn = store.connect(str(tmp_path / "t.db"))
    ts = 1_750_000_000
    pid = _pred(conn, mark_ts=ts - 100, p_up=0.4, decided="rest_no")
    _settled(conn, pid=pid, ts=ts, side="no", price_cents=56,
            result="no", pnl_cents=44)
    s = report.paper_summary(conn)
    assert s["brier_market"] == pytest.approx((0.56 - 1.0) ** 2)
    assert s["mkt_score_fallbacks"] == 1

def test_paper_summary_non_rest_trade_unaffected_by_quote_mid_fix(tmp_path):
    # Non-maker (taker) trades must keep scoring against price_cents/100
    # directly -- the quote-mid fix is scoped to rest_%-originated trades
    # only, even when a quote happens to exist nearby.
    conn = store.connect(str(tmp_path / "t.db"))
    ts = 1_750_000_000
    pid = _pred(conn, mark_ts=ts - 100, p_up=0.4, decided="buy_no")
    _settled(conn, pid=pid, ts=ts, side="no", price_cents=56,
            result="no", pnl_cents=44)
    store.insert_quote(conn, store.Quote("M", ts - 30, 10, 11, 89, 90))
    s = report.paper_summary(conn)
    assert s["brier_market"] == pytest.approx((0.56 - 1.0) ** 2)
    assert s["mkt_score_fallbacks"] == 0

def test_paper_summary_excludes_off_book_from_money_record(tmp_path):
    from btc_edge import report, store
    conn = store.connect(str(tmp_path / "t.db"))
    pid = store.insert_prediction(conn, mark_ts=900, ticker="M", p_up=0.6,
        baseline_p=0.5, strike=1.0, typical_move_bps=1.0, features_json="{}",
        model_version="v", decided="rest_yes", reason="")
    a = store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper",
        side="yes", contracts=10, price_cents=52, fee_cents=0, ts=1000)
    store.settle_trade(conn, a, "yes", 480)
    b = store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper",
        side="yes", contracts=10, price_cents=52, fee_cents=0, ts=2000, on_book=0)
    store.settle_trade(conn, b, "no", -520)
    s = report.paper_summary(conn)
    assert s["settled"] == 1                # off-book excluded from money record
    assert s["pnl_cents"] == 480
    assert s["off_book_settled"] == 1       # visible, not hidden

def test_model_record_summary_includes_off_book(tmp_path):
    from btc_edge import report, store
    conn = store.connect(str(tmp_path / "t.db"))
    pid = store.insert_prediction(conn, mark_ts=900, ticker="M", p_up=0.6,
        baseline_p=0.5, strike=1.0, typical_move_bps=1.0, features_json="{}",
        model_version="v", decided="rest_yes", reason="")
    a = store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper",
        side="yes", contracts=10, price_cents=52, fee_cents=0, ts=1000)
    store.settle_trade(conn, a, "yes", 480)
    b = store.insert_trade(conn, prediction_id=pid, ticker="M", mode="paper",
        side="yes", contracts=10, price_cents=52, fee_cents=0, ts=2000, on_book=0)
    store.settle_trade(conn, b, "no", -520)
    s = report.model_record_summary(conn)
    assert s["settled"] == 2 and s["wins"] == 1          # both books counted
    assert s["pnl_cents"] == -40                          # 480 - 520
    assert (s["on_book_settled"], s["off_book_settled"]) == (1, 1)
    # brier over both: side yes p=0.6; won then lost -> ((0.6-1)^2+(0.6-0)^2)/2 = 0.26
    assert abs(s["brier_model"] - 0.26) < 1e-9

def test_model_record_summary_empty(tmp_path):
    from btc_edge import report, store
    conn = store.connect(str(tmp_path / "t.db"))
    s = report.model_record_summary(conn)
    assert s["settled"] == 0 and s["brier_model"] is None

def test_gate_track_a_uses_traded_subset_brier():
    from btc_edge import report
    from btc_edge.replay_v2 import ReplayResult
    r = ReplayResult()
    r.fill_mode = "prints"  # Mark as v2 replay
    r.pnl_cents = 1000
    r.first_close_ts, r.last_close_ts = 0, 91 * 86400
    r.monthly_pnl = {"2026-05": 500, "2026-06": 500}
    r.n_traded, r.brier_traded_model, r.brier_traded_price = 200, 0.20, 0.22
    r.brier_model, r.brier_market = 0.30, 0.20   # all-quoted WORSE: must not matter now
    g = report.evaluate_gate(_paper(days=15, settled=310), r)
    assert g["track_a_pass"] is True

def test_gate_track_a_fails_without_trades():
    from btc_edge import report
    from btc_edge.replay_v2 import ReplayResult
    r = ReplayResult()
    r.fill_mode = "prints"  # Mark as v2 replay
    r.pnl_cents = 1000
    r.first_close_ts, r.last_close_ts = 0, 91 * 86400
    g = report.evaluate_gate(_paper(), r)
    assert g["track_a_pass"] is False
    assert any("traded-subset" in s for s in g["reasons"])
