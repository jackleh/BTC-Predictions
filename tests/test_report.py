from btc_edge import report
from btc_edge.replay import ReplayResult

def _paper(days=15, settled=310, pnl=5000, bm=0.24, bk=0.25):
    return {"days": days, "settled": settled, "wins": 160, "pnl_cents": pnl,
            "brier_model": bm, "brier_market": bk, "gaps": 2, "daily": []}

def _replay(months_pnl):
    r = ReplayResult()
    r.monthly_pnl = months_pnl
    r.pnl_cents = sum(months_pnl.values())
    r.trades = 100
    r.brier_model, r.brier_market = 0.24, 0.25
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

def test_gate_fails_on_two_months():
    g = report.evaluate_gate(_paper(), _replay({"2026-05": 300, "2026-06": 50}))
    assert not g["track_a_pass"] and not g["overall"]

def test_gate_fails_on_negative_paper():
    g = report.evaluate_gate(_paper(pnl=-100),
                             _replay({"2026-04": 1, "2026-05": 1, "2026-06": 1}))
    assert not g["track_b_pass"]

def test_render_contains_key_lines():
    text = report.render(_paper())
    assert "P&L" in text and "Brier" in text and "gaps" in text.lower()
