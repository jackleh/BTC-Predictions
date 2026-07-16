from btc_edge.config import Config
from btc_edge.decision import RiskState, decide, kelly_contracts
from btc_edge.store import Quote

CFG = Config()  # defaults: min_ev 2¢, kelly on, fraction 0.25, bankroll $1000
Q = Quote("M", 0, yes_bid=48, yes_ask=52, no_bid=46, no_ask=54)

def test_no_edge_skips():
    d = decide(0.53, Q, CFG, RiskState())
    assert d.action == "skip" and d.reason == "no_edge"
    # p=0.53: ev_yes = 53 - 52 - 2 = -1¢ < 2¢

def test_yes_edge_trades():
    d = decide(0.60, Q, CFG, RiskState())
    # ev_yes = 60 - 52 - 2 = 6¢ ≥ 2¢
    assert d.action == "buy_yes" and d.price_cents == 52
    assert d.ev_cents == 6.0 and d.contracts > 0

def test_no_side_edge():
    d = decide(0.38, Q, CFG, RiskState())
    # ev_no = 62 - 54 - 2 = 6¢
    assert d.action == "buy_no" and d.price_cents == 54

def test_high_price_band_raises_taker_threshold():
    import dataclasses as dc
    # Tight book around 70c so the spread check passes: yes 69/70.
    q_hi = Quote("M", 0, yes_bid=69, yes_ask=70, no_bid=30, no_ask=31)
    # p=0.75: ev_yes = 75 - 70 - fee(1@70)=2 -> 3c. Plain min_ev 2c trades...
    base = decide(0.75, q_hi, CFG, RiskState())
    assert base.action == "buy_yes"
    # ...but with the 60c band requiring +4c extra (threshold 6c), it skips.
    cfg = dc.replace(CFG, high_price_cents=60, high_price_extra_margin_cents=4.0)
    d = decide(0.75, q_hi, cfg, RiskState())
    assert d.action == "skip" and d.reason == "no_edge"
    # Below the band edge the extra does not apply: yes@52 keeps trading.
    assert decide(0.60, Q, cfg, RiskState()).action == "buy_yes"

def test_halts_and_killswitch():
    assert decide(0.60, Q, CFG, RiskState(killswitch=True)).reason == "killswitch"
    assert decide(0.60, Q, CFG, RiskState(daily_loss_cents=-5000)).reason == "daily_loss_halt"
    assert decide(0.60, Q, CFG, RiskState(consecutive_losses=6)).reason == "consec_loss_halt"

def test_wide_spread_skips():
    wide = Quote("M", 0, yes_bid=40, yes_ask=60, no_bid=40, no_ask=60)
    assert decide(0.70, wide, CFG, RiskState()).reason == "wide_or_empty_book"

def test_kelly_math():
    # p=0.6, cost=54¢ (52+2 fee): b=46/54; f*=(0.6*b-0.4)/b=0.6-0.4*54/46≈0.1304
    # stake=0.1304*0.25*100000≈3261¢ → 3261//54 = 60 contracts
    assert kelly_contracts(0.6, 52, 2, 100_000, 0.25) == 60
    assert kelly_contracts(0.5, 52, 2, 100_000, 0.25) == 0  # negative edge → 0

def test_flat_sizing_toggle():
    import dataclasses
    flat_cfg = dataclasses.replace(CFG, kelly_sizing=False, flat_contracts=7)
    d = decide(0.60, Q, flat_cfg, RiskState())
    assert d.contracts == 7

def test_degenerate_book_skips():
    dead = Quote("M", 0, yes_bid=100, yes_ask=100, no_bid=0, no_ask=0)
    assert decide(0.4, dead, CFG, RiskState()).reason == "wide_or_empty_book"

def test_degenerate_no_ask_skips_not_crashes():
    # NO side favored (p_up=0.30) but no_ask=0 is degenerate: ineligible, must
    # skip (not crash with ZeroDivisionError in sizing at cost 0).
    q = Quote("M", 0, yes_bid=46, yes_ask=52, no_bid=44, no_ask=0)
    d = decide(0.30, q, CFG, RiskState())
    assert d.action == "skip"

def test_one_sided_book_still_trades_valid_side():
    # no_ask=100 makes NO ineligible, but YES side is fine → buy_yes at 52.
    q = Quote("M", 0, yes_bid=48, yes_ask=52, no_bid=48, no_ask=100)
    d = decide(0.60, q, CFG, RiskState())
    assert d.action == "buy_yes" and d.price_cents == 52

def test_size_guards_zero_cost():
    import dataclasses
    from btc_edge.decision import _size
    flat_cfg = dataclasses.replace(CFG, kelly_sizing=False, flat_contracts=7)
    assert _size(0.6, 0, flat_cfg) == 0  # price 0 + fee 0 → no divide-by-zero
    assert kelly_contracts(0.6, 0, 0, 100_000, 0.25) == 0

def test_caps_apply_in_both_modes():
    import dataclasses
    small = dataclasses.replace(CFG, kelly_sizing=False, flat_contracts=500,
                                max_contracts=100)
    d = decide(0.60, Q, small, RiskState())
    # bankroll cap: 5% of $1000 = 5000¢ // 54 = 92 → min(500, 100, 92) = 92
    assert d.contracts == 92
