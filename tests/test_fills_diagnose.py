from analysis.fills import diagnose


def test_signed_flips_for_no_side():
    # positive raw value = pressure/drift toward YES
    assert diagnose.signed(0.5, "yes") == 0.5
    assert diagnose.signed(0.5, "no") == -0.5
    assert diagnose.signed(-0.2, "no") == 0.2


def test_mid_prob_valid_and_degenerate():
    assert diagnose.mid_prob({"yes_bid": 40, "yes_ask": 60}) == 0.5
    assert diagnose.mid_prob({"yes_bid": 0, "yes_ask": 0}) is None
    assert diagnose.mid_prob({"yes_bid": 30, "yes_ask": 100}) is None
    assert diagnose.mid_prob({"yes_bid": None, "yes_ask": 60}) is None


def test_imbalance():
    assert diagnose.imbalance({"yes_bid_qty": 300, "no_bid_qty": 100}) == 0.5
    assert diagnose.imbalance({"yes_bid_qty": 100, "no_bid_qty": 300}) == -0.5
    assert diagnose.imbalance({"yes_bid_qty": 0, "no_bid_qty": 0}) is None
    assert diagnose.imbalance({"yes_bid_qty": None, "no_bid_qty": 5}) is None


def test_pull_rule_counterfactual():
    fills = [{"sig": -0.8, "pnl_cents": -50}, {"sig": -0.4, "pnl_cents": -10},
             {"sig": 0.1, "pnl_cents": 30}, {"sig": 0.6, "pnl_cents": 20}]
    r = diagnose.pull_rule(fills, "sig", threshold=-0.3)
    assert r["avoided_n"] == 2
    assert r["avoided_pnl_cents"] == -60  # pulling would have skipped -60c
    assert r["kept_pnl_cents"] == 50
