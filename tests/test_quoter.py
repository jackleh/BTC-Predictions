import dataclasses
from btc_edge.config import Config
from btc_edge.quoter import RestingOrder, desired_orders, desired_price
from btc_edge.store import Quote

CFG = Config()  # margin 2.0, kelly on, bankroll $1000
Q = Quote("M", 0, yes_bid=47, yes_ask=48, no_bid=52, no_ask=53)

def test_desired_price_rules():
    assert desired_price(55.0, 47, 2.0) == 48   # improve: 48 <= 53 willing
    assert desired_price(50.0, 47, 2.0) == 48   # willing 48, improve exactly
    assert desired_price(49.0, 47, 2.0) == 47   # improve 48 > 47 willing → join
    assert desired_price(46.0, 47, 2.0) is None # book above willingness
    assert desired_price(55.0, 0, 2.0) == 53    # empty side → set at willing
    assert desired_price(2.5, 0, 2.0) is None   # willing < 1
    assert desired_price(150.0, 99, 2.0) == 99  # cap at 99

def test_desired_price_join_mode():
    # improve=False: never best_bid+1; join when bid <= willing
    assert desired_price(55.0, 47, 2.0, improve=False) == 47   # join, not 48
    assert desired_price(49.0, 47, 2.0, improve=False) == 47   # join unchanged
    assert desired_price(46.0, 47, 2.0, improve=False) is None # book above willing
    assert desired_price(55.0, 0, 2.0, improve=False) == 53    # empty side same
    assert desired_price(150.0, 99, 2.0, improve=False) == 99  # join at 99

def test_desired_orders_maker_improve_false_joins_bid():
    cfg = dataclasses.replace(CFG, maker_improve=False)
    acts = desired_orders(0.55, Q, [], False, cfg)
    assert [(a.op, a.side, a.price_cents) for a in acts] == [("place", "yes", 47)]

def test_high_price_band_requires_extra_margin():
    # p̂=0.92 vs empty book: willing = 92-2 = 90 > band edge 60 -> re-derive
    # with margin+extra: willing = 92-2-8 = 82.
    cfg = dataclasses.replace(CFG, high_price_cents=60,
                              high_price_extra_margin_cents=8.0)
    q_hi = Quote("M", 0, yes_bid=0, yes_ask=95, no_bid=0, no_ask=100)
    acts = desired_orders(0.92, q_hi, [], False, cfg)
    places = [(a.side, a.price_cents) for a in acts if a.op == "place"]
    assert ("yes", 82) in places
    # below the band edge nothing changes: p̂=0.55 rests at 48 as ever
    acts2 = desired_orders(0.55, Q, [], False, cfg)
    assert [(a.op, a.side, a.price_cents) for a in acts2] == [("place", "yes", 48)]

def test_high_price_band_disabled_by_default():
    q_hi = Quote("M", 0, yes_bid=0, yes_ask=95, no_bid=0, no_ask=100)
    acts = desired_orders(0.92, q_hi, [], False, CFG)
    places = [(a.side, a.price_cents) for a in acts if a.op == "place"]
    assert ("yes", 90) in places   # plain willing = 92-2, no extra applied

def test_place_both_sides_when_flat_and_wide_value():
    # p̂=0.55: YES willing 53 → improve to 48; NO willing (45−2)=43 < no_bid 52 → None
    acts = desired_orders(0.55, Q, [], False, CFG)
    assert [a.op for a in acts] == ["place"]
    a = acts[0]
    assert (a.side, a.price_cents) == ("yes", 48) and a.contracts > 0

def test_keep_matching_order_noop():
    from btc_edge.decision import size_for
    n = size_for(0.55, 48, CFG)
    existing = [RestingOrder(7, "M", "yes", 48, n)]
    assert desired_orders(0.55, Q, existing, False, CFG) == []

def test_replace_on_price_drift():
    existing = [RestingOrder(7, "M", "yes", 44, 10)]
    acts = desired_orders(0.55, Q, existing, False, CFG)
    assert [a.op for a in acts] == ["cancel", "place"]
    assert acts[0].order_id == 7 and acts[1].price_cents == 48

def test_position_cancels_everything():
    existing = [RestingOrder(7, "M", "yes", 48, 10), RestingOrder(8, "M", "no", 40, 5)]
    acts = desired_orders(0.55, Q, existing, True, CFG)
    assert sorted(a.order_id for a in acts) == [7, 8]
    assert {a.op for a in acts} == {"cancel"}

def test_size_for_degenerate_cost_returns_zero():
    from btc_edge.decision import size_for
    # Flat sizing would return flat_contracts (10) without the cost guard.
    flat_cfg = dataclasses.replace(Config(), kelly_sizing=False, flat_contracts=10)
    assert size_for(0.55, 0, flat_cfg) == 0
    assert size_for(0.55, -5, flat_cfg) == 0
    # Kelly path is also guarded.
    assert size_for(0.55, 0, Config()) == 0

# --- I1: size_cap_fn caps the desired size BEFORE the existing-order diff,
# so a capped-and-already-matching order is a no-op instead of churn. ---

def test_size_cap_fn_caps_before_diff_matching_order_is_noop():
    from btc_edge.decision import size_for
    # Uncapped desired size at p=0.55/price 48 is well above 2 (see
    # test_place_both_sides_when_flat_and_wide_value: same p_hat/price/CFG
    # produces a positive place with contracts > 0; size_for confirms it's
    # >> 2 here). An existing order already resting at the CAPPED size (2)
    # and the same price must register as a perfect-match no-op, not a
    # cancel+place churn cycle.
    uncapped = size_for(0.55, 48, CFG)
    assert uncapped > 2   # sanity: the cap is actually binding for this case
    existing = [RestingOrder(7, "M", "yes", 48, 2)]
    acts = desired_orders(0.55, Q, existing, False, CFG,
                          size_cap_fn=lambda side: 2 if side == "yes" else 999)
    assert acts == []

def test_size_cap_fn_zero_qty_drops_place_and_cancels_stale_existing():
    # size_cap_fn returning 0 for a side (empty displayed depth) must drop
    # any place on that side -- and cancel a stale existing order there,
    # exactly like "no desired order on this side" today.
    existing = [RestingOrder(7, "M", "yes", 48, 2)]
    acts = desired_orders(0.55, Q, existing, False, CFG,
                          size_cap_fn=lambda side: 0 if side == "yes" else 999)
    assert [a.op for a in acts] == ["cancel"]
    assert acts[0].order_id == 7

def test_size_cap_fn_omitted_is_byte_identical_to_before():
    # Paper callers (including replay_v2) pass nothing -- behavior must be
    # unchanged from the pre-I1 signature.
    from btc_edge.decision import size_for
    n = size_for(0.55, 48, CFG)
    existing = [RestingOrder(7, "M", "yes", 48, n)]
    assert desired_orders(0.55, Q, existing, False, CFG) == []
