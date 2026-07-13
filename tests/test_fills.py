from btc_edge.fills import candle_fill, print_fill
from btc_edge.quoter import RestingOrder

Y = RestingOrder(1, "M", "yes", 47, 10)
N = RestingOrder(2, "M", "no", 40, 8)   # buys NO at 40 ⇔ yes trades ≥ 60 fill it

def _p(price, count, taker):
    return {"ts": 0, "yes_price": price, "count": count, "taker_side": taker}

def test_print_fill_yes_side():
    prints = [_p(47, 4, "no"), _p(46, 3, "no"), _p(48, 9, "no"), _p(47, 5, "yes")]
    # eligible: 4+3 (≤47, seller-taker); 48 too high; taker "yes" is buy-side flow
    assert print_fill(Y, prints, 0) == 7

def test_print_fill_no_side_and_cap():
    prints = [_p(60, 5, "yes"), _p(61, 9, "yes"), _p(59, 7, "yes")]
    # eligible: 5+9 (yes_price ≥ 60); cap at contracts 8
    assert print_fill(N, prints, 0) == 8
    assert print_fill(N, prints, 6) == 2   # partial-fill remainder

def test_print_fill_ignores_unknown_taker():
    assert print_fill(Y, [_p(40, 5, None)], 0) == 0

def test_candle_fill_rules():
    assert candle_fill(Y, 46, 58, 200, 0.10) == 10   # low ≤ 47 → min(10, 20)
    assert candle_fill(Y, 48, 58, 200, 0.10) == 0    # low above bid
    assert candle_fill(Y, 46, 58, 5, 0.10) == 1      # max(1, 0) floor
    assert candle_fill(N, 46, 61, 200, 0.10) == 8    # high ≥ 60, cap contracts
    assert candle_fill(N, 46, 59, 200, 0.10) == 0
    assert candle_fill(Y, None, None, 200, 0.10) == 0
