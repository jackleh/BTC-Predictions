from btc_edge.fees import taker_fee_cents

def test_hand_computed_fees():
    assert taker_fee_cents(1, 50) == 2      # 0.0175 → ceil 2¢
    assert taker_fee_cents(100, 50) == 175  # exactly $1.75
    assert taker_fee_cents(10, 30) == 15    # 0.147 → 15¢
    assert taker_fee_cents(1, 99) == 1      # 0.000693 → 1¢
    assert taker_fee_cents(0, 50) == 0
