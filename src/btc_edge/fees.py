import math

def taker_fee_cents(contracts: int, price_cents: int) -> int:
    """Kalshi taker fee: ceil-to-cent of 0.07 * C * P * (1-P), P in dollars.
    Source: Kalshi fee schedule effective 2026-07-07."""
    if contracts <= 0:
        return 0
    p = price_cents / 100
    return math.ceil(0.07 * contracts * p * (1 - p) * 100 - 1e-9)
