"""Fill engines for print-based and candle-based order filling.

Pure module, no I/O.
"""

from .quoter import RestingOrder


def print_fill(order: RestingOrder, prints: list, already_filled: int, participation: float = 1.0) -> int:
    """Compute newly filled contracts from a list of trade prints.

    Implements stateless correctness: repeated calls over a growing prints window
    never double-count. Returns max(0, min(scaled, order.contracts) - already_filled),
    where scaled = int(eligible_total * participation).

    Args:
        order: RestingOrder with side ("yes"/"no"), price_cents, and contracts.
        prints: List of print rows (dicts with ts, yes_price, count, taker_side).
        already_filled: Number of contracts already filled (prevents double-counting).
        participation: Fraction of eligible volume to participate in (default 1.0).

    Returns:
        Number of contracts newly filled by this call.
    """
    eligible_total = 0

    for print_row in prints:
        # Bracket access works for both dicts and sqlite3.Row (which has no
        # .get()). Schema columns are NOT NULL except taker_side, so a missing
        # key is a real bug and should raise.
        # Ignore prints with unknown taker_side (pessimistic)
        taker_side = print_row["taker_side"]
        if taker_side not in ("yes", "no"):
            continue

        yes_price = print_row["yes_price"]
        count = print_row["count"]

        if order.side == "yes":
            # BUY-YES at order.price_cents: fills on aggressive NO buyers
            # (YES sellers hitting YES bids)
            if taker_side == "no" and yes_price <= order.price_cents:
                eligible_total += count
        elif order.side == "no":
            # BUY-NO at order.price_cents: fills on aggressive YES buyers
            # (NO sellers hitting NO bids)
            # NO at order.price_cents ⇔ YES at (100 - order.price_cents)
            if taker_side == "yes" and yes_price >= 100 - order.price_cents:
                eligible_total += count

    # Scale by participation, cap at order.contracts, and subtract already_filled
    scaled = int(eligible_total * participation)
    return max(0, min(scaled, order.contracts) - already_filled)


def candle_fill(
    order: RestingOrder,
    yes_low: int | None,
    yes_high: int | None,
    volume: int,
    fraction: float,
) -> int:
    """Compute fill from candle low/high if order is triggered.

    Args:
        order: RestingOrder with side ("yes"/"no"), price_cents, and contracts.
        yes_low: Candle low (YES price); None if N/A.
        yes_high: Candle high (YES price); None if N/A.
        volume: Total candle volume.
        fraction: Fraction of volume to fill.

    Returns:
        Number of contracts filled (0 if not triggered, else sized).
    """
    triggered = False

    if order.side == "yes":
        # BUY-YES at order.price_cents: triggered if yes_low <= price
        triggered = yes_low is not None and yes_low <= order.price_cents
    elif order.side == "no":
        # BUY-NO at order.price_cents (⇔ YES at 100 - order.price_cents):
        # triggered if yes_high >= 100 - order.price_cents
        triggered = yes_high is not None and yes_high >= 100 - order.price_cents

    if not triggered:
        return 0

    # Compute fill size: min(order.contracts, max(1, floor(volume * fraction)))
    size = max(1, int(volume * fraction))
    return min(order.contracts, size)
