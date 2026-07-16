import dataclasses
from typing import Callable
from .config import Config
from .decision import size_for
from .store import Quote

@dataclasses.dataclass(frozen=True)
class RestingOrder:
    id: int | None
    ticker: str
    side: str
    price_cents: int
    contracts: int

@dataclasses.dataclass(frozen=True)
class QuoteAction:
    op: str  # "place" or "cancel"
    side: str = ""
    price_cents: int = 0
    contracts: int = 0
    order_id: int | None = None

def desired_price(p_win_cents: float, best_bid: int, margin: float,
                  improve: bool = True) -> int | None:
    """Determine desired resting price based on willingness and market conditions.

    Args:
        p_win_cents: Winning probability in cents (0-100)
        best_bid: Current best bid on market (0 if empty)
        margin: Margin threshold (cents)
        improve: True = improve best bid by 1c when willingness allows
            (top of queue: filled first, picked off first). False = join the
            bid instead, keeping resting depth ahead of us as an
            adverse-selection buffer.

    Returns:
        Desired price in cents, or None if not tradeable
    """
    willing = int(p_win_cents - margin)

    # Not profitable enough
    if willing < 1:
        return None

    # Empty side: we set the market
    if best_bid == 0:
        return min(willing, 99)

    # Try to improve
    if improve:
        improve_price = best_bid + 1
        if improve_price <= min(willing, 99):
            return improve_price

    # Join the bid
    if 1 <= best_bid <= willing:
        return best_bid

    # Book is above willingness
    return None

def _priced_with_band(p_win_cents: float, best_bid: int, cfg: Config) -> int | None:
    """desired_price plus the high-price band rule (theory D): a quote that
    would rest above high_price_cents must clear the extra margin too."""
    price = desired_price(p_win_cents, best_bid, cfg.maker_margin_cents,
                          improve=cfg.maker_improve)
    if price is not None and price > cfg.high_price_cents:
        price = desired_price(
            p_win_cents, best_bid,
            cfg.maker_margin_cents + cfg.high_price_extra_margin_cents,
            improve=cfg.maker_improve)
    return price

def desired_orders(
    p_hat: float,
    quote: Quote,
    open_orders: list[RestingOrder],
    has_position: bool,
    cfg: Config,
    size_cap_fn: Callable[[str], int] | None = None,
) -> list[QuoteAction]:
    """Determine what orders to place/cancel based on prediction and market state.

    Args:
        p_hat: Probability of YES outcome (0-1)
        quote: Current market quote
        open_orders: List of currently open orders
        has_position: Whether we have an open position
        cfg: Configuration
        size_cap_fn: Optional side ("yes"/"no") -> max contracts for that
            side. When provided, the per-side size computed below is capped
            BEFORE the existing-order diff, so a resting order already at
            the capped size/price is a no-op instead of churning every tick
            (cancel+place, losing queue priority) against an uncapped
            recomputation. Omit for byte-identical behavior to before this
            parameter existed (paper/replay callers).

    Returns:
        List of QuoteActions to execute
    """
    actions = []

    # If we have a position, cancel everything
    if has_position:
        for order in open_orders:
            actions.append(QuoteAction(op="cancel", order_id=order.id))
        return actions

    # Build a map of existing orders by side
    existing_by_side = {}
    for order in open_orders:
        existing_by_side[order.side] = order

    # Process YES side
    yes_price = _priced_with_band(p_hat * 100, quote.yes_bid, cfg)
    yes_size = size_for(p_hat, yes_price, cfg) if yes_price is not None else 0
    if size_cap_fn is not None and yes_size > 0:
        yes_size = min(yes_size, size_cap_fn("yes"))

    existing_yes = existing_by_side.get("yes")
    if yes_price is not None and yes_size > 0:
        # Check if existing order matches
        if existing_yes and existing_yes.price_cents == yes_price and existing_yes.contracts == yes_size:
            # Perfect match, no action
            pass
        else:
            # Cancel existing if any, then place new
            if existing_yes:
                actions.append(QuoteAction(op="cancel", order_id=existing_yes.id))
            actions.append(QuoteAction(
                op="place",
                side="yes",
                price_cents=yes_price,
                contracts=yes_size
            ))
    else:
        # No desired order on YES side
        if existing_yes:
            actions.append(QuoteAction(op="cancel", order_id=existing_yes.id))

    # Process NO side
    no_price = _priced_with_band((1 - p_hat) * 100, quote.no_bid, cfg)
    no_size = size_for(1 - p_hat, no_price, cfg) if no_price is not None else 0
    if size_cap_fn is not None and no_size > 0:
        no_size = min(no_size, size_cap_fn("no"))

    existing_no = existing_by_side.get("no")
    if no_price is not None and no_size > 0:
        # Check if existing order matches
        if existing_no and existing_no.price_cents == no_price and existing_no.contracts == no_size:
            # Perfect match, no action
            pass
        else:
            # Cancel existing if any, then place new
            if existing_no:
                actions.append(QuoteAction(op="cancel", order_id=existing_no.id))
            actions.append(QuoteAction(
                op="place",
                side="no",
                price_cents=no_price,
                contracts=no_size
            ))
    else:
        # No desired order on NO side
        if existing_no:
            actions.append(QuoteAction(op="cancel", order_id=existing_no.id))

    return actions
