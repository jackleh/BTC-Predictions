import dataclasses
from .config import Config
from .fees import taker_fee_cents
from .store import Quote

@dataclasses.dataclass
class RiskState:
    daily_loss_cents: int = 0
    consecutive_losses: int = 0
    killswitch: bool = False

@dataclasses.dataclass(frozen=True)
class Decision:
    action: str
    contracts: int = 0
    price_cents: int = 0
    ev_cents: float = 0.0
    reason: str = ""

def kelly_contracts(p_win, price_cents, fee1, bankroll_cents, fraction) -> int:
    cost = price_cents + fee1
    if cost <= 0 or cost >= 100:
        return 0
    b = (100 - cost) / cost
    f_star = (p_win * b - (1 - p_win)) / b
    if f_star <= 0:
        return 0
    return int(f_star * fraction * bankroll_cents // cost)

def _size(p_win, price_cents, cfg: Config) -> int:
    fee1 = taker_fee_cents(1, price_cents)
    if price_cents + fee1 <= 0:
        return 0
    n = (kelly_contracts(p_win, price_cents, fee1, cfg.bankroll_cents, cfg.kelly_fraction)
         if cfg.kelly_sizing else cfg.flat_contracts)
    bankroll_cap = int(cfg.max_bankroll_pct * cfg.bankroll_cents) // (price_cents + fee1)
    return max(0, min(n, cfg.max_contracts, bankroll_cap))

def size_for(p_win, price_cents, cfg: Config, fee1_cents: int = 0) -> int:
    """Public fee-parameterized sizing for makers (and other callers).

    Args:
        p_win: Winning probability (0-1)
        price_cents: Price in cents
        cfg: Configuration
        fee1_cents: Fee in cents (default 0 for maker, set to taker fee for taker paths)

    Returns:
        Sized contracts
    """
    if price_cents + fee1_cents <= 0:
        return 0
    n = (kelly_contracts(p_win, price_cents, fee1_cents, cfg.bankroll_cents, cfg.kelly_fraction)
         if cfg.kelly_sizing else cfg.flat_contracts)
    cap = int(cfg.max_bankroll_pct * cfg.bankroll_cents) // max(1, price_cents + fee1_cents)
    return max(0, min(n, cfg.max_contracts, cap))

def decide(p_up: float, quote: Quote, cfg: Config, risk: RiskState) -> Decision:
    if risk.killswitch:
        return Decision("skip", reason="killswitch")
    if risk.daily_loss_cents <= -cfg.max_daily_loss_cents:
        return Decision("skip", reason="daily_loss_halt")
    if risk.consecutive_losses >= cfg.max_consecutive_losses:
        return Decision("skip", reason="consec_loss_halt")
    if (quote.yes_ask - quote.yes_bid > cfg.max_spread_cents
            or quote.yes_ask >= 100 or quote.yes_ask <= 0):
        return Decision("skip", reason="wide_or_empty_book")
    # Per-side eligibility: an ask outside (0, 100) is degenerate (empty or
    # crossed book); that side cannot trade, but the other side still may.
    ev_yes = (p_up * 100 - quote.yes_ask - taker_fee_cents(1, quote.yes_ask)
              if 0 < quote.yes_ask < 100 else float("-inf"))
    ev_no = ((1 - p_up) * 100 - quote.no_ask - taker_fee_cents(1, quote.no_ask)
             if 0 < quote.no_ask < 100 else float("-inf"))
    if ev_yes >= ev_no:
        action, ev, price, p_win = "buy_yes", ev_yes, quote.yes_ask, p_up
    else:
        action, ev, price, p_win = "buy_no", ev_no, quote.no_ask, 1 - p_up
    if ev == float("-inf"):
        return Decision("skip", reason="wide_or_empty_book")
    # High-price band (theory D): entries above high_price_cents must clear
    # extra edge, mirroring the maker-side rule in quoter._priced_with_band.
    threshold = cfg.min_ev_cents
    if price > cfg.high_price_cents:
        threshold += cfg.high_price_extra_margin_cents
    if ev < threshold:
        return Decision("skip", ev_cents=ev, reason="no_edge")
    n = _size(p_win, price, cfg)
    if n == 0:
        return Decision("skip", ev_cents=ev, reason="size_zero")
    return Decision(action, contracts=n, price_cents=price, ev_cents=ev)
