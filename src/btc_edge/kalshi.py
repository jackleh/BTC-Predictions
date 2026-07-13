import base64
import time
import httpx
from decimal import ROUND_HALF_UP, Decimal
from urllib.parse import urlparse
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from .store import Quote

def _dollars_to_cents(price_dollars: str) -> int:
    """Convert a Kalshi dollar-denominated price string (e.g. '0.4200',
    possibly subpenny like '0.0010') to whole cents, rounding half up."""
    return int((Decimal(price_dollars) * 100).to_integral_value(rounding=ROUND_HALF_UP))

def _fp_to_int(s) -> int:
    """Convert a Kalshi fixed-point count string (e.g. '250' or '250.00') to an int
    contract count, flooring any fractional remainder."""
    return int(Decimal(str(s)))

def _best_level(levels) -> tuple[int, int]:
    """Return (price_cents, qty) for the best (max-price) level of an orderbook_fp side,
    clamped to 99 cents (see get_quote's clamp comment). Empty side -> (0, 0). Levels are
    not guaranteed sorted, so this scans for the extremum rather than assuming the last
    element is best (matches get_quote's original bid-selection convention)."""
    if not levels:
        return 0, 0
    price_dollars, count = max(levels, key=lambda lvl: _dollars_to_cents(lvl[0]))
    return min(_dollars_to_cents(price_dollars), 99), _fp_to_int(count)

def sign_pss(private_key, ts_ms: str, method: str, path: str) -> str:
    msg = f"{ts_ms}{method}{path}".encode()
    sig = private_key.sign(
        msg,
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
        hashes.SHA256())
    return base64.b64encode(sig).decode()

class KalshiClient:
    def __init__(self, base_url: str, key_id: str, private_key_pem: bytes | None,
                 client: httpx.Client | None = None):
        self.base_url = base_url.rstrip("/")
        self.key_id = key_id
        self._prefix = urlparse(self.base_url).path  # "/trade-api/v2"
        if private_key_pem is None and client is None:
            raise ValueError("private key required (set KALSHI_PRIVATE_KEY_PATH)")
        self._key = (serialization.load_pem_private_key(private_key_pem, password=None)
                     if private_key_pem else None)
        self._http = client or httpx.Client(base_url=self.base_url, timeout=10.0)

    def _headers(self, method: str, path: str) -> dict:
        if self._key is None:
            return {}
        ts_ms = str(int(time.time() * 1000))
        return {"KALSHI-ACCESS-KEY": self.key_id,
                "KALSHI-ACCESS-TIMESTAMP": ts_ms,
                "KALSHI-ACCESS-SIGNATURE": sign_pss(self._key, ts_ms, method, self._prefix + path)}

    def _get(self, path: str, params: dict | None = None) -> dict:
        r = self._http.get(path, params=params or {}, headers=self._headers("GET", path))
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, body: dict) -> dict:
        r = self._http.post(path, json=body, headers=self._headers("POST", path))
        r.raise_for_status()
        return r.json()

    def get_markets(self, series_ticker=None, status=None, cursor=None, limit=200) -> dict:
        params = {"limit": limit}
        if series_ticker: params["series_ticker"] = series_ticker
        if status: params["status"] = status
        if cursor: params["cursor"] = cursor
        return self._get("/markets", params)

    def get_market(self, ticker: str) -> dict:
        return self._get(f"/markets/{ticker}")["market"]

    def get_quote(self, ticker: str) -> Quote:
        # Live shape (confirmed 2026-07-12): {"orderbook_fp": {"yes_dollars": [[price_dollars, count_fp], ...],
        # "no_dollars": [...]}}. Prices are dollar strings supporting subpenny ticks (e.g. "0.0010" = 0.1 cent);
        # counts are fixed-point strings. No legacy integer-cents "orderbook" key is returned. Levels are not
        # guaranteed sorted here (we take max() over price, not last element), matching Kalshi's own "best bid
        # is an extremum of the array" guarantee regardless of ascending/descending convention.
        ob = self._get(f"/markets/{ticker}/orderbook")["orderbook_fp"]
        yes = ob.get("yes_dollars") or []
        no = ob.get("no_dollars") or []
        # Clamp to 99: bids in [$0.995, $0.9999] would otherwise round to 100 under
        # ROUND_HALF_UP, yielding a bid of 100 and a complementary ask of 0 -- outside the
        # app-wide invariant that Kalshi prices are integer cents 1-99. With the clamp,
        # asks derived as 100 - bid stay in [1, 100]. (Empty side keeps bid 0 / ask 100.)
        yes_bid, yes_bid_qty = _best_level(yes)
        no_bid, no_bid_qty = _best_level(no)
        return Quote(ticker, int(time.time()), yes_bid,
                     100 - no_bid if no_bid else 100,
                     no_bid, 100 - yes_bid if yes_bid else 100,
                     yes_bid_qty=yes_bid_qty, no_bid_qty=no_bid_qty)

    def get_trades(self, ticker: str, min_ts: int | None = None,
                   cursor: str | None = None, limit: int = 100) -> dict:
        params = {"ticker": ticker, "limit": limit}
        if min_ts: params["min_ts"] = min_ts
        if cursor: params["cursor"] = cursor
        return self._get("/markets/trades", params)

    def get_candlesticks(self, series: str, ticker: str, start_ts: int, end_ts: int,
                         period_interval: int = 1) -> list[dict]:
        out = self._get(f"/series/{series}/markets/{ticker}/candlesticks",
                        {"start_ts": start_ts, "end_ts": end_ts,
                         "period_interval": period_interval})
        return out.get("candlesticks", [])

    def create_order(self, ticker: str, side: str, count: int, price_cents: int,
                     client_order_id: str) -> dict:
        # NOT live-verified: KalshiBroker (live mode) is far downstream (Task 11+) and gated behind
        # gate.passed=true; PaperBroker never calls this. get_quote's live discovery (2026-07-12) found
        # Kalshi has migrated other endpoints (orderbook, fills, settlements) from integer-cents to
        # dollar-string ("_dollars", "_fp") fields for subpenny/fractional pricing; docs research (not a
        # live call, since placing a real order has financial consequences out of scope for discovery)
        # suggests order creation may have also drifted (single "price" dollar-string field, "bid"/"ask"
        # sides, possibly a different path) but this is unconfirmed. Re-verify this body shape against a
        # live/sandbox order before Task 11's KalshiBroker goes live.
        body = {"ticker": ticker, "action": "buy", "side": side, "count": count,
                "type": "limit", "client_order_id": client_order_id,
                ("yes_price" if side == "yes" else "no_price"): price_cents}
        return self._post("/portfolio/orders", body)

    def get_balance(self) -> int:
        return int(self._get("/portfolio/balance")["balance"])

def parse_print(t: dict) -> tuple:
    """One /markets/trades trade dict -> (trade_id, ticker, ts, yes_price_cents, count,
    taker_side), matching the trade_prints table column order.

    Live shape (confirmed 2026-07-13, see config.toml discovery notes): the price field
    is "yes_price_dollars" (a dollar string), NOT the bare "yes_price" originally assumed --
    same "_dollars"/"_fp" migration pattern as get_quote's orderbook_fp. We fall back to
    "yes_price" for forward/backward compatibility in case older payloads use it. Similarly
    "count_fp" (fixed-point, occasionally fractional e.g. "4.98") is the live count field;
    "count" is kept as a fallback.

    taker_side is the outcome the AGGRESSOR bought: "yes" = an aggressive YES buyer
    (equivalently a NO-seller hitting no bids); "no" = an aggressive NO buyer (equivalently
    a YES-seller hitting yes bids). Confirmed live 2026-07-13 by taker_book_side/
    taker_outcome_side always agreeing with taker_side across 100 sampled trades, and by
    yes_price being higher on "yes"-taker trades than "no"-taker trades in the same window
    (aggressive yes buying pushes yes price up; aggressive no buying pushes it down)."""
    from .backfill import to_epoch
    yp = t.get("yes_price_dollars", t.get("yes_price"))
    price = _dollars_to_cents(yp) if isinstance(yp, str) else int(yp)
    count = _fp_to_int(t.get("count_fp", t.get("count", 0)))
    return (str(t["trade_id"]), t["ticker"], to_epoch(t["created_time"]),
            price, count, t.get("taker_side"))

def from_config(cfg) -> KalshiClient:
    pem = None
    if cfg.kalshi_private_key_path:
        with open(cfg.kalshi_private_key_path, "rb") as f:
            pem = f.read()
    return KalshiClient(cfg.kalshi_base, cfg.kalshi_key_id, pem)
