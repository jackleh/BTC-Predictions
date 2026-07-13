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
        yes_bid = min(max((_dollars_to_cents(lvl[0]) for lvl in yes), default=0), 99)
        no_bid = min(max((_dollars_to_cents(lvl[0]) for lvl in no), default=0), 99)
        return Quote(ticker, int(time.time()), yes_bid,
                     100 - no_bid if no_bid else 100,
                     no_bid, 100 - yes_bid if yes_bid else 100)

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

def from_config(cfg) -> KalshiClient:
    pem = None
    if cfg.kalshi_private_key_path:
        with open(cfg.kalshi_private_key_path, "rb") as f:
            pem = f.read()
    return KalshiClient(cfg.kalshi_base, cfg.kalshi_key_id, pem)
