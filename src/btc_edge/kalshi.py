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

def norm_endpoint(method: str, path: str) -> str:
    """Collapse ticker-bearing path segments so per-endpoint health buckets
    don't fragment per market: /markets/KXBTC15M-26JUL161630-30/orderbook
    -> 'GET /markets/{ticker}/orderbook'. Heuristic: a long, dash-bearing,
    digit-bearing segment is a market ticker."""
    segs = []
    for seg in path.strip("/").split("/"):
        if len(seg) >= 10 and "-" in seg and any(c.isdigit() for c in seg):
            segs.append("{ticker}")
        else:
            segs.append(seg)
    return f"{method} /" + "/".join(segs)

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
        # Optional (kind, ticker, detail) callable for the ops canary: set by
        # the live scheduler to classify 429s/5xx/transport errors as
        # ops_events. None (the default, every other caller) is byte-identical
        # to pre-hook behavior. Must never raise; guarded at the call site.
        self.ops_hook = None
        # Optional (endpoint, status_code|None, latency_ms) callable: the
        # daemon (both modes) sets this to fold every outbound call into the
        # api_health hourly buckets for the /health page. status None means
        # a transport-level failure. Same None-default/never-raise contract.
        self.health_hook = None
        # Optional (ticker, ts, yes_levels, no_levels) callable: receives the
        # FULL parsed order book (lists of [price_cents, qty]) on every
        # get_quote, so the depth we already fetch gets stored instead of
        # discarded (data-retention pass 2026-07-16). Same contract.
        self.book_sink = None

    def _headers(self, method: str, path: str) -> dict:
        if self._key is None:
            return {}
        ts_ms = str(int(time.time() * 1000))
        return {"KALSHI-ACCESS-KEY": self.key_id,
                "KALSHI-ACCESS-TIMESTAMP": ts_ms,
                "KALSHI-ACCESS-SIGNATURE": sign_pss(self._key, ts_ms, method, self._prefix + path)}

    def _emit(self, kind: str, detail: str) -> None:
        if self.ops_hook is None:
            return
        try:
            self.ops_hook(kind, None, detail)
        except Exception:
            pass  # instrumentation must never break the request path

    def _record_health(self, method: str, path: str, status: int | None,
                       t0: float) -> None:
        if self.health_hook is None:
            return
        try:
            self.health_hook(norm_endpoint(method, path), status,
                             int((time.monotonic() - t0) * 1000))
        except Exception:
            pass  # instrumentation must never break the request path

    def _request(self, method: str, path: str, do) -> dict:
        t0 = time.monotonic()
        try:
            r = do()
        except httpx.HTTPError as e:
            self._record_health(method, path, None, t0)
            self._emit("api_error", f"{method} {path}: {type(e).__name__}: {e}")
            raise
        self._record_health(method, path, r.status_code, t0)
        if r.status_code == 429:
            self._emit("rate_limited", f"{method} {path}")
        elif r.status_code >= 500:
            self._emit("api_error", f"{method} {path}: {r.status_code}")
        r.raise_for_status()
        return r.json()

    def _get(self, path: str, params: dict | None = None) -> dict:
        return self._request("GET", path, lambda: self._http.get(
            path, params=params or {}, headers=self._headers("GET", path)))

    def _post(self, path: str, body: dict) -> dict:
        return self._request("POST", path, lambda: self._http.post(
            path, json=body, headers=self._headers("POST", path)))

    def _delete(self, path: str) -> dict:
        return self._request("DELETE", path, lambda: self._http.delete(
            path, headers=self._headers("DELETE", path)))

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
        now = int(time.time())
        if self.book_sink is not None:
            try:
                self.book_sink(
                    ticker, now,
                    [[min(_dollars_to_cents(p), 99), _fp_to_int(c)] for p, c in yes],
                    [[min(_dollars_to_cents(p), 99), _fp_to_int(c)] for p, c in no])
            except Exception:
                pass  # retention must never break the quote path
        # Clamp to 99: bids in [$0.995, $0.9999] would otherwise round to 100 under
        # ROUND_HALF_UP, yielding a bid of 100 and a complementary ask of 0 -- outside the
        # app-wide invariant that Kalshi prices are integer cents 1-99. With the clamp,
        # asks derived as 100 - bid stay in [1, 100]. (Empty side keeps bid 0 / ask 100.)
        yes_bid, yes_bid_qty = _best_level(yes)
        no_bid, no_bid_qty = _best_level(no)
        return Quote(ticker, now, yes_bid,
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
        # LIVE-VERIFIED (bid/YES direction, 2026-07-13) against the demo API (see config.toml
        # discovery notes; this closes the oldest open item in the project). The previously-
        # assumed V1 body (POST /portfolio/orders, action="buy"/side="yes"|"no",
        # yes_price/no_price as integer CENTS) is DEAD: POSTing it now returns 410
        # {"error":{"code":"deprecated_v1_order_endpoint",
        # "details":"https://docs.kalshi.com/api-reference/orders/create-order-v2"}}. The real,
        # live-confirmed create surface is POST /portfolio/events/orders with a "V2" body:
        # "count"/"price" are fixed-point STRINGS, not ints. Confirmed schema-valid live FOR THE
        # side="bid" (buy YES) DIRECTION ONLY: that exact shape against a real open KXBTC15M
        # demo market returned 400 {"error":{"code":"insufficient_balance"}} -- Kalshi validates
        # the request body BEFORE checking balance, so this is proof the bid shape is accepted,
        # not a body-shape error.
        #
        # INFERRED, UNVERIFIED: the ask side + 100-minus-price complement mapping for NO
        # purchases. Kalshi's V2 docs say side "ask" means "sell YES" and expose no separate NO
        # side, so buying NO is expressed here as selling YES at the complementary price (the
        # same 100-minus convention get_quote/parse_fill/parse_print already use for yes/no
        # complements) -- but NO ask-side order was ever actually POSTed live (both live probes
        # sent side="bid" only). Verify on a funded demo account before any live NO order.
        #
        # Full order-lifecycle verification (a resting order's exact shape, a real fill) is
        # BLOCKED on funding the demo account: Kalshi only supports demo funding via a browser
        # payment/KYC flow (test debit card or Plaid sandbox login), and entering financial/card
        # details into any form -- test or real -- is an action this agent will not perform.
        # See config.toml "residual gap" notes; re-run once funded.
        v2_side = "bid" if side == "yes" else "ask"
        v2_price_cents = price_cents if side == "yes" else 100 - price_cents
        body = {"ticker": ticker, "side": v2_side, "count": f"{count:.2f}",
                "price": f"{(Decimal(v2_price_cents) / 100):.4f}",
                "time_in_force": "good_till_canceled",
                "self_trade_prevention_type": "taker_at_cross",
                "client_order_id": client_order_id}
        return self._post("/portfolio/events/orders", body)

    def get_balance(self) -> int:
        return int(self._get("/portfolio/balance")["balance"])

    def cancel_order(self, order_id: str) -> dict:
        # Live-verified 2026-07-13: DELETE /portfolio/orders/{id} (the brief's originally-
        # assumed cancel path) is ALSO deprecated (410 deprecated_v1_order_endpoint, same family
        # as create_order above). The live V2 cancel path is DELETE /portfolio/events/orders/{id}
        # -- confirmed via a real DELETE against a nonexistent order id, which returned a normal
        # 404 {"error":{"code":"not_found"}} (route exists/validates) rather than the 410.
        return self._delete(f"/portfolio/events/orders/{order_id}")

    def get_orders(self, ticker: str | None = None, status: str | None = None) -> dict:
        # Live-verified 2026-07-13: unlike POST/DELETE above, GET /portfolio/orders is UNCHANGED
        # (200 {"cursor": "", "orders": [...]}, not deprecated). Individual order object field
        # names (outcome_side/book_side, yes_price_dollars/no_price_dollars, *_count_fp) were not
        # independently observed live -- the demo account has no orders (see get_balance note) --
        # and are left as raw dicts (untyped return) rather than guessed at.
        params = {}
        if ticker: params["ticker"] = ticker
        if status: params["status"] = status
        return self._get("/portfolio/orders", params)

    def get_fills(self, ticker: str | None = None, min_ts: int | None = None,
                  limit: int = 100) -> dict:
        params = {"limit": limit}
        if ticker: params["ticker"] = ticker
        if min_ts: params["min_ts"] = min_ts
        return self._get("/portfolio/fills", params)

    def get_positions(self) -> dict:
        return self._get("/portfolio/positions")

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

def parse_fill(f: dict) -> dict:
    """One /portfolio/fills fill dict -> {"kalshi_order_id", "trade_id", "ticker", "side",
    "count", "price_cents", "ts", "is_taker"}.

    side is OUR side ("yes"/"no"). price_cents is the price WE paid for OUR side in integer
    cents.

    GET /portfolio/fills' path/wrapper key ({"cursor": ..., "fills": [...]}) was live-verified
    2026-07-13 against the demo API as unchanged/not-deprecated (see config.toml). The FIELDS
    inside an individual fill object below are adapted from Kalshi's V2 docs
    (docs.kalshi.com/api-reference/portfolio/get-fills) -- NOT independently observed on a real
    fill, since the demo account has $0 balance and funding it requires a browser card/KYC flow
    this agent will not perform (see config.toml "residual gap" note; re-verify once funded):
    "side" is documented deprecated in favor of "outcome_side" (we prefer outcome_side, falling
    back to "side" for compatibility, mirroring parse_print's fallback style); fills carry BOTH
    yes_price_dollars and no_price_dollars (like trade prints), so a NO-side fill's cost is read
    directly from no_price_dollars when present, falling back to the 100-minus-yes_price
    complement otherwise (still tolerant of a bare int-cents "yes_price" fallback like
    parse_print); "trade_id" may be a legacy alias for a newer "fill_id" field, and "created_time"
    for a legacy "ts" -- both read defensively. "count_fp" is the live count field ("count" kept
    as a fallback, same "_dollars"/"_fp" migration pattern seen everywhere else in this module)."""
    from .backfill import to_epoch
    side = f.get("outcome_side", f.get("side"))
    if side == "no" and "no_price_dollars" in f:
        price_cents = _dollars_to_cents(f["no_price_dollars"])
    else:
        yp = f.get("yes_price_dollars", f.get("yes_price"))
        yes_price_cents = _dollars_to_cents(yp) if isinstance(yp, str) else int(yp)
        price_cents = yes_price_cents if side == "yes" else 100 - yes_price_cents
    return {"kalshi_order_id": f["order_id"], "trade_id": f.get("fill_id", f.get("trade_id")),
            "ticker": f["ticker"], "side": side,
            "count": _fp_to_int(f.get("count_fp", f.get("count", 0))),
            "price_cents": price_cents,
            "ts": to_epoch(f.get("created_time", f.get("ts"))), "is_taker": f["is_taker"]}

def from_config(cfg) -> KalshiClient:
    pem = None
    if cfg.kalshi_private_key_path:
        with open(cfg.kalshi_private_key_path, "rb") as f:
            pem = f.read()
    return KalshiClient(cfg.kalshi_base, cfg.kalshi_key_id, pem)
