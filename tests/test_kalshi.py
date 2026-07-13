import httpx
from cryptography.hazmat.primitives.asymmetric import rsa, padding
from cryptography.hazmat.primitives import hashes, serialization
from btc_edge import kalshi

def _key():
    return rsa.generate_private_key(public_exponent=65537, key_size=2048)

def test_sign_pss_verifies_and_message_format():
    key = _key()
    sig_b64 = kalshi.sign_pss(key, "1700000000000", "GET", "/trade-api/v2/portfolio/balance")
    import base64
    key.public_key().verify(
        base64.b64decode(sig_b64),
        b"1700000000000GET/trade-api/v2/portfolio/balance",
        padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=32),
        hashes.SHA256())  # raises InvalidSignature on mismatch

def _client_with(handler, key):
    pem = key.private_bytes(serialization.Encoding.PEM,
                            serialization.PrivateFormat.PKCS8,
                            serialization.NoEncryption())
    http = httpx.Client(transport=httpx.MockTransport(handler),
                        base_url="https://api.elections.kalshi.com/trade-api/v2")
    return kalshi.KalshiClient("https://api.elections.kalshi.com/trade-api/v2",
                               "kid-1", pem, client=http)

def test_quote_from_orderbook():
    # Live shape (confirmed against api.elections.kalshi.com 2026-07-12): the orderbook endpoint
    # returns {"orderbook_fp": {"yes_dollars": [[price_dollars, count_fp], ...], "no_dollars": [...]}}
    # with dollar-denominated price strings (subpenny-capable) and fixed-point count strings, not the
    # integer-cents {"orderbook": {"yes": [[cents, count]]}} shape originally assumed.
    key = _key()
    def handler(request):
        assert request.headers["KALSHI-ACCESS-KEY"] == "kid-1"
        assert "KALSHI-ACCESS-SIGNATURE" in request.headers
        return httpx.Response(200, json={"orderbook_fp": {
            "yes_dollars": [["0.48", "100.00"], ["0.47", "50.00"]],
            "no_dollars": [["0.46", "80.00"]]}})
    q = _client_with(handler, key).get_quote("KXBTC15M-TEST")
    assert (q.yes_bid, q.no_bid, q.yes_ask, q.no_ask) == (48, 46, 54, 52)

def test_quote_empty_book():
    key = _key()
    def handler(request):
        return httpx.Response(200, json={"orderbook_fp": {"yes_dollars": [], "no_dollars": []}})
    q = _client_with(handler, key).get_quote("X")
    assert (q.yes_bid, q.yes_ask) == (0, 100)

def test_quote_near_dollar_bids_clamped_to_99():
    # Bids in [$0.995, $0.9999] would round to 100 cents under ROUND_HALF_UP, producing a
    # bid of 100 and a complementary ask of 0 -- outside the app-wide invariant that Kalshi
    # prices are integer cents 1-99. get_quote must clamp converted bids to 99 so asks
    # derived as 100 - bid stay in [1, 100].
    key = _key()
    def handler(request):
        return httpx.Response(200, json={"orderbook_fp": {
            "yes_dollars": [["0.9950", "10.00"]], "no_dollars": [["0.9999", "10.00"]]}})
    q = _client_with(handler, key).get_quote("X")
    assert (q.yes_bid, q.no_bid, q.yes_ask, q.no_ask) == (99, 99, 1, 1)

def test_quote_subpenny_rounds_to_nearest_cent():
    # Kalshi's BTC 15m markets trade at 0.1-cent ticks (e.g. "0.0010" = 0.1c); Quote stores whole cents,
    # so conversion must round rather than truncate/error.
    key = _key()
    def handler(request):
        return httpx.Response(200, json={"orderbook_fp": {
            "yes_dollars": [["0.0074", "10.00"]], "no_dollars": [["0.0024", "10.00"]]}})
    q = _client_with(handler, key).get_quote("X")
    assert (q.yes_bid, q.no_bid) == (1, 0)  # 0.74c -> rounds to 1c; 0.24c -> rounds to 0c

def test_get_markets_params():
    key = _key()
    def handler(request):
        assert request.url.params["series_ticker"] == "KXBTC15M"
        assert request.url.params["status"] == "settled"
        return httpx.Response(200, json={"markets": [], "cursor": ""})
    out = _client_with(handler, key).get_markets(series_ticker="KXBTC15M", status="settled")
    assert out["markets"] == []

def test_quote_carries_book_sizes():
    key = _key()
    def handler(request):
        return httpx.Response(200, json={"orderbook_fp": {
            "yes_dollars": [["0.47", "250"], ["0.46", "50"]],
            "no_dollars": [["0.46", "90"]]}})
    q = _client_with(handler, key).get_quote("X")
    assert (q.yes_bid, q.yes_bid_qty) == (47, 250)
    assert (q.no_bid, q.no_bid_qty) == (46, 90)

def test_quote_empty_book_zero_qty():
    key = _key()
    def handler(request):
        return httpx.Response(200, json={"orderbook_fp": {"yes_dollars": [], "no_dollars": []}})
    q = _client_with(handler, key).get_quote("X")
    assert (q.yes_bid_qty, q.no_bid_qty) == (0, 0)

def test_get_trades_and_parse_print():
    # Live shape (confirmed against api.elections.kalshi.com 2026-07-13): trade dicts carry
    # "yes_price_dollars"/"no_price_dollars" (dollar strings) and "count_fp" (fixed-point,
    # occasionally fractional), not the bare "yes_price"/"count" originally assumed -- same
    # "_dollars"/"_fp" migration pattern seen in get_quote's orderbook_fp. taker_side ("yes"/
    # "no") is the outcome the aggressor bought.
    key = _key()
    def handler(request):
        assert request.url.params["ticker"] == "M1"
        return httpx.Response(200, json={"trades": [
            {"trade_id": "abc", "ticker": "M1", "created_time": "2026-07-13T10:31:05Z",
             "yes_price_dollars": "0.4700", "no_price_dollars": "0.5300", "count_fp": "12.00",
             "taker_side": "no", "taker_book_side": "ask", "taker_outcome_side": "no"}],
            "cursor": ""})
    kc = _client_with(handler, key)
    out = kc.get_trades("M1")
    from btc_edge.kalshi import parse_print
    row = parse_print(out["trades"][0])
    assert row == ("abc", "M1", 1783938665, 47, 12, "no")

def test_parse_print_floors_fractional_fp_count():
    # count_fp can be fractional live (observed e.g. "4.98", "14.47"); trade_prints.count is
    # an INTEGER column, so parse_print must floor rather than error.
    from btc_edge.kalshi import parse_print
    row = parse_print({"trade_id": "x", "ticker": "M1", "created_time": "2026-07-13T10:31:05Z",
                       "yes_price_dollars": "0.19", "count_fp": "4.98", "taker_side": "yes"})
    assert row == ("x", "M1", 1783938665, 19, 4, "yes")

def test_parse_print_falls_back_to_bare_price_and_count_fields():
    # Defensive fallback for payload shapes using the originally-assumed bare field names.
    from btc_edge.kalshi import parse_print
    row = parse_print({"trade_id": "y", "ticker": "M1", "created_time": "2026-07-13T10:31:05Z",
                       "yes_price": "0.47", "count": "12", "taker_side": "no"})
    assert row == ("y", "M1", 1783938665, 47, 12, "no")

def test_cancel_and_get_orders_paths():
    # Live-verified 2026-07-13 against the demo API (see config.toml discovery notes): DELETE
    # /portfolio/orders/{id} (the brief's originally-assumed cancel path) is deprecated (410
    # deprecated_v1_order_endpoint, same family as create_order's deprecation below) -- the real
    # cancel path is DELETE /portfolio/events/orders/{id}. GET /portfolio/orders (listing) is
    # UNCHANGED and confirmed live-still-valid (200, not deprecated).
    key = _key()
    seen = []
    def handler(request):
        seen.append((request.method, request.url.path))
        if request.method == "DELETE":
            return httpx.Response(200, json={"order_id": "o1", "status": "canceled"})
        return httpx.Response(200, json={"orders": []})
    kc = _client_with(handler, key)
    kc.cancel_order("o1")
    kc.get_orders(ticker="M1", status="resting")
    assert ("DELETE", "/trade-api/v2/portfolio/events/orders/o1") in seen
    assert any(p == "/trade-api/v2/portfolio/orders" and m == "GET" for m, p in seen)

def test_create_order_v2_path_and_body_buy_yes():
    # Live-verified 2026-07-13 against the demo API: POST /portfolio/orders (the brief's
    # originally-assumed create path/body -- action="buy"/side="yes"|"no", yes_price/no_price
    # integer cents) is DEAD: it now 410s with {"error":{"code":"deprecated_v1_order_endpoint"}}.
    # The real, live-confirmed create surface is POST /portfolio/events/orders with a "V2" body:
    # side is "bid"(buy yes)/"ask"(sell yes -- there is no separate "no" side), count/price are
    # fixed-point STRINGS (not ints). Confirmed schema-valid live: this exact shape against a
    # real open KXBTC15M demo market returned 400 insufficient_balance (Kalshi validates the
    # body before checking balance) -- NOT a validation/shape error. See config.toml.
    key = _key()
    seen = []
    def handler(request):
        seen.append((request.method, request.url.path, request.content))
        return httpx.Response(201, json={"order_id": "o1", "fill_count": "0.00",
                                         "remaining_count": "1.00", "ts_ms": 1783969302000})
    kc = _client_with(handler, key)
    out = kc.create_order("M1", "yes", 1, 2, "cid-1")
    assert out["order_id"] == "o1"
    method, path, content = seen[0]
    assert (method, path) == ("POST", "/trade-api/v2/portfolio/events/orders")
    import json
    body = json.loads(content)
    assert body == {"ticker": "M1", "side": "bid", "count": "1.00", "price": "0.0200",
                     "time_in_force": "good_till_canceled",
                     "self_trade_prevention_type": "taker_at_cross",
                     "client_order_id": "cid-1"}

def test_create_order_buy_no_maps_to_ask_with_complement_price():
    # buy NO @ 42c has no direct V2 representation (no "no" book side) -- it is placed as an
    # ask (sell YES) at the complementary price, matching parse_fill's/get_quote's existing
    # 100-minus-price convention used elsewhere for yes/no complements.
    key = _key()
    seen = []
    def handler(request):
        seen.append(request.content)
        return httpx.Response(201, json={"order_id": "o2"})
    kc = _client_with(handler, key)
    kc.create_order("M1", "no", 5, 42, "cid-2")
    import json
    body = json.loads(seen[0])
    assert body["side"] == "ask"
    assert body["price"] == "0.5800"   # 100 - 42 = 58c
    assert body["count"] == "5.00"

def test_parse_fill_no_side_price_complement():
    f = {"order_id": "o1", "trade_id": "t9", "ticker": "M1", "side": "no",
         "count": "7", "yes_price_dollars": "0.42", "created_time": "2026-07-13T10:31:05Z",
         "is_taker": False}
    from btc_edge.kalshi import parse_fill
    out = parse_fill(f)
    assert out["kalshi_order_id"] == "o1" and out["side"] == "no"
    assert out["price_cents"] == 58        # 100 - 42: our NO cost
    assert out["count"] == 7 and out["is_taker"] is False

def test_parse_fill_prefers_outcome_side_and_direct_no_price():
    # V2 docs (docs.kalshi.com/api-reference/portfolio/get-fills, NOT independently observed on
    # a live fill -- the demo account has $0 balance, see config.toml "residual gap" note):
    # "side" is deprecated in favor of "outcome_side" (yes/no), and fills carry BOTH
    # yes_price_dollars and no_price_dollars (like trade prints do), so a NO-side fill's cost
    # should be read directly from no_price_dollars rather than always complementing yes_price.
    from btc_edge.kalshi import parse_fill
    f = {"order_id": "o5", "trade_id": "t5", "ticker": "M1", "outcome_side": "no",
         "count_fp": "3.00", "yes_price_dollars": "0.41", "no_price_dollars": "0.59",
         "created_time": "2026-07-13T10:31:05Z", "is_taker": True}
    out = parse_fill(f)
    assert out["side"] == "no" and out["price_cents"] == 59 and out["count"] == 3

def test_parse_fill_uses_fill_id_and_ts_fallback_when_legacy_fields_absent():
    from btc_edge.kalshi import parse_fill
    f = {"order_id": "o6", "fill_id": "f6", "ticker": "M1", "outcome_side": "yes",
         "count_fp": "2.00", "yes_price_dollars": "0.31", "ts": 1783969302,
         "is_taker": False}
    out = parse_fill(f)
    assert out["trade_id"] == "f6" and out["ts"] == 1783969302 and out["price_cents"] == 31
