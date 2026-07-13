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
