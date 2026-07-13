import json
import httpx
from btc_edge import prices

def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))

def test_coinbase_parse_and_order():
    payload = [[120, 99.0, 101.0, 100.0, 100.5, 3.0],
               [60, 98.0, 100.0, 99.0, 100.0, 2.0]]
    def handler(request):
        assert request.url.host == "api.exchange.coinbase.com"
        assert request.url.params["granularity"] == "60"
        return httpx.Response(200, json=payload)
    out = prices.fetch_coinbase_1m(_client(handler), 60, 120)
    assert [c.ts for c in out] == [60, 120]
    assert out[0].close == 100.0 and out[0].source == "coinbase"

def test_kraken_last_completed_close():
    payload = {"error": [], "result": {"XXBTZUSD": [
        [60, "100.0", "101.0", "99.0", "100.5", "100.2", "5.0", 10],
        [120, "100.5", "102.0", "100.0", "101.0", "101.0", "4.0", 8]],
        "last": 60}}
    def handler(request):
        return httpx.Response(200, json=payload)
    ts, close = prices.fetch_kraken_last_close(_client(handler))
    assert (ts, close) == (60, 100.5)

def test_divergence_bps():
    assert abs(prices.divergence_bps(100.0, 100.1) - 9.9995) < 0.01
    assert prices.divergence_bps(100.0, 100.0) == 0.0

def test_completed_only_drops_in_progress_bucket():
    from btc_edge.store import Candle
    now = 1783869305  # 5s into the current minute
    boundary = (now // 60) * 60
    older = Candle("coinbase", boundary - 60, 1, 1, 1, 1, 1)   # completed minute
    current = Candle("coinbase", boundary, 1, 1, 1, 1, 1)      # in-progress minute
    out = prices.completed_only([older, current], now)
    assert out == [older]

def test_completed_only_keeps_everything_strictly_before_boundary():
    from btc_edge.store import Candle
    now = 1783869360  # exactly on a minute boundary
    boundary = now
    at_boundary = Candle("coinbase", boundary, 1, 1, 1, 1, 1)
    before = Candle("coinbase", boundary - 120, 1, 1, 1, 1, 1)
    out = prices.completed_only([before, at_boundary], now)
    assert out == [before]
