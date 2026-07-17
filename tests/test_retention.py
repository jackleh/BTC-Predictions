import json

import httpx

from btc_edge import kalshi, store


def test_book_sink_receives_full_parsed_depth(tmp_path):
    ob = {"orderbook_fp": {
        "yes_dollars": [["0.45", "10"], ["0.44", "25"], ["0.9999", "3"]],
        "no_dollars": [["0.52", "7"]]}}
    def handler(request):
        return httpx.Response(200, json=ob)
    http = httpx.Client(transport=httpx.MockTransport(handler),
                        base_url="https://x.test/trade-api/v2")
    kc = kalshi.KalshiClient("https://x.test/trade-api/v2", "kid", None, client=http)
    snaps = []
    kc.book_sink = lambda t, ts, yes, no: snaps.append((t, yes, no))
    q = kc.get_quote("M1")
    assert len(snaps) == 1
    t, yes, no = snaps[0]
    assert t == "M1"
    assert yes == [[45, 10], [44, 25], [99, 3]]   # every level, 99-clamped
    assert no == [[52, 7]]
    # quote itself unchanged by the sink: best yes bid is the clamped 99
    assert q.yes_bid == 99 and q.no_bid == 52


def test_book_sink_failure_never_breaks_quote(tmp_path):
    ob = {"orderbook_fp": {"yes_dollars": [["0.45", "10"]], "no_dollars": []}}
    http = httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=ob)),
        base_url="https://x.test/trade-api/v2")
    kc = kalshi.KalshiClient("https://x.test/trade-api/v2", "kid", None, client=http)
    def boom(*a):
        raise RuntimeError("sink broke")
    kc.book_sink = boom
    assert kc.get_quote("M1").yes_bid == 45   # no raise


def test_orderbook_snap_roundtrip(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    store.insert_orderbook_snap(conn, "M1", 1000,
                                json.dumps([[45, 10]]), json.dumps([]))
    row = conn.execute("SELECT * FROM orderbook_snaps").fetchone()
    assert json.loads(row["yes"]) == [[45, 10]]


def test_spot_and_balance_snaps(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    store.insert_spot_price(conn, "kraken", 60, 65000.5)
    store.insert_spot_price(conn, "kraken", 60, 65001.0)   # replace, same key
    assert conn.execute("SELECT price FROM spot_prices").fetchone()["price"] == 65001.0
    store.insert_balance_snap(conn, "demo", 3600, 14974)
    assert conn.execute(
        "SELECT balance_cents FROM balance_snaps").fetchone()["balance_cents"] == 14974


def test_set_market_result_fills_null_only(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    store.upsert_kalshi_market(conn, ticker="M1", series="S", open_ts=0,
                               close_ts=900, strike=1.0, result=None,
                               raw_json="{}")
    store.set_market_result(conn, "M1", "yes")
    assert conn.execute(
        "SELECT result FROM kalshi_markets").fetchone()["result"] == "yes"
    # backfill owns corrections: an observed result never overwrites
    store.set_market_result(conn, "M1", "no")
    assert conn.execute(
        "SELECT result FROM kalshi_markets").fetchone()["result"] == "yes"
