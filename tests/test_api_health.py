import dataclasses

import httpx

from btc_edge import kalshi, store, webapp
from btc_edge.config import Config


def test_norm_endpoint_collapses_tickers():
    assert (kalshi.norm_endpoint("GET", "/markets/KXBTC15M-26JUL161630-30/orderbook")
            == "GET /markets/{ticker}/orderbook")
    assert kalshi.norm_endpoint("GET", "/markets") == "GET /markets"
    assert (kalshi.norm_endpoint("POST", "/portfolio/orders")
            == "POST /portfolio/orders")
    # series ticker (no dash) is NOT collapsed -- per-series buckets are fine
    assert (kalshi.norm_endpoint("GET", "/series/KXBTC15M/markets")
            == "GET /series/KXBTC15M/markets")


def test_record_api_call_buckets_and_rolls_up(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    h = 7200  # bucket hour
    store.record_api_call(conn, "prod", "GET /markets", 200, 50, now=h + 10)
    store.record_api_call(conn, "prod", "GET /markets", 200, 150, now=h + 20)
    store.record_api_call(conn, "prod", "GET /markets", 429, 30, now=h + 30)
    store.record_api_call(conn, "prod", "GET /markets", None, 10000, now=h + 40)
    store.record_api_call(conn, "prod", "GET /markets", 503, 60, now=h + 3700)  # next hour
    store.record_api_call(conn, "demo", "GET /markets", 200, 40, now=h + 50)    # other env
    rows = store.api_health_summary(conn, "prod", since_ts=0)
    assert len(rows) == 1
    r = rows[0]
    assert r["calls"] == 5 and r["errors"] == 3
    assert r["err_429"] == 1 and r["err_5xx"] == 1
    assert r["max_latency_ms"] == 10000
    assert r["last_ok_ts"] == h + 20 and r["last_err_ts"] == h + 3700
    hourly = store.api_health_hourly(conn, "prod", since_ts=0)
    assert [(x["calls"], x["errors"]) for x in hourly] == [(4, 2), (1, 1)]
    # env isolation
    assert store.api_health_summary(conn, "demo", 0)[0]["calls"] == 1


def test_record_api_call_never_raises(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    conn.close()
    store.record_api_call(conn, "prod", "GET /x", 200, 5)  # must not raise


def test_client_health_hook_times_all_requests(tmp_path):
    seen = []
    def handler(request):
        if "boom" in str(request.url):
            return httpx.Response(500, json={})
        return httpx.Response(200, json={"ok": True})
    http = httpx.Client(transport=httpx.MockTransport(handler),
                        base_url="https://x.test/trade-api/v2")
    kc = kalshi.KalshiClient("https://x.test/trade-api/v2", "kid", None, client=http)
    kc.health_hook = lambda ep, status, ms: seen.append((ep, status))
    kc._get("/markets/KXBTC15M-26JUL161630-30/orderbook")
    try:
        kc._get("/boom")
    except httpx.HTTPStatusError:
        pass
    assert seen == [("GET /markets/{ticker}/orderbook", 200), ("GET /boom", 500)]


def test_client_health_hook_records_transport_failure(tmp_path):
    seen = []
    def handler(request):
        raise httpx.ConnectTimeout("nope")
    http = httpx.Client(transport=httpx.MockTransport(handler),
                        base_url="https://x.test/trade-api/v2")
    kc = kalshi.KalshiClient("https://x.test/trade-api/v2", "kid", None, client=http)
    kc.health_hook = lambda ep, status, ms: seen.append((ep, status))
    try:
        kc._get("/markets")
    except httpx.ConnectTimeout:
        pass
    assert seen == [("GET /markets", None)]


def test_api_health_endpoint_shows_prod_and_demo(tmp_path):
    prod_db = str(tmp_path / "prod.db")
    demo_db = str(tmp_path / "demo.db")
    conn = store.connect(prod_db)
    store.record_api_call(conn, "prod", "GET /markets", 200, 50, now=1000)
    dconn = store.connect(demo_db)
    store.record_api_call(dconn, "demo", "POST /portfolio/orders", 200, 90, now=1000)
    dconn.close()
    cfg = dataclasses.replace(Config(), db_path=prod_db, demo_db_path=demo_db)
    app = webapp.create_app(cfg, now_fn=lambda: 2000)
    app.testing = True
    data = app.test_client().get("/api/health").get_json()
    assert len(data["daemons"]) == 2
    prod, demo = data["daemons"]
    assert prod["env"] == "prod" and prod["total_calls_24h"] == 1
    assert prod["endpoints"][0]["endpoint"] == "GET /markets"
    assert prod["endpoints"][0]["last_ok_age_s"] == 1000
    assert demo["env"] == "demo"
    assert demo["endpoints"][0]["endpoint"] == "POST /portfolio/orders"
    assert data["daemons"][0]["ops"]["critical_total"] == 0


def test_api_health_endpoint_omits_missing_demo_db(tmp_path):
    prod_db = str(tmp_path / "prod.db")
    store.connect(prod_db).close()
    cfg = dataclasses.replace(Config(), db_path=prod_db,
                              demo_db_path=str(tmp_path / "nope.db"))
    app = webapp.create_app(cfg, now_fn=lambda: 2000)
    app.testing = True
    data = app.test_client().get("/api/health").get_json()
    assert len(data["daemons"]) == 1

def test_health_page_renders(tmp_path):
    prod_db = str(tmp_path / "prod.db")
    store.connect(prod_db).close()
    cfg = dataclasses.replace(Config(), db_path=prod_db,
                              demo_db_path=str(tmp_path / "nope.db"))
    app = webapp.create_app(cfg)
    app.testing = True
    r = app.test_client().get("/health")
    assert r.status_code == 200 and b"API Health" in r.data
