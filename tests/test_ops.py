import httpx
import pytest

from btc_edge import kalshi, live_engine, ops, store
from btc_edge.config import Config
from btc_edge.quoter import QuoteAction


def _conn(tmp_path):
    return store.connect(str(tmp_path / "t.db"))


def test_record_and_summary(tmp_path):
    conn = _conn(tmp_path)
    ops.record(conn, "demo", "rate_limited", None, "GET /markets: 429", now=1000)
    ops.record(conn, "demo", "order_rejected", "M1", "boom", now=2000)
    s = ops.summary(conn, since_ts=0)
    assert s["counts"] == {"rate_limited": 1, "order_rejected": 1}
    assert s["critical_total"] == 1
    assert s["critical"][0]["kind"] == "order_rejected"
    # window filter
    assert ops.summary(conn, since_ts=1500)["counts"] == {"order_rejected": 1}


def test_record_never_raises(tmp_path):
    conn = _conn(tmp_path)
    conn.close()  # any insert now fails internally
    ops.record(conn, "demo", "api_error", None, "x")  # must not raise


def test_critical_notify_throttled_per_hour(tmp_path, monkeypatch):
    conn = _conn(tmp_path)
    calls = []
    monkeypatch.setattr(ops.notify, "notify", lambda t, b: calls.append(t))
    ops.record(conn, "demo", "cancel_failed", "M1", "a", now=3600)
    ops.record(conn, "demo", "cancel_failed", "M1", "b", now=3700)  # same hour
    ops.record(conn, "demo", "cancel_failed", "M1", "c", now=7300)  # next hour
    assert len(calls) == 2
    # non-critical kinds never notify
    ops.record(conn, "demo", "rate_limited", None, "x", now=3800)
    assert len(calls) == 2


class _RejectingKC:
    def create_order(self, *a, **k):
        raise RuntimeError("insufficient balance")

    def cancel_order(self, order_id):
        raise RuntimeError("api down")


def test_engine_records_reject_and_cancel_events(tmp_path):
    conn = _conn(tmp_path)
    cfg = Config(env="demo")
    eng = live_engine.LiveOrderEngine(conn, _RejectingKC(), cfg)
    act = QuoteAction(op="place", side="yes", price_cents=48, contracts=2)
    eng.apply([act], "M1", lambda a: 1, now_ts=1000)
    # place failed -> order_rejected recorded; row still inserted ack-less
    s = ops.summary(conn, 0)
    assert s["counts"].get("order_rejected") == 1
    row = conn.execute("SELECT * FROM live_orders").fetchone()
    assert row["kalshi_order_id"] is None
    # give it a fake ack so cancel reaches the API and fails
    conn.execute("UPDATE live_orders SET kalshi_order_id='K1' WHERE id=?", (row["id"],))
    conn.commit()
    eng.apply([QuoteAction(op="cancel", order_id=row["id"])], "M1", lambda a: 1, 1100)
    assert ops.summary(conn, 0)["counts"].get("cancel_failed") == 1


class _OKCancelKC:
    def cancel_order(self, order_id):
        return {}


def test_engine_records_partial_fill_on_cancel(tmp_path):
    conn = _conn(tmp_path)
    cfg = Config(env="demo")
    eng = live_engine.LiveOrderEngine(conn, _OKCancelKC(), cfg)
    lid = store.insert_live_order(
        conn, kalshi_order_id="K2", client_order_id="be-9", prediction_id=9,
        ticker="M1", env="demo", side="yes", price_cents=40, contracts=10,
        placed_ts=900)
    conn.execute("UPDATE live_orders SET filled_contracts=4 WHERE id=?", (lid,))
    conn.commit()
    eng.apply([QuoteAction(op="cancel", order_id=lid)], "M1", lambda a: 1, 1000)
    s = ops.summary(conn, 0)
    assert s["counts"].get("partial_fill") == 1
    assert s["critical_total"] == 0  # informational, not critical


def test_client_hook_classifies_429_and_5xx(tmp_path):
    events = []
    def handler(request):
        if "rl" in str(request.url):
            return httpx.Response(429, json={})
        return httpx.Response(500, json={})
    http = httpx.Client(transport=httpx.MockTransport(handler),
                        base_url="https://x.test/trade-api/v2")
    kc = kalshi.KalshiClient("https://x.test/trade-api/v2", "kid", None, client=http)
    kc.ops_hook = lambda kind, ticker, detail: events.append((kind, detail))
    with pytest.raises(httpx.HTTPStatusError):
        kc._get("/rl")
    with pytest.raises(httpx.HTTPStatusError):
        kc._get("/boom")
    kinds = [k for k, _ in events]
    assert kinds == ["rate_limited", "api_error"]


def test_client_without_hook_is_silent(tmp_path):
    def handler(request):
        return httpx.Response(500, json={})
    http = httpx.Client(transport=httpx.MockTransport(handler),
                        base_url="https://x.test/trade-api/v2")
    kc = kalshi.KalshiClient("https://x.test/trade-api/v2", "kid", None, client=http)
    with pytest.raises(httpx.HTTPStatusError):
        kc._get("/boom")   # no hook, no crash, same exception as before
