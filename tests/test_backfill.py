import io
import zipfile
import httpx
from btc_edge import backfill, store

def _zip_bytes(csv_text: str, name: str) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr(name, csv_text)
    return buf.getvalue()

def test_month_range():
    assert backfill.month_range("2025-11", "2026-01") == ["2025-11", "2025-12", "2026-01"]

def test_parse_binance_zip():
    csv = "60000,100.0,101.0,99.0,100.5,12.0,119999,0,0,0,0,0\n" \
          "120000,100.5,102.0,100.0,101.0,8.0,179999,0,0,0,0,0\n"
    blob = _zip_bytes(csv, "BTCUSDT-1m-2026-01.csv")
    out = backfill.parse_binance_zip(blob, "2026-01")
    assert [c.ts for c in out] == [60, 120]
    assert out[1].close == 101.0 and out[1].source == "binance"

def test_backfill_skips_404(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    csv = "60000,100.0,101.0,99.0,100.5,12.0,119999,0,0,0,0,0\n"
    def handler(request):
        if "2026-01" in str(request.url):
            return httpx.Response(200, content=_zip_bytes(csv, "BTCUSDT-1m-2026-01.csv"))
        return httpx.Response(404)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    n = backfill.backfill_binance(client, conn, "2025-12", "2026-01")
    assert n == 1

def test_day_range():
    assert backfill.day_range("2026-06-29", "2026-07-02") == [
        "2026-06-29", "2026-06-30", "2026-07-01", "2026-07-02"]

def test_backfill_daily_skips_unpublished(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    csv = "60000,100.0,101.0,99.0,100.5,12.0,119999,0,0,0,0,0\n"
    def handler(request):
        url = str(request.url)
        assert "/spot/daily/klines/" in url
        if "2026-07-01" in url:
            return httpx.Response(200, content=_zip_bytes(csv, "BTCUSDT-1m-2026-07-01.csv"))
        return httpx.Response(404)   # 07-02 not yet published (T+1)
    client = httpx.Client(transport=httpx.MockTransport(handler))
    n = backfill.backfill_binance_daily(client, conn, "2026-07-01", "2026-07-02")
    assert n == 1
