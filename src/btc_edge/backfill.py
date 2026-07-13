import csv
import io
import zipfile
import httpx
from . import store
from .store import Candle

_URL = "https://data.binance.vision/data/spot/monthly/klines/BTCUSDT/1m/BTCUSDT-1m-{m}.zip"

def month_range(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    out = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m == 13:
            y, m = y + 1, 1
    return out

def parse_binance_zip(blob: bytes, month: str) -> list[Candle]:
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        name = z.namelist()[0]
        text = z.read(name).decode()
    out = []
    for row in csv.reader(io.StringIO(text)):
        if not row or not row[0].strip().isdigit():
            continue  # newer files may carry a header row
        ts_ms = int(row[0])
        # Some archives use microseconds; normalize to seconds.
        ts = ts_ms // 1_000_000 if ts_ms > 10**14 else ts_ms // 1000
        out.append(Candle("binance", ts, float(row[1]), float(row[2]),
                          float(row[3]), float(row[4]), float(row[5])))
    return out

def backfill_binance(client: httpx.Client, conn, start_month: str, end_month: str) -> int:
    total = 0
    for m in month_range(start_month, end_month):
        r = client.get(_URL.format(m=m), follow_redirects=True)
        if r.status_code == 404:
            continue
        r.raise_for_status()
        total += store.insert_candles(conn, parse_binance_zip(r.content, m))
    return total
