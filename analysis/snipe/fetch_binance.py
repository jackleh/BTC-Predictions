"""Download Binance BTCUSDT 1-second klines (public daily zips), verify the
published sha256, and store one float64[86400] close array per UTC day (NaN = no kline).

Usage: python -I fetch_binance.py START END OUT_DIR   (YYYY-MM-DD, inclusive)
"""
import csv, hashlib, io, os, sys, time, zipfile
from datetime import date, datetime, timedelta, timezone

import httpx
import numpy as np

BASE = "https://data.binance.vision/data/spot/daily/klines/BTCUSDT/1s/BTCUSDT-1s-{}.zip"


def parse_day(blob: bytes, day: date) -> np.ndarray:
    start = int(datetime(day.year, day.month, day.day, tzinfo=timezone.utc).timestamp())
    out = np.full(86400, np.nan)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        with z.open(z.namelist()[0]) as f:
            for row in csv.reader(io.TextIOWrapper(f)):
                if not row[0].isdigit(): continue
                ts = int(row[0]); ts //= 1_000_000 if ts > 10**14 else 1000
                out[ts - start] = float(row[4])
    return out


def main(a, b, out):
    os.makedirs(out, exist_ok=True)
    d, end = date.fromisoformat(a), date.fromisoformat(b)
    with httpx.Client(timeout=60) as cl:
        while d <= end:
            p = os.path.join(out, f"{d}.npy")
            if not os.path.exists(p):
                u = BASE.format(d)
                r = cl.get(u)
                if r.status_code == 404: print(d, "404 (not published)", flush=True); d += timedelta(1); continue
                r.raise_for_status()
                want = cl.get(u + ".CHECKSUM").text.split()[0]
                if hashlib.sha256(r.content).hexdigest() != want: sys.exit(f"checksum mismatch {d}")
                arr = parse_day(r.content, d); np.save(p, arr)
                print(d, "missing secs", int(np.isnan(arr).sum()), flush=True); time.sleep(0.2)
            d += timedelta(1)


if __name__ == "__main__":
    main(*sys.argv[1:4])
