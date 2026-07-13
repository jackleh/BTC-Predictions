import dataclasses
import os
import sqlite3
import time

@dataclasses.dataclass(frozen=True)
class Candle:
    source: str; ts: int; open: float; high: float; low: float; close: float; volume: float

@dataclasses.dataclass(frozen=True)
class Quote:
    ticker: str; ts: int; yes_bid: int; yes_ask: int; no_bid: int; no_ask: int

_SCHEMA = """
CREATE TABLE IF NOT EXISTS candles(
  source TEXT NOT NULL, ts INTEGER NOT NULL,
  open REAL, high REAL, low REAL, close REAL, volume REAL,
  PRIMARY KEY(source, ts));
CREATE TABLE IF NOT EXISTS kalshi_markets(
  ticker TEXT PRIMARY KEY, series TEXT, open_ts INTEGER, close_ts INTEGER,
  strike REAL, result TEXT, raw JSON);
CREATE TABLE IF NOT EXISTS kalshi_candles(
  ticker TEXT NOT NULL, ts INTEGER NOT NULL,
  yes_bid INTEGER, yes_ask INTEGER, yes_close INTEGER, volume INTEGER,
  PRIMARY KEY(ticker, ts));
CREATE TABLE IF NOT EXISTS quotes(
  ticker TEXT NOT NULL, ts INTEGER NOT NULL,
  yes_bid INTEGER, yes_ask INTEGER, no_bid INTEGER, no_ask INTEGER,
  PRIMARY KEY(ticker, ts));
CREATE TABLE IF NOT EXISTS predictions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  mark_ts INTEGER NOT NULL, ticker TEXT, p_up REAL, baseline_p REAL,
  strike REAL, typical_move_bps REAL, features JSON, model_version TEXT,
  decided TEXT, reason TEXT, created_ts INTEGER);
CREATE TABLE IF NOT EXISTS trades(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  prediction_id INTEGER, ticker TEXT, mode TEXT, side TEXT,
  contracts INTEGER, price_cents INTEGER, fee_cents INTEGER, ts INTEGER,
  status TEXT NOT NULL DEFAULT 'open', result TEXT, pnl_cents INTEGER);
CREATE TABLE IF NOT EXISTS gaps(mark_ts INTEGER PRIMARY KEY, noted_ts INTEGER);
CREATE TABLE IF NOT EXISTS state(key TEXT PRIMARY KEY, value TEXT);
"""

def connect(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    return conn

def insert_candles(conn, candles: list[Candle]) -> int:
    cur = conn.executemany(
        "INSERT OR IGNORE INTO candles VALUES(?,?,?,?,?,?,?)",
        [dataclasses.astuple(c) for c in candles])
    conn.commit()
    return cur.rowcount

def recent_closes(conn, source: str, end_ts: int, n: int) -> list[tuple[int, float]]:
    rows = conn.execute(
        "SELECT ts, close FROM candles WHERE source=? AND ts<=? ORDER BY ts DESC LIMIT ?",
        (source, end_ts, n)).fetchall()
    return [(r["ts"], r["close"]) for r in reversed(rows)]

def insert_quote(conn, q: Quote) -> None:
    conn.execute("INSERT OR REPLACE INTO quotes VALUES(?,?,?,?,?,?)", dataclasses.astuple(q))
    conn.commit()

def insert_prediction(conn, *, mark_ts, ticker, p_up, baseline_p, strike,
                      typical_move_bps, features_json, model_version, decided, reason) -> int:
    cur = conn.execute(
        """INSERT INTO predictions(mark_ts,ticker,p_up,baseline_p,strike,typical_move_bps,
           features,model_version,decided,reason,created_ts)
           VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
        (mark_ts, ticker, p_up, baseline_p, strike, typical_move_bps,
         features_json, model_version, decided, reason, int(time.time())))
    conn.commit()
    return cur.lastrowid

def insert_trade(conn, *, prediction_id, ticker, mode, side, contracts,
                 price_cents, fee_cents, ts) -> int:
    cur = conn.execute(
        """INSERT INTO trades(prediction_id,ticker,mode,side,contracts,price_cents,fee_cents,ts)
           VALUES(?,?,?,?,?,?,?,?)""",
        (prediction_id, ticker, mode, side, contracts, price_cents, fee_cents, ts))
    conn.commit()
    return cur.lastrowid

def open_trades(conn):
    return conn.execute("SELECT * FROM trades WHERE status='open'").fetchall()

def settle_trade(conn, trade_id: int, result: str, pnl_cents: int) -> None:
    conn.execute("UPDATE trades SET status='settled', result=?, pnl_cents=? WHERE id=?",
                 (result, pnl_cents, trade_id))
    conn.commit()

def insert_gap(conn, mark_ts: int) -> None:
    conn.execute("INSERT OR IGNORE INTO gaps VALUES(?,?)", (mark_ts, int(time.time())))
    conn.commit()

def get_state(conn, key: str):
    row = conn.execute("SELECT value FROM state WHERE key=?", (key,)).fetchone()
    return row["value"] if row else None

def set_state(conn, key: str, value: str) -> None:
    conn.execute("INSERT OR REPLACE INTO state VALUES(?,?)", (key, value))
    conn.commit()

def upsert_kalshi_market(conn, *, ticker, series, open_ts, close_ts, strike, result, raw_json) -> None:
    conn.execute("INSERT OR REPLACE INTO kalshi_markets VALUES(?,?,?,?,?,?,?)",
                 (ticker, series, open_ts, close_ts, strike, result, raw_json))
    conn.commit()

def insert_kalshi_candles(conn, rows: list[tuple]) -> int:
    cur = conn.executemany("INSERT OR IGNORE INTO kalshi_candles VALUES(?,?,?,?,?,?)", rows)
    conn.commit()
    return cur.rowcount
