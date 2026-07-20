import dataclasses
import logging
import os
import sqlite3
import time
import pathlib

@dataclasses.dataclass(frozen=True)
class Candle:
    source: str; ts: int; open: float; high: float; low: float; close: float; volume: float

@dataclasses.dataclass(frozen=True)
class Quote:
    ticker: str; ts: int; yes_bid: int; yes_ask: int; no_bid: int; no_ask: int
    yes_bid_qty: int = 0
    no_bid_qty: int = 0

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
CREATE TABLE IF NOT EXISTS paper_orders(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  prediction_id INTEGER, ticker TEXT NOT NULL, side TEXT NOT NULL,
  price_cents INTEGER NOT NULL, contracts INTEGER NOT NULL,
  filled_contracts INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'open',
  placed_ts INTEGER NOT NULL, closed_ts INTEGER);
CREATE TABLE IF NOT EXISTS trade_prints(
  trade_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, ts INTEGER NOT NULL,
  yes_price INTEGER NOT NULL, count INTEGER NOT NULL, taker_side TEXT);
CREATE INDEX IF NOT EXISTS idx_trade_prints_ticker_ts ON trade_prints(ticker, ts);
-- built once on first connect against a pre-index DB (~30-90s on 30M rows, one-time);
-- required because prints_since is on the daemon's 30s poll path
CREATE TABLE IF NOT EXISTS live_orders(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  kalshi_order_id TEXT UNIQUE, client_order_id TEXT NOT NULL,
  prediction_id INTEGER, ticker TEXT NOT NULL, env TEXT NOT NULL,
  side TEXT NOT NULL, price_cents INTEGER NOT NULL, contracts INTEGER NOT NULL,
  filled_contracts INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'working',
  placed_ts INTEGER NOT NULL, closed_ts INTEGER);
-- Operational anomaly log (demo ops canary, spec 2026-07-16). One row per
-- anomaly on the real order path; no P&L semantics whatsoever.
CREATE TABLE IF NOT EXISTS ops_events(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  ts INTEGER NOT NULL,
  env TEXT NOT NULL,
  ticker TEXT,
  kind TEXT NOT NULL,
  detail TEXT);
CREATE INDEX IF NOT EXISTS idx_ops_events_ts ON ops_events(ts);
-- Full order-book snapshots (data-retention pass 2026-07-16: we already
-- fetch every level each quote tick; keep them). yes/no are JSON arrays of
-- [price_cents, qty], unsorted as received.
CREATE TABLE IF NOT EXISTS orderbook_snaps(
  ticker TEXT NOT NULL, ts INTEGER NOT NULL,
  yes TEXT NOT NULL, no TEXT NOT NULL,
  PRIMARY KEY(ticker, ts));
-- Cross-source spot checks (kraken divergence reads were fetched and
-- dropped before this pass).
CREATE TABLE IF NOT EXISTS spot_prices(
  source TEXT NOT NULL, ts INTEGER NOT NULL, price REAL NOT NULL,
  PRIMARY KEY(source, ts));
-- Account balance over time (live/demo envs; was read once at startup).
CREATE TABLE IF NOT EXISTS balance_snaps(
  env TEXT NOT NULL, ts INTEGER NOT NULL, balance_cents INTEGER NOT NULL,
  PRIMARY KEY(env, ts));
-- Outbound Kalshi API health, aggregated into hourly per-endpoint buckets
-- (health page 2026-07-16). Bounded growth: one row per (hour, env,
-- endpoint) regardless of call volume.
CREATE TABLE IF NOT EXISTS api_health(
  hour_ts INTEGER NOT NULL,
  env TEXT NOT NULL,
  endpoint TEXT NOT NULL,
  calls INTEGER NOT NULL DEFAULT 0,
  errors INTEGER NOT NULL DEFAULT 0,
  err_429 INTEGER NOT NULL DEFAULT 0,
  err_5xx INTEGER NOT NULL DEFAULT 0,
  total_latency_ms INTEGER NOT NULL DEFAULT 0,
  max_latency_ms INTEGER NOT NULL DEFAULT 0,
  last_ok_ts INTEGER,
  last_err_ts INTEGER,
  PRIMARY KEY(hour_ts, env, endpoint));
CREATE TABLE IF NOT EXISTS challenger_models(
  model_id TEXT PRIMARY KEY,
  model_group TEXT NOT NULL,
  models_dir TEXT NOT NULL,
  knobs_json JSON NOT NULL,
  enabled INTEGER NOT NULL DEFAULT 1,
  created_ts INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS challenger_predictions(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id TEXT NOT NULL,
  mark_ts INTEGER NOT NULL, ticker TEXT, p_up REAL, baseline_p REAL,
  strike REAL, typical_move_bps REAL, features JSON, model_version TEXT,
  decided TEXT, reason TEXT, created_ts INTEGER);
CREATE TABLE IF NOT EXISTS challenger_orders(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id TEXT NOT NULL,
  prediction_id INTEGER, ticker TEXT NOT NULL, side TEXT NOT NULL,
  price_cents INTEGER NOT NULL, contracts INTEGER NOT NULL,
  filled_contracts INTEGER NOT NULL DEFAULT 0,
  status TEXT NOT NULL DEFAULT 'open',
  placed_ts INTEGER NOT NULL, closed_ts INTEGER,
  on_book INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS challenger_trades(
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  model_id TEXT NOT NULL,
  prediction_id INTEGER, ticker TEXT, mode TEXT, side TEXT,
  contracts INTEGER, price_cents INTEGER, fee_cents INTEGER, ts INTEGER,
  status TEXT NOT NULL DEFAULT 'open', result TEXT, pnl_cents INTEGER,
  on_book INTEGER NOT NULL DEFAULT 1);
CREATE INDEX IF NOT EXISTS idx_chal_orders_model_ticker
  ON challenger_orders(model_id, ticker, status);
CREATE INDEX IF NOT EXISTS idx_chal_trades_model_ticker
  ON challenger_trades(model_id, ticker, status);
CREATE INDEX IF NOT EXISTS idx_chal_preds_model_mark
  ON challenger_predictions(model_id, mark_ts);
"""

def _migrate(conn) -> None:
    def cols(table):
        return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
    for table, col in (("quotes", "yes_bid_qty"), ("quotes", "no_bid_qty"),
                       ("kalshi_candles", "yes_low"), ("kalshi_candles", "yes_high")):
        if col not in cols(table):
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {col} INTEGER")
    # on_book: 1 = counts toward the money ledger (bankroll, risk halts,
    # Track B); 0 = model-record only (trade taken while the money book was
    # halted -- the daemon never stops testing the model, only the flow of
    # (paper) money halts). Existing rows predate halted-continuation: on-book.
    for table in ("trades", "paper_orders"):
        if "on_book" not in cols(table):
            conn.execute(
                f"ALTER TABLE {table} ADD COLUMN on_book INTEGER NOT NULL DEFAULT 1")
    conn.commit()

def connect(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(_SCHEMA)
    _migrate(conn)
    return conn


def connect_ro(db_path: str) -> sqlite3.Connection:
    """Open a read-only connection to an existing database.

    Args:
        db_path: Path to the database file

    Returns:
        sqlite3.Connection in read-only mode

    Raises:
        FileNotFoundError: If the database file does not exist
    """
    # Check that the file exists before attempting to open it
    # (sqlite's ro-mode error message is cryptic)
    if not pathlib.Path(db_path).exists():
        raise FileNotFoundError(db_path)

    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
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

def record_api_call(conn, env: str, endpoint: str, status: int | None,
                    latency_ms: int, now: int | None = None) -> None:
    """Fold one outbound Kalshi call into its hourly health bucket.

    status None = transport-level failure (timeout, connection error) --
    counted as an error alongside HTTP >= 400. Never raises: health
    recording must not be able to break the request path it observes.
    """
    try:
        ts = int(now if now is not None else time.time())
        hour = ts - ts % 3600
        ok = status is not None and status < 400
        conn.execute(
            """INSERT INTO api_health(hour_ts, env, endpoint, calls, errors,
                 err_429, err_5xx, total_latency_ms, max_latency_ms,
                 last_ok_ts, last_err_ts)
               VALUES(?,?,?,1,?,?,?,?,?,?,?)
               ON CONFLICT(hour_ts, env, endpoint) DO UPDATE SET
                 calls = calls + 1,
                 errors = errors + excluded.errors,
                 err_429 = err_429 + excluded.err_429,
                 err_5xx = err_5xx + excluded.err_5xx,
                 total_latency_ms = total_latency_ms + excluded.total_latency_ms,
                 max_latency_ms = MAX(max_latency_ms, excluded.max_latency_ms),
                 last_ok_ts = COALESCE(excluded.last_ok_ts, last_ok_ts),
                 last_err_ts = COALESCE(excluded.last_err_ts, last_err_ts)""",
            (hour, env, endpoint, 0 if ok else 1,
             1 if status == 429 else 0,
             1 if (status is not None and status >= 500) else 0,
             latency_ms, latency_ms,
             ts if ok else None, None if ok else ts))
        conn.commit()
    except Exception:
        logging.getLogger("btc_edge").exception("record_api_call failed")

def api_health_summary(conn, env: str, since_ts: int) -> list[dict]:
    """Per-endpoint rollup of the hourly buckets at/after since_ts."""
    return [dict(r) for r in conn.execute(
        """SELECT endpoint,
                  SUM(calls) calls, SUM(errors) errors,
                  SUM(err_429) err_429, SUM(err_5xx) err_5xx,
                  SUM(total_latency_ms) total_latency_ms,
                  MAX(max_latency_ms) max_latency_ms,
                  MAX(last_ok_ts) last_ok_ts, MAX(last_err_ts) last_err_ts
           FROM api_health WHERE env=? AND hour_ts>=?
           GROUP BY endpoint ORDER BY calls DESC""", (env, since_ts))]

def api_health_hourly(conn, env: str, since_ts: int) -> list[dict]:
    """Hour-by-hour totals across endpoints (for the health page timeline)."""
    return [dict(r) for r in conn.execute(
        """SELECT hour_ts, SUM(calls) calls, SUM(errors) errors
           FROM api_health WHERE env=? AND hour_ts>=?
           GROUP BY hour_ts ORDER BY hour_ts""", (env, since_ts))]

def insert_orderbook_snap(conn, ticker: str, ts: int, yes: str, no: str) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO orderbook_snaps(ticker, ts, yes, no) VALUES(?,?,?,?)",
        (ticker, ts, yes, no))
    conn.commit()

def insert_spot_price(conn, source: str, ts: int, price: float) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO spot_prices(source, ts, price) VALUES(?,?,?)",
        (source, ts, price))
    conn.commit()

def insert_balance_snap(conn, env: str, ts: int, balance_cents: int) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO balance_snaps(env, ts, balance_cents) VALUES(?,?,?)",
        (env, ts, balance_cents))
    conn.commit()

def set_market_result(conn, ticker: str, result: str) -> None:
    """Persist a settlement result observed by the reconcile loop. Only fills
    a NULL -- backfill owns corrections, and an observed result never
    overwrites one already recorded."""
    conn.execute(
        "UPDATE kalshi_markets SET result=? WHERE ticker=? AND result IS NULL",
        (result, ticker))
    conn.commit()

def insert_quote(conn, q: Quote) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO quotes
           (ticker, ts, yes_bid, yes_ask, no_bid, no_ask, yes_bid_qty, no_bid_qty)
           VALUES(?,?,?,?,?,?,?,?)""", dataclasses.astuple(q))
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
                 price_cents, fee_cents, ts, on_book: int = 1) -> int:
    cur = conn.execute(
        """INSERT INTO trades(prediction_id,ticker,mode,side,contracts,price_cents,
           fee_cents,ts,on_book)
           VALUES(?,?,?,?,?,?,?,?,?)""",
        (prediction_id, ticker, mode, side, contracts, price_cents, fee_cents, ts,
         on_book))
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
    cur = conn.executemany(
        "INSERT OR IGNORE INTO kalshi_candles"
        "(ticker, ts, yes_bid, yes_ask, yes_close, volume, yes_low, yes_high) "
        "VALUES(?,?,?,?,?,?,?,?)", rows)
    conn.commit()
    return cur.rowcount

def insert_paper_order(conn, *, prediction_id, ticker, side, price_cents,
                       contracts, placed_ts, on_book: int = 1) -> int:
    cur = conn.execute(
        """INSERT INTO paper_orders(prediction_id,ticker,side,price_cents,contracts,
           placed_ts,on_book)
           VALUES(?,?,?,?,?,?,?)""",
        (prediction_id, ticker, side, price_cents, contracts, placed_ts, on_book))
    conn.commit()
    return cur.lastrowid

def mark_open_orders_off_book(conn, ticker: str) -> None:
    """Money-book halt began: open orders keep working for the model record,
    but the money ledger treats them as cancelled (live would cancel them)."""
    conn.execute("UPDATE paper_orders SET on_book=0 WHERE ticker=? AND status='open'",
                 (ticker,))
    conn.commit()

def cancel_paper_order(conn, order_id: int, ts: int) -> None:
    conn.execute("UPDATE paper_orders SET status='cancelled', closed_ts=? "
                 "WHERE id=? AND status='open'", (ts, order_id))
    conn.commit()

def record_order_fill(conn, order_id: int, add_contracts: int, ts: int) -> None:
    conn.execute("UPDATE paper_orders SET filled_contracts = MIN(filled_contracts + ?, contracts) "
                 "WHERE id=? AND status='open'", (add_contracts, order_id))
    conn.execute("""UPDATE paper_orders SET status='filled', closed_ts=?
                    WHERE id=? AND status='open' AND filled_contracts >= contracts""",
                 (ts, order_id))
    conn.commit()

def open_paper_orders(conn, ticker: str | None = None):
    if ticker:
        return conn.execute("SELECT * FROM paper_orders WHERE status='open' AND ticker=?",
                            (ticker,)).fetchall()
    return conn.execute("SELECT * FROM paper_orders WHERE status='open'").fetchall()

def insert_trade_prints(conn, rows: list[tuple]) -> int:
    cur = conn.executemany("INSERT OR IGNORE INTO trade_prints VALUES(?,?,?,?,?,?)", rows)
    conn.commit()
    return cur.rowcount

def prints_since(conn, ticker: str, after_ts: int):
    return conn.execute(
        "SELECT * FROM trade_prints WHERE ticker=? AND ts>? ORDER BY ts",
        (ticker, after_ts)).fetchall()

def insert_live_order(conn, *, kalshi_order_id, client_order_id, prediction_id, ticker,
                      env, side, price_cents, contracts, placed_ts) -> int:
    cur = conn.execute(
        """INSERT INTO live_orders(kalshi_order_id,client_order_id,prediction_id,ticker,
           env,side,price_cents,contracts,placed_ts)
           VALUES(?,?,?,?,?,?,?,?,?)""",
        (kalshi_order_id, client_order_id, prediction_id, ticker, env, side,
         price_cents, contracts, placed_ts))
    conn.commit()
    return cur.lastrowid

def close_live_order(conn, live_id: int, status: str, ts: int) -> None:
    conn.execute("UPDATE live_orders SET status=?, closed_ts=? "
                 "WHERE id=? AND status='working'", (status, ts, live_id))
    conn.commit()

def record_live_fill(conn, live_id: int, add_contracts: int, ts: int) -> None:
    conn.execute("UPDATE live_orders SET filled_contracts = MIN(filled_contracts + ?, contracts) "
                 "WHERE id=? AND status='working'", (add_contracts, live_id))
    conn.execute("""UPDATE live_orders SET status='filled', closed_ts=?
                    WHERE id=? AND status='working' AND filled_contracts >= contracts""",
                 (ts, live_id))
    conn.commit()

def apply_live_fill_txn(conn, *, live_id, state_key, prediction_id, ticker, side,
                        contracts, price_cents, fee_cents, ts, on_book: int = 1) -> int:
    """Apply one live fill ATOMICALLY: the dedupe-state claim, the live_orders
    fill increment (MIN clamp + auto-'filled' transition, same SQL as
    record_live_fill), and the trades INSERT commit together or not at all.

    Committing these across separate transactions is a real-money footgun:
    the fills endpoint repeats history, so a crash after the trades INSERT
    but before the dedupe claim would double-credit the fill on every
    subsequent poll, forever. One transaction, one commit; on any error the
    whole thing rolls back and the exception propagates to the caller (the
    engine logs it, and the untouched state means a clean retry next poll)."""
    try:
        conn.execute("INSERT OR REPLACE INTO state VALUES(?,?)", (state_key, "1"))
        conn.execute("UPDATE live_orders SET filled_contracts = MIN(filled_contracts + ?, contracts) "
                     "WHERE id=? AND status='working'", (contracts, live_id))
        conn.execute("""UPDATE live_orders SET status='filled', closed_ts=?
                        WHERE id=? AND status='working' AND filled_contracts >= contracts""",
                     (ts, live_id))
        cur = conn.execute(
            """INSERT INTO trades(prediction_id,ticker,mode,side,contracts,price_cents,
               fee_cents,ts,on_book)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (prediction_id, ticker, "live", side, contracts, price_cents, fee_cents,
             ts, on_book))
        conn.commit()
        return cur.lastrowid
    except Exception:
        conn.rollback()
        raise

def open_live_orders(conn, ticker: str | None = None, env: str | None = None):
    if ticker and env:
        return conn.execute("SELECT * FROM live_orders WHERE status='working' AND ticker=? AND env=?",
                            (ticker, env)).fetchall()
    elif ticker:
        return conn.execute("SELECT * FROM live_orders WHERE status='working' AND ticker=?",
                            (ticker,)).fetchall()
    elif env:
        return conn.execute("SELECT * FROM live_orders WHERE status='working' AND env=?",
                            (env,)).fetchall()
    return conn.execute("SELECT * FROM live_orders WHERE status='working'").fetchall()

def live_order_by_client_id(conn, client_order_id: str):
    return conn.execute("SELECT * FROM live_orders WHERE client_order_id=?",
                        (client_order_id,)).fetchone()
