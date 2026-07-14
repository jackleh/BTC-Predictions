import dataclasses
import json

import pytest

from btc_edge import cli, replay, replay_v2, store, webapp
from btc_edge.config import Config

# Task 9 replay fixture pattern (same STATS/MARK/M2/_seed as tests/test_replay_v2.py),
# reused here to hand-verify the `collect` per-fill ledger record.
STATS = {"horizon_min": 15, "buckets": {"_all": {"n": 1000, "mean_bps": 0.0,
         "std_bps": 20.0, "mean_abs_bps": 15.0, "p_up": 0.5}}}
MARK = 1783868400


class M2:
    version = "vstub"; train_end_ts = 0
    feature_names: list = []  # no flow names -> needs_flow gate stays False
    def __init__(self, p): self.p = p
    def predict_p_up(self, f): return self.p


def _seed(tmp_path, result="yes", low2=46, high2=58):
    conn = store.connect(str(tmp_path / "t.db"))
    rows = [store.Candle("binance", MARK - 3600 + i * 60, 100, 100, 100,
                         100.0, 1) for i in range(80)]
    store.insert_candles(conn, rows)
    store.upsert_kalshi_market(conn, ticker="M1", series="S", open_ts=MARK,
        close_ts=MARK + 900, strike=100.0, result=result, raw_json="{}")
    cnd = []
    for m in range(1, 14):
        lo, hi = (low2, high2) if m == 2 else (50, 50)
        cnd.append(("M1", MARK + m * 60, 47, 48, 50, 200, lo, hi))
    store.insert_kalshi_candles(conn, cnd)
    return conn


def test_collect_records_one_fill_with_expected_fields(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=46)
    collected = []
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(), collect=collected, fill_mode="candles")
    # Same fill as test_replay_v2.test_maker_replay_fill_and_win: order rests at
    # minute 1 (p_hat=.55 -> yes@48c), minute 2's candle low=46<=48 triggers the fill.
    assert r.trades == 1 and r.orders_filled == 1
    assert len(collected) == 1
    rec = collected[0]
    assert rec["ticker"] == "M1"
    assert rec["minute"] == 2
    assert rec["ts"] == MARK + 120  # fill minute's ts (open_ts + 2*60)
    assert rec["side"] == "yes"
    assert rec["price_cents"] == 48
    assert rec["contracts"] == 20
    assert rec["p_hat"] == 0.55
    assert rec["market_mid"] == 0.475  # (47+48)/200 at decision minute 1
    assert rec["result"] == "yes"
    assert rec["won"] is True


def test_collect_none_default_leaves_existing_behavior_untouched(tmp_path):
    # collect=None (the default, no argument passed) must produce the exact same
    # ReplayResult as the pre-existing (Task 9) call signature.
    conn = _seed(tmp_path, result="yes", low2=46)
    r_default = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(), fill_mode="candles")
    assert r_default.trades == 1 and r_default.orders_filled == 1
    assert r_default.pnl_cents == 1040


def test_collect_no_fill_appends_nothing(tmp_path):
    conn = _seed(tmp_path, result="yes", low2=49, high2=51)  # never reaches 48
    collected = []
    r = replay_v2.run_maker_replay(conn, M2(0.55), STATS, Config(), collect=collected, fill_mode="candles")
    assert r.trades == 0
    assert collected == []


# --- /api/ledger endpoint ---

def _ledger_app(tmp_path, *, models_dir):
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db, models_dir=str(models_dir))
    app = webapp.create_app(cfg)
    app.testing = True
    return app


def test_ledger_endpoint_returns_generated_file(tmp_path):
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    payload = {"generated_ts": 123, "model_version": "v202607131233",
               "records": [{"ts": 100, "ticker": "M1", "leg": "binance"}]}
    (models_dir / "ledger.json").write_text(json.dumps(payload))
    app = _ledger_app(tmp_path, models_dir=models_dir)
    r = app.test_client().get("/api/ledger")
    assert r.status_code == 200
    assert r.get_json() == payload


def test_ledger_endpoint_404_when_missing(tmp_path):
    app = _ledger_app(tmp_path, models_dir=tmp_path / "models")
    r = app.test_client().get("/api/ledger")
    assert r.status_code == 404
    assert r.get_json() == {"error": "ledger not generated"}


# --- CLI export-ledger orchestration (legs merged, sorted by ts, "leg" tagged) ---

def test_export_ledger_cli_merges_legs_sorted_by_ts(tmp_path, monkeypatch):
    def fake_run_maker_replay(conn, model, stats, cfg, price_source="binance", collect=None, fill_mode="prints"):
        if collect is not None:
            if price_source == "binance":
                collect.append({"ts": 200, "ticker": "A", "minute": 2, "side": "yes",
                                 "price_cents": 48, "contracts": 20, "p_hat": 0.55,
                                 "market_mid": 0.475, "result": "yes", "won": True})
            elif price_source == "coinbase":
                collect.append({"ts": 100, "ticker": "B", "minute": 2, "side": "no",
                                 "price_cents": 45, "contracts": 10, "p_hat": 0.40,
                                 "market_mid": 0.45, "result": "no", "won": True})
        return replay.ReplayResult()

    class StubModel:
        version = "vstub_ledger"
        train_end_ts = 0
        def predict_p_up(self, f): return 0.5

    monkeypatch.setattr("btc_edge.replay_v2.run_maker_replay", fake_run_maker_replay)
    monkeypatch.setattr("btc_edge.model.load", lambda models_dir: StubModel())
    monkeypatch.setattr("btc_edge.movestats.load_stats", lambda path: STATS)

    db = str(tmp_path / "t.db")
    store.connect(db).close()
    cfg = dataclasses.replace(Config(), db_path=db)
    monkeypatch.setattr("btc_edge.cli.load_config", lambda: cfg)

    out_path = tmp_path / "ledger.json"
    cli.main(["export-ledger", "--out", str(out_path)])

    payload = json.loads(out_path.read_text())
    assert payload["model_version"] == "vstub_ledger"
    assert isinstance(payload["generated_ts"], int)
    records = payload["records"]
    assert [r["ts"] for r in records] == [100, 200]  # sorted by ts, legs merged
    assert records[0]["leg"] == "coinbase"
    assert records[1]["leg"] == "binance"
    assert records[0]["ticker"] == "B" and records[1]["ticker"] == "A"
