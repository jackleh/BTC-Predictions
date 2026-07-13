import dataclasses
import json

import pytest

from btc_edge import store, webapp
from btc_edge.config import Config
from btc_edge.webapp import simulate

# Task 5 brief's 3-record fixture (hand-verified against decision.kelly_contracts
# and fees.taker_fee_cents directly before trusting):
#
#   r1 (yes, 48c, p_hat=.55, won): maker fee=0, cost=48.
#     kelly_contracts(0.55, 48, 0, 10000, 0.25) == 7 (verified via python -c).
#     pnl = 7 * (100-48) = +364 -> bank 10000 -> 10364.
#   r2 (no, 53c, p_hat=.40 -> p_no=.60, lost): maker fee=0, cost=53.
#     kelly_contracts(0.60, 53, 0, 10364, 0.25) == 7 (verified via python -c).
#     pnl = -7 * 53 = -371 -> bank 10364 -> 9993.
#   taker variant of r1: fees.taker_fee_cents(1, 48) == 2 -> cost 50 (not 48).
#     kelly_contracts(0.55, 48, 2, 10000, 0.25) == 5.
#     pnl (won) = 5 * (100-50) = +250 -> bank 10000 -> 10250.
R1 = {"ts": 1000, "ticker": "M1", "minute": 1, "side": "yes", "price_cents": 48,
      "contracts": 1, "p_hat": 0.55, "market_mid": 0.5, "result": "yes",
      "won": True, "leg": "binance"}
R2 = {"ts": 2000, "ticker": "M1", "minute": 2, "side": "no", "price_cents": 53,
      "contracts": 1, "p_hat": 0.40, "market_mid": 0.5, "result": "yes",
      "won": False, "leg": "binance"}


def test_simulate_kelly_maker_compounding_two_trade_fixture():
    # max_contracts=100 (Config's default): neither step exceeds it (r1=7, r2=7
    # per the hand-verified math above), so the cap is a no-op here.
    result = simulate([R1, R2], 10000, True, 0.25, 0, "maker", 100)
    assert result["final_bankroll_cents"] == 9993
    assert result["hit_rate"] == pytest.approx(0.5)
    assert result["n_trades"] == 2
    assert result["busted"] is False
    assert result["equity"][0] == [1000, 10364]
    assert result["equity"][-1] == [2000, 9993]


def test_simulate_taker_mode_changes_r1_cost_to_50():
    # fee=2 (taker_fee_cents(1,48)==2) -> cost 50 -> kelly_contracts(...)==5,
    # not the maker-mode 7 -> different final bankroll (10250, not 10364).
    result = simulate([R1], 10000, True, 0.25, 0, "taker", 100)
    assert result["final_bankroll_cents"] == 10250
    assert result["n_trades"] == 1
    assert result["hit_rate"] == pytest.approx(1.0)


def test_simulate_flat_mode_uses_fixed_stake_not_kelly():
    # flat=$5 (500c) // cost(48, maker) == 10 contracts (not kelly's 7).
    result = simulate([R1], 10000, False, 0.25, 500, "maker", 100)
    assert result["final_bankroll_cents"] == 10520  # 10000 + 10*(100-48)
    assert result["n_trades"] == 1


def test_simulate_downsamples_equity_to_500_keeping_first_and_last():
    records = [
        {"ts": i, "side": "yes", "price_cents": 50, "p_hat": 0.55, "won": i % 2 == 0}
        for i in range(1200)
    ]
    result = simulate(records, 1_000_000, True, 0.25, 0, "maker", 100)
    assert len(result["equity"]) <= 500
    assert result["equity"][0][0] == 0
    assert result["equity"][-1][0] == 1199
    assert result["busted"] is False
    assert result["n_trades"] == 1200  # bankroll stays large; every trade sizes >=1


def test_simulate_busted_when_flat_stake_exceeds_bankroll():
    # Flat mode is NOT bankroll-bounded (unlike kelly, which by construction can
    # never stake more than fraction*bankroll): a $1 bankroll with a $10 flat
    # stake on a loss drives the running bankroll negative, which floors to 0
    # and sets busted=True, stopping the simulation.
    record = {"ts": 500, "side": "yes", "price_cents": 50, "p_hat": 0.55, "won": False}
    result = simulate([record], 100, False, 0.25, 1000, "maker", 100)
    assert result["busted"] is True
    assert result["final_bankroll_cents"] == 0
    assert result["equity"][-1] == [500, 0]
    # Drawdown is computed on the FLOORED bankroll: busted = exactly 100%,
    # never more (reviewer-adjudicated semantics).
    assert result["max_drawdown_pct"] == pytest.approx(100.0)


def test_simulate_skips_record_when_contracts_round_to_zero():
    # flat=$0.10 (10c) // cost(48) == 0 -> skip, no trade, bankroll unchanged.
    record = {"ts": 1, "side": "yes", "price_cents": 48, "p_hat": 0.55, "won": True}
    result = simulate([record], 10000, False, 0.25, 10, "maker", 100)
    assert result["n_trades"] == 0
    assert result["final_bankroll_cents"] == 10000
    assert result["equity"] == [[1, 10000]]


def test_simulate_caps_kelly_contracts_at_max_contracts_with_huge_bankroll():
    # A $100,000 bankroll (10,000,000c) makes uncapped kelly sizing enormous:
    # kelly_contracts(0.55, 48, 0, 10_000_000, 0.25) == 7011 (verified via
    # python -c) -- max_contracts=100 must cap the trade to exactly 100, i.e.
    # pnl = 100*(100-48) = 5200, not 7011*52 = 364,572.
    record = {"ts": 1, "side": "yes", "price_cents": 48, "p_hat": 0.55, "won": True}
    result = simulate([record], 10_000_000, True, 0.25, 0, "maker", 100)
    assert result["n_trades"] == 1
    assert result["final_bankroll_cents"] == 10_000_000 + 100 * 52


def test_simulate_caps_flat_contracts_at_max_contracts_with_huge_flat_stake():
    # flat=$1000 (100,000c) // cost(48, maker) == 2083 contracts uncapped;
    # max_contracts=100 must cap the trade to exactly 100.
    record = {"ts": 1, "side": "yes", "price_cents": 48, "p_hat": 0.55, "won": True}
    result = simulate([record], 10_000_000, False, 0.25, 100_000, "maker", 100)
    assert result["n_trades"] == 1
    assert result["final_bankroll_cents"] == 10_000_000 + 100 * 52


# --- /api/simulate endpoint ---

def _sim_app(tmp_path, *, models_dir, records):
    db = str(tmp_path / "t.db")
    store.connect(db).close()
    models_dir.mkdir(exist_ok=True)
    payload = {"generated_ts": 123, "model_version": "vtest", "records": records}
    (models_dir / "ledger.json").write_text(json.dumps(payload))
    cfg = dataclasses.replace(Config(), db_path=db, models_dir=str(models_dir))
    app = webapp.create_app(cfg)
    app.testing = True
    return app


def test_api_simulate_matches_pure_function_kelly_maker(tmp_path):
    app = _sim_app(tmp_path, models_dir=tmp_path / "models", records=[R1, R2])
    r = app.test_client().get(
        "/api/simulate?bankroll=100&kelly=1&fraction=0.25&fees=maker")
    assert r.status_code == 200
    body = r.get_json()
    # bankroll=100 -> 10000c, flat query omitted -> flat_cents defaults from
    # cfg.flat_contracts (10 -> $10 -> 1000c), but kelly=1 so flat_cents is unused.
    # max_contracts=100 -> cfg.max_contracts (Config's default).
    assert body == simulate([R1, R2], 10000, True, 0.25, 1000, "maker", 100)
    assert body["final_bankroll_cents"] == 9993


def test_api_simulate_flat_mode_via_query_params(tmp_path):
    app = _sim_app(tmp_path, models_dir=tmp_path / "models", records=[R1, R2])
    r = app.test_client().get(
        "/api/simulate?bankroll=100&kelly=0&flat=5&fees=maker")
    assert r.status_code == 200
    body = r.get_json()
    # r1: flat 500c // 48 = 10 contracts, won -> +520 -> 10520.
    # r2: flat 500c // 53 = 9 contracts, lost -> -477 -> 10043.
    assert body["final_bankroll_cents"] == 10043
    assert body["n_trades"] == 2
    assert body["hit_rate"] == pytest.approx(0.5)


def test_api_simulate_404_when_ledger_missing(tmp_path):
    app = _sim_app(tmp_path, models_dir=tmp_path / "models", records=[])
    import os
    os.remove(tmp_path / "models" / "ledger.json")
    r = app.test_client().get("/api/simulate")
    assert r.status_code == 404
    assert r.get_json() == {"error": "ledger not generated"}
