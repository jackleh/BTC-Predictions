# tests/test_leaderboard.py
from btc_edge import store, leaderboard as L, challengers as C
from btc_edge.config import Config

def _settled_incumbent(conn, side, price, contracts, result, p_up, ticker="T"):
    pid = store.insert_prediction(conn, mark_ts=1, ticker=ticker, p_up=p_up,
        baseline_p=0.5, strike=1.0, typical_move_bps=1.0, features_json="{}",
        model_version="v", decided=f"rest_{side}", reason="")
    tid = store.insert_trade(conn, prediction_id=pid, ticker=ticker, mode="paper",
        side=side, contracts=contracts, price_cents=price, fee_cents=0, ts=1, on_book=1)
    store.settle_trade(conn, tid, result, contracts * 100 - contracts * price if side == result else -contracts * price)

def _settled_challenger(conn, model_id, side, price, contracts, result, p_up, on_book=1):
    b = C.ChallengerBook(conn, model_id)
    pid = b.insert_prediction(mark_ts=1, ticker="T", p_up=p_up, baseline_p=0.5,
        strike=1.0, typical_move_bps=1.0, features_json="{}", model_version="v",
        decided=f"rest_{side}", reason="")
    tid = b.insert_trade(prediction_id=pid, ticker="T", side=side, contracts=contracts,
        price_cents=price, fee_cents=0, ts=1, on_book=on_book)
    conn.commit()
    pnl = contracts * 100 - contracts * price if side == result else -contracts * price
    conn.execute("UPDATE challenger_trades SET status='settled', result=?, pnl_cents=? WHERE id=?",
                 (result, pnl, tid))
    conn.commit()

def test_summarize_incumbent(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _settled_incumbent(conn, "yes", 40, 10, "yes", 0.6)   # +600
    s = L.summarize(conn, pred_table="predictions", trade_table="trades",
                    order_table="paper_orders")
    assert s["settled"] == 1 and s["wins"] == 1 and s["pnl_cents"] == 600

def test_summarize_challenger_scoped(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _settled_challenger(conn, "m1", "yes", 40, 10, "yes", 0.6)
    _settled_challenger(conn, "m2", "no", 55, 10, "yes", 0.4)   # m2 loses
    s1 = L.summarize(conn, pred_table="challenger_predictions",
        trade_table="challenger_trades", order_table="challenger_orders", model_id="m1")
    s2 = L.summarize(conn, pred_table="challenger_predictions",
        trade_table="challenger_trades", order_table="challenger_orders", model_id="m2")
    assert s1["pnl_cents"] == 600 and s2["pnl_cents"] == -550

def test_gate_flag_requires_bar(tmp_path):
    assert L.gate_flag({"days": 20, "settled": 400, "pnl_cents": 100,
                        "brier_model": 0.19, "brier_market": 0.21}) is True
    assert L.gate_flag({"days": 20, "settled": 400, "pnl_cents": 100,
                        "brier_model": 0.22, "brier_market": 0.21}) is False  # brier
    assert L.gate_flag({"days": 3, "settled": 50, "pnl_cents": 100,
                        "brier_model": 0.19, "brier_market": 0.21}) is False  # too short

def test_gate_flag_boundaries(tmp_path):
    base = {"days": 20, "brier_model": 0.19, "brier_market": 0.21}
    # settled boundary: _REQ_TRADES = 300
    assert L.gate_flag({**base, "settled": 299, "pnl_cents": 100}) is False
    assert L.gate_flag({**base, "settled": 300, "pnl_cents": 100}) is True
    # pnl_cents boundary: must be strictly positive
    assert L.gate_flag({**base, "settled": 300, "pnl_cents": 0}) is False
    assert L.gate_flag({**base, "settled": 300, "pnl_cents": 1}) is True

def test_summarize_excludes_off_book(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    _settled_challenger(conn, "m1", "yes", 40, 10, "yes", 0.6)                 # on_book, +600
    _settled_challenger(conn, "m1", "yes", 40, 500, "yes", 0.6, on_book=0)     # off-book win, +30000
    s = L.summarize(conn, pred_table="challenger_predictions",
        trade_table="challenger_trades", order_table="challenger_orders", model_id="m1")
    # the off-book win's pnl (+30000, from 500 contracts) dwarfs the on-book
    # +600 -- confirm none of it leaked in.
    assert s["settled"] == 1 and s["wins"] == 1 and s["pnl_cents"] == 600
    assert L.gate_flag(s) is False

def test_build_groups_and_best(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    C.register_challengers(conn, [
        C.Challenger("v2-a", "v2", "models/v2", Config(), True),
        C.Challenger("v2-b", "v2", "models/v2", Config(), True)])
    _settled_challenger(conn, "v2-a", "yes", 40, 10, "yes", 0.6)   # +600
    _settled_challenger(conn, "v2-b", "yes", 40, 10, "no", 0.6)    # -400
    data = L.build(conn)
    assert "v2" in data["groups"]
    assert data["groups"]["v2"]["best"] == "v2-a"   # higher P&L
    assert isinstance(L.render(data), str)

def test_render_show_all_and_group(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    C.register_challengers(conn, [
        C.Challenger("v2-a", "v2", "models/v2", Config(), True),
        C.Challenger("v2-b", "v2", "models/v2", Config(), True),
        C.Challenger("v3-a", "v3", "models/v3", Config(), True)])
    _settled_challenger(conn, "v2-a", "yes", 40, 10, "yes", 0.6)   # +600, best of v2
    _settled_challenger(conn, "v2-b", "yes", 40, 10, "no", 0.6)    # -400
    _settled_challenger(conn, "v3-a", "yes", 40, 10, "yes", 0.6)   # +600
    data = L.build(conn)

    # default (no show_all, no group filter): only each group's best is listed
    default_out = L.render(data)
    assert "v2-a" in default_out and "v2-b" not in default_out
    assert "v3-a" in default_out

    # show_all=True: every group member is listed
    all_out = L.render(data, show_all=True)
    assert "v2-a" in all_out and "v2-b" in all_out and "v3-a" in all_out

    # group="v2": drills into just that group, listing all its members,
    # and excludes other groups entirely
    group_out = L.render(data, group="v2")
    assert "v2-a" in group_out and "v2-b" in group_out
    assert "v3-a" not in group_out

def test_cli_leaderboard_runs(tmp_path, monkeypatch, capsys):
    import dataclasses
    from btc_edge import cli, store
    from btc_edge.config import Config
    dbp = str(tmp_path / "t.db")
    store.connect(dbp)
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: dataclasses.replace(Config(), db_path=dbp))
    cli.main(["leaderboard"])
    out = capsys.readouterr().out
    assert "incumbent" in out
