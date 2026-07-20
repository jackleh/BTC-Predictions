from btc_edge import store

def _cols(conn, table):
    return {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}

def test_challenger_tables_created(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    tables = {r["name"] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"challenger_models", "challenger_predictions",
            "challenger_orders", "challenger_trades"} <= tables

def test_challenger_columns(tmp_path):
    conn = store.connect(str(tmp_path / "t.db"))
    assert _cols(conn, "challenger_models") >= {
        "model_id", "model_group", "models_dir", "knobs_json", "enabled", "created_ts"}
    assert _cols(conn, "challenger_predictions") >= {
        "id", "model_id", "mark_ts", "ticker", "p_up", "model_version", "decided", "reason"}
    assert _cols(conn, "challenger_orders") >= {
        "id", "model_id", "prediction_id", "ticker", "side", "price_cents",
        "contracts", "filled_contracts", "status", "placed_ts", "on_book"}
    assert _cols(conn, "challenger_trades") >= {
        "id", "model_id", "prediction_id", "ticker", "side", "contracts",
        "price_cents", "fee_cents", "ts", "status", "result", "pnl_cents", "on_book"}
