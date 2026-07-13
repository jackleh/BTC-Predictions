import dataclasses
import os
import tomllib

@dataclasses.dataclass(frozen=True)
class Config:
    mode: str = "paper"
    series_ticker: str = "KXBTC15M"
    horizon_minutes: int = 15
    entry_delay_s: int = 5
    min_ev_cents: float = 2.0
    kelly_sizing: bool = True
    kelly_fraction: float = 0.25
    flat_contracts: int = 10
    max_contracts: int = 100
    max_bankroll_pct: float = 0.05
    bankroll_cents: int = 100_000
    max_daily_loss_cents: int = 5_000
    max_consecutive_losses: int = 6
    max_spread_cents: int = 6
    divergence_bps: float = 20.0
    db_path: str = "data/btc_edge.db"
    models_dir: str = "models"
    killswitch_path: str = "KILLSWITCH"
    kalshi_base: str = "https://api.elections.kalshi.com/trade-api/v2"
    gate_passed: bool = False
    kalshi_key_id: str = ""
    kalshi_private_key_path: str = ""

def load_config(path: str | None = None) -> Config:
    raw: dict = {}
    path = path or "config.toml"
    if os.path.exists(path):
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    gate = raw.pop("gate", {})
    raw["gate_passed"] = bool(gate.get("passed", False))
    raw["kalshi_key_id"] = os.environ.get("KALSHI_API_KEY_ID", "")
    raw["kalshi_private_key_path"] = os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
    known = {f.name for f in dataclasses.fields(Config)}
    cfg = Config(**{k: v for k, v in raw.items() if k in known})
    if cfg.mode == "live" and not cfg.gate_passed:
        raise ValueError("mode=live requires [gate] passed=true (both validation tracks)")
    if cfg.mode not in ("paper", "live"):
        raise ValueError(f"unknown mode {cfg.mode!r}")
    return cfg
