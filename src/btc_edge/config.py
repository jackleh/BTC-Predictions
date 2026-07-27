import dataclasses
import os
import tomllib

@dataclasses.dataclass(frozen=True)
class Config:
    mode: str = "paper"
    env: str = "prod"
    series_ticker: str = "KXBTC15M"
    horizon_minutes: int = 15
    entry_delay_s: int = 5
    min_ev_cents: float = 2.0
    kelly_sizing: bool = True
    kelly_fraction: float = 0.25
    # Toxicity pull (spec 2026-07-27): cancel/suppress a resting maker side
    # when its signed pre-fill signal is worse than -threshold. 0 = disabled
    # (byte-identical quoting). Signals defined in toxicity.py.
    toxicity_pull_drift: float = 0.0
    toxicity_pull_mom_bps: float = 0.0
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
    # Live-verified 2026-07-13 (see config.toml discovery notes): BOTH this host and the
    # previously-recorded alternative (demo-api.kalshi.co) are live and return identical,
    # authenticated responses for the same demo account. external-api.demo.kalshi.co is used as
    # the default because Kalshi's own docs (docs.kalshi.com/getting_started/demo_env) state it
    # is "the recommended Trade API root" for the demo environment.
    kalshi_demo_base: str = "https://external-api.demo.kalshi.co/trade-api/v2"
    gate_passed: bool = False
    kalshi_key_id: str = ""
    kalshi_private_key_path: str = ""
    execution: str = "maker"
    maker_margin_cents: float = 2.0
    # First interval minute (1-13) at which orders may be placed or the taker
    # fallback may fire. 1 = current behavior. Evaluation/prediction recording
    # is NOT gated -- only money placement (fills breakdown 2026-07-16 showed
    # minute-2 fills were the largest and worst-per-trade bucket: early fills
    # are informed flow picking off the fresh quote).
    quote_start_minute: int = 1
    # True: improve best bid by 1c when possible (first in queue -- also
    # first to be picked off). False: join the bid instead, keeping existing
    # queue depth ahead of us as an adverse-selection buffer.
    maker_improve: bool = True
    # Live-mode maker depth cap: cap each side's resting size to this
    # fraction of the side's displayed bid depth (never be the majority --
    # or, at 0 displayed depth, the ONLY -- liquidity). 0 disables the cap
    # entirely: needed on the demo exchange, whose book is frequently empty
    # per side (ops-canary finding #0, 2026-07-16: the cap silently zeroed
    # placement in every empty-book tick). Prod default 0.25 unchanged.
    maker_depth_cap_fraction: float = 0.25
    # Price-band selectivity (edge-lab theory D): entries whose own-side
    # price would exceed high_price_cents must clear an EXTRA
    # high_price_extra_margin_cents of edge (maker margin and taker min-EV
    # alike). Defaults disable the band entirely (101c is unreachable).
    # Motivation: 60-80c entries were the weakest fills band per-trade in
    # the 2026-07-16 breakdown.
    high_price_cents: int = 101
    high_price_extra_margin_cents: float = 0.0
    quote_loop_seconds: int = 30
    quote_window_start_s: int = 60
    quote_window_end_s: int = 780
    replay_fill_volume_fraction: float = 0.10
    replay_print_participation: float = 0.5
    snapshot_seconds: int = 20
    models_v2_dir: str = "models/v2"
    # Track B evidence epoch: the money book / go-live gate only count
    # on-book trades placed at/after this epoch second. Move it forward when
    # the strategy changes so each policy is judged on its own record; the
    # older trades stay stored (analysis, version comparisons) -- this
    # windows the evidence, it never deletes data. 0 = full history.
    track_b_start_ts: int = 0
    # Where the demo canary daemon's DB lives (config-demo.toml's db_path).
    # The health page reads it (read-only) to show both daemons side by
    # side; missing file = demo section simply omitted.
    demo_db_path: str = "data/btc_edge_demo.db"

# Knobs the web UI's Settings page may read/write (config.py stays the single
# authority on what is safely editable and what type each value must be).
# Strategy thresholds are included deliberately -- changing them restarts the
# Track B evidence clock, and the UI warns about exactly that.
UI_EDITABLE: dict[str, type] = {
    "bankroll_cents": int,
    "kelly_sizing": bool,
    "kelly_fraction": float,
    "flat_contracts": int,
    "max_contracts": int,
    "max_bankroll_pct": float,
    "max_daily_loss_cents": int,
    "max_consecutive_losses": int,
    "maker_margin_cents": float,
    "min_ev_cents": float,
    "toxicity_pull_drift": float,
    "toxicity_pull_mom_bps": float,
    "track_b_start_ts": int,
}

def _fmt_toml(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    return f"{v:g}" if isinstance(v, float) else str(v)

def update_config_file(path: str, changes: dict) -> None:
    """Rewrite whitelisted top-level keys in a config.toml, preserving every
    other line (comments included). New keys are inserted before the first
    section header so they stay top-level. The result is validated by
    load_config against a temp copy BEFORE the real file is touched; a
    validation failure leaves the original byte-identical. Raises ValueError
    on unknown/mistyped keys or a config that fails validation."""
    import re
    import tempfile
    for k, v in changes.items():
        want = UI_EDITABLE.get(k)
        if want is None:
            raise ValueError(f"key not editable: {k}")
        if want is bool:
            if not isinstance(v, bool):
                raise ValueError(f"{k} must be a bool")
        elif isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{k} must be a number")
    with open(path) as f:
        lines = f.readlines()
    remaining = dict(changes)
    section = None
    first_section_idx = len(lines)
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("["):
            section = stripped
            first_section_idx = min(first_section_idx, i)
            continue
        if section is not None:
            continue
        m = re.match(r"^([a-z_]+)\s*=", stripped)
        if m and m.group(1) in remaining:
            k = m.group(1)
            lines[i] = f"{k} = {_fmt_toml(UI_EDITABLE[k](remaining.pop(k)))}\n"
    insert = [f"{k} = {_fmt_toml(UI_EDITABLE[k](v))}\n"
              for k, v in remaining.items()]
    lines[first_section_idx:first_section_idx] = insert
    with tempfile.NamedTemporaryFile("w", suffix=".toml", delete=False) as tf:
        tf.writelines(lines)
        tmp = tf.name
    try:
        load_config(tmp)  # full validation, incl. unknown-key fail-loudly
    except Exception:
        os.unlink(tmp)
        raise
    os.replace(tmp, path)

def load_config(path: str | None = None) -> Config:
    raw: dict = {}
    path = path or "config.toml"
    if os.path.exists(path):
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    # Capture whether kalshi_base was explicitly set in TOML before env-var injection
    toml_had_base = "kalshi_base" in raw
    gate = raw.pop("gate", {})
    if unknown_gate := set(gate) - {"passed"}:
        raise ValueError(
            f"unknown [gate] key(s) in {path}: {', '.join(sorted(unknown_gate))}")
    raw["gate_passed"] = bool(gate.get("passed", False))
    raw["kalshi_key_id"] = os.environ.get("KALSHI_API_KEY_ID", "")
    raw["kalshi_private_key_path"] = os.environ.get("KALSHI_PRIVATE_KEY_PATH", "")
    known = {f.name for f in dataclasses.fields(Config)}
    # A typo'd key silently falling back to a default is a real risk-limit
    # footgun (e.g. max_daily_loss_cent = ... leaving the old cap active).
    if unknown := set(raw) - known:
        raise ValueError(
            f"unknown config key(s) in {path}: {', '.join(sorted(unknown))}")
    cfg = Config(**raw)
    if cfg.env not in ("prod", "demo"):
        raise ValueError(f"unknown env {cfg.env!r}")
    if cfg.env == "demo":
        cfg = dataclasses.replace(
            cfg,
            kalshi_base=(raw["kalshi_base"] if toml_had_base else cfg.kalshi_demo_base),
            kalshi_key_id=os.environ.get("KALSHI_DEMO_API_KEY_ID", ""),
            kalshi_private_key_path=os.environ.get("KALSHI_DEMO_PRIVATE_KEY_PATH", ""))
    if cfg.mode == "live" and cfg.env == "prod" and not cfg.gate_passed:
        raise ValueError("mode=live requires [gate] passed=true (both validation tracks)")
    if cfg.mode not in ("paper", "live"):
        raise ValueError(f"unknown mode {cfg.mode!r}")
    if cfg.execution not in ("maker", "taker"):
        raise ValueError(f"unknown execution {cfg.execution!r}")
    if not 0 < cfg.replay_print_participation <= 1:
        # Out-of-range participation (e.g. 5.0) would silently scale replay
        # fills 5x, corrupting every gate/replay number downstream.
        raise ValueError(
            f"replay_print_participation must be in (0, 1], got {cfg.replay_print_participation}")
    if cfg.mode == "live" and cfg.execution == "taker":
        # The live rails wire only the maker/quote-loop path: run_cycle's v1
        # taker entry is suppressed in maker mode (maker_mode_no_exec), and
        # its risk read is paper-scoped -- so a live+taker daemon would place
        # real taker orders blind to real live losses. Reject the combo
        # outright rather than ship an unsupported real-money path.
        raise ValueError("live mode requires execution=maker (taker live path unsupported)")
    if cfg.env == "demo" and cfg.db_path == Config().db_path:
        # Cheap guard (full fix deferred: trades has no env column). Without
        # a separate db_path, a demo live fill is indistinguishable from a
        # prod one in risk_state_from_db(mode="live") on a shared DB -- a
        # demo win could mask a real prod daily-loss halt. Force a separate
        # db_path for demo rather than ship that footgun.
        raise ValueError("env=demo must not use the production db_path; set a separate db_path")
    return cfg
