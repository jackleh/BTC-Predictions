import argparse
import json
from .config import load_config

def main(argv=None):
    ap = argparse.ArgumentParser(prog="btc-edge")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("discover")
    args = ap.parse_args(argv)
    if args.cmd == "discover":
        from . import kalshi
        cfg = load_config()
        kc = kalshi.from_config(cfg)
        out = kc.get_markets(series_ticker=cfg.series_ticker, status="open")
        for m in out["markets"][:5]:
            print(json.dumps({k: m.get(k) for k in
                  ("ticker", "open_time", "close_time", "status",
                   "yes_bid", "yes_ask", "floor_strike", "cap_strike",
                   "rules_primary")}, indent=2, default=str))
