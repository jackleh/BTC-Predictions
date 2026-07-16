"""Post-hoc risk-policy replay: fold the FULL paper trade stream under any
(daily cap, consecutive-loss) halt policy and see what the on-book ledger
would have been.

Valid for paper trades only, and only because paper's recorded stream is
halt-invariant: when the money book halts, the daemon keeps trading
identically off-book, so the stream contains every trade any policy could
have kept or dropped. (Live streams are NOT halt-invariant -- a live halt
cancels real orders -- so this fold must never be pointed at live trades.)

The fold mirrors the daemon's arithmetic (broker.risk_state_from_db +
scheduler.quote_iteration): at each PLACEMENT, the halt state is computed
from trades already SETTLED at that moment (placement + settle_lag_s),
scoped to placements at/after the current UTC midnight; both the daily-loss
sum and the loss streak reset at midnight. A placement while halted is
off-book under that policy.

Deliberately an analysis tool: the gate's official ledger stays the
pre-registered policy recorded contemporaneously by the daemon (see the
2026-07-16 discussion -- post-hoc folds are for choosing the policy, not
for being the evidence).
"""
import dataclasses

@dataclasses.dataclass
class PolicyResult:
    daily_cap_cents: int | None      # None = no daily cap
    max_consec: int | None           # None = no streak halt
    trades_total: int = 0
    trades_on_book: int = 0
    pnl_on_book_cents: int = 0
    wins_on_book: int = 0
    days: int = 0                    # distinct UTC days with >= 1 placement
    halted_days: int = 0             # days on which the halt tripped at all

    def result(self) -> dict:
        d = dataclasses.asdict(self)
        d["kept_fraction"] = (self.trades_on_book / self.trades_total
                              if self.trades_total else None)
        d["on_book_per_day"] = (self.trades_on_book / self.days
                                if self.days else None)
        return d

def risk_replay(trades, daily_cap_cents: int | None, max_consec: int | None,
                settle_lag_s: int = 900) -> dict:
    """trades: iterable of mappings with `ts` (placement epoch s) and
    `pnl_cents`, sorted by ts. Returns the PolicyResult dict."""
    r = PolicyResult(daily_cap_cents, max_consec)
    pending: list[tuple[int, int]] = []   # (placement_ts, pnl) awaiting settle
    settled_today: list[tuple[int, int]] = []
    day = None
    day_halted = False
    for t in trades:
        ts, pnl = t["ts"], t["pnl_cents"]
        d = ts // 86400
        if d != day:
            day = d
            r.days += 1
            day_halted = False
            # midnight reset mirrors the daemon: only placements >= the new
            # midnight count toward today's sum/streak. Pending settlements
            # from yesterday settle harmlessly into the dropped window.
            settled_today = [x for x in settled_today if x[0] // 86400 == d]
        # settle anything due by now (placement + lag <= this placement's ts)
        pending, due = ([p for p in pending if p[0] + settle_lag_s > ts],
                        [p for p in pending if p[0] + settle_lag_s <= ts])
        settled_today.extend(x for x in due if x[0] // 86400 == d)
        daily = sum(p for _, p in settled_today)
        consec = 0
        for _, p in reversed(settled_today):
            if p < 0:
                consec += 1
            else:
                break
        halted = ((daily_cap_cents is not None and daily <= -daily_cap_cents)
                  or (max_consec is not None and consec >= max_consec))
        r.trades_total += 1
        if halted:
            if not day_halted:
                day_halted = True
                r.halted_days += 1
            continue
        r.trades_on_book += 1
        r.pnl_on_book_cents += pnl
        r.wins_on_book += pnl > 0
        pending.append((ts, pnl))
    return r.result()

def render_table(results: list[dict]) -> str:
    hdr = (f"{'daily cap':>10} {'streak':>6} {'kept':>9} {'on-book':>7} "
           f"{'pnl$':>9} {'win%':>5} {'tr/day':>6} {'halt days':>9}")
    lines = [hdr, "-" * len(hdr)]
    for r in results:
        cap = "off" if r["daily_cap_cents"] is None else f"{r['daily_cap_cents']/100:.2f}"
        stk = "off" if r["max_consec"] is None else str(r["max_consec"])
        kept = (f"{100*r['kept_fraction']:.1f}%"
                if r["kept_fraction"] is not None else "-")
        wr = (f"{100*r['wins_on_book']/r['trades_on_book']:.1f}"
              if r["trades_on_book"] else "-")
        tpd = (f"{r['on_book_per_day']:.1f}"
               if r["on_book_per_day"] is not None else "-")
        lines.append(
            f"{cap:>10} {stk:>6} {kept:>9} {r['trades_on_book']:>7} "
            f"{r['pnl_on_book_cents']/100:>9.2f} {wr:>5} {tpd:>6} "
            f"{r['halted_days']:>9}")
    return "\n".join(lines)
