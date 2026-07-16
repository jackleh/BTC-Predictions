from btc_edge.risk_replay import risk_replay

DAY = 86400


def _t(ts, pnl):
    return {"ts": ts, "pnl_cents": pnl}


def test_no_policy_keeps_everything():
    trades = [_t(1000, -300), _t(2000, -300), _t(3000, 500)]
    r = risk_replay(trades, None, None)
    assert r["trades_on_book"] == 3 and r["kept_fraction"] == 1.0
    assert r["pnl_on_book_cents"] == -100 and r["halted_days"] == 0


def test_daily_cap_halts_after_settlement_not_placement():
    # Loser placed at t=1000 settles at t=1900 (lag 900). A trade placed at
    # t=1500 must still be ON-book (loss not yet settled); one placed at
    # t=2000 sees the settled -600 <= -500 -> off-book.
    trades = [_t(1000, -600), _t(1500, -100), _t(2000, 999)]
    r = risk_replay(trades, 500, None)
    assert r["trades_on_book"] == 2
    assert r["pnl_on_book_cents"] == -700   # the 999 winner never happened
    assert r["halted_days"] == 1


def test_midnight_resets_daily_sum():
    trades = [_t(1000, -600),            # day 0: trips the cap once settled
              _t(3000, 100),             # day 0: off-book (halted)
              _t(DAY + 100, 200),        # day 1: fresh book, on-book again
              _t(DAY + 2000, 300)]
    r = risk_replay(trades, 500, None)
    assert r["trades_on_book"] == 3      # only the day-0 post-halt trade dropped
    assert r["pnl_on_book_cents"] == -600 + 200 + 300
    assert r["days"] == 2 and r["halted_days"] == 1


def test_consec_streak_halts_and_resets_on_win():
    ts = iter(range(1000, 100000, 2000))  # spaced > lag so each settles
    trades = [_t(next(ts), -10), _t(next(ts), -10), _t(next(ts), -10),
              _t(next(ts), 50),           # placed before 3rd settles? spacing 2000 > 900, settled: streak 3 -> halted at cap 3
              _t(next(ts), 50)]
    r = risk_replay(trades, None, 3)
    # 3 losers on-book; 4th placement sees streak 3 -> off; 5th still sees
    # streak 3 (no on-book win settled since) -> off.
    assert r["trades_on_book"] == 3
    assert r["pnl_on_book_cents"] == -30


def test_yesterdays_pending_settlement_never_pollutes_today():
    # Placement 100s before midnight settles 800s after midnight; the daemon
    # scopes daily P&L to placements >= midnight, so it must NOT count.
    trades = [_t(DAY - 100, -600), _t(DAY + 900, 100), _t(DAY + 2000, 100)]
    r = risk_replay(trades, 500, None)
    assert r["trades_on_book"] == 3      # no halt on day 1
    assert r["halted_days"] == 0
