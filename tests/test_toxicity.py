import dataclasses
import sqlite3

from btc_edge import toxicity
from btc_edge.config import Config
from btc_edge.quoter import QuoteAction, RestingOrder


def cfg_with(**kw):
    return dataclasses.replace(Config(), **kw)


def test_toxic_sides_disabled_and_none_raw():
    assert toxicity.toxic_sides(None, cfg_with(toxicity_pull_drift=0.02)) == set()
    assert toxicity.toxic_sides((-0.5, -50.0), cfg_with()) == set()


def test_toxic_sides_drift_only_sign_semantics():
    cfg = cfg_with(toxicity_pull_drift=0.02)
    # drift toward yes = -0.03: toxic for a YES rest, favorable for NO
    assert toxicity.toxic_sides((-0.03, 0.0), cfg) == {"yes"}
    assert toxicity.toxic_sides((0.03, 0.0), cfg) == {"no"}
    # boundary: exactly -threshold is NOT toxic (strictly less than)
    assert toxicity.toxic_sides((-0.02, 0.0), cfg) == set()


def test_toxic_sides_mom_only_and_both():
    cfg = cfg_with(toxicity_pull_mom_bps=2.0)
    assert toxicity.toxic_sides((0.0, -2.5), cfg) == {"yes"}
    assert toxicity.toxic_sides((0.0, 2.5), cfg) == {"no"}
    both = cfg_with(toxicity_pull_drift=0.02, toxicity_pull_mom_bps=2.0)
    # drift says yes-toxic, momentum says no-toxic -> both pulled (OR rule)
    assert toxicity.toxic_sides((-0.03, 2.5), both) == {"yes", "no"}


def _mem_conn():
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE quotes(ticker TEXT, ts INTEGER,
        yes_bid INTEGER, yes_ask INTEGER, no_bid INTEGER, no_ask INTEGER,
        yes_bid_qty INTEGER, no_bid_qty INTEGER)""")
    return conn


def test_raw_signals_reads_prior_quote_window():
    conn = _mem_conn()
    # prior quote at now-60 with mid 0.50; current mid 0.46 -> drift -0.04
    conn.execute("INSERT INTO quotes VALUES('T', 940, 45, 55, 45, 55, 10, 10)")
    raw = toxicity.raw_signals(conn, "T", 1000, mid_now=0.46, ret_1m=-0.0003)
    assert raw is not None
    drift, mom = raw
    assert abs(drift - (-0.04)) < 1e-9
    assert abs(mom - (-3.0)) < 1e-9  # ret_1m * 1e4


def test_raw_signals_fail_open():
    conn = _mem_conn()
    assert toxicity.raw_signals(conn, "T", 1000, 0.5, 0.0) is None  # no quote
    # quote outside the [now-120, now-45] window -> None
    conn.execute("INSERT INTO quotes VALUES('T', 990, 45, 55, 45, 55, 10, 10)")
    assert toxicity.raw_signals(conn, "T", 1000, 0.5, 0.0) is None
    # degenerate prior book -> None
    conn.execute("INSERT INTO quotes VALUES('T', 940, 0, 0, 0, 0, 0, 0)")
    assert toxicity.raw_signals(conn, "T", 1000, 0.5, 0.0) is None


def test_filter_acts():
    open_orders = [RestingOrder(7, "T", "yes", 45, 1),
                   RestingOrder(8, "T", "no", 45, 1)]
    acts = [QuoteAction(op="place", side="yes", price_cents=46, contracts=1),
            QuoteAction(op="cancel", order_id=8)]
    new, suppressed, cancelled = toxicity.filter_acts(acts, open_orders, {"yes"})
    # yes place dropped; cancel for open yes order 7 added; cancel 8 kept
    assert suppressed is True and cancelled is True
    assert all(a.op == "cancel" for a in new)
    assert {a.order_id for a in new} == {7, 8}
    # empty toxic set = passthrough
    same, s2, c2 = toxicity.filter_acts(acts, open_orders, set())
    assert same == acts and s2 is False and c2 is False
