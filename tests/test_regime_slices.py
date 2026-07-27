from analysis.regime import slices


def test_session_buckets():
    assert slices.session_of(0) == "00-06"
    assert slices.session_of(5) == "00-06"
    assert slices.session_of(6) == "06-12"
    assert slices.session_of(13) == "12-18"
    assert slices.session_of(23) == "18-24"


def test_quintile_edges_and_bucket():
    xs = list(range(100))  # 0..99
    edges = slices.quintile_edges(xs)
    assert len(edges) == 4
    assert slices.quintile_bucket(0, edges) == "q1"
    assert slices.quintile_bucket(99, edges) == "q5"
    # every value lands in exactly one bucket, all five occupied
    got = {slices.quintile_bucket(x, edges) for x in xs}
    assert got == {"q1", "q2", "q3", "q4", "q5"}


def test_mid_band():
    assert slices.mid_band(0.10) == "<=0.20"
    assert slices.mid_band(0.20) == "<=0.20"
    assert slices.mid_band(0.30) == "0.20-0.35"
    assert slices.mid_band(0.50) == "0.35-0.65"
    assert slices.mid_band(0.75) == "0.65-0.80"
    assert slices.mid_band(0.95) == ">0.80"


def test_spread_band():
    assert slices.spread_band(1) == "1-2"
    assert slices.spread_band(2) == "1-2"
    assert slices.spread_band(4) == "3-5"
    assert slices.spread_band(10) == "6-10"
    assert slices.spread_band(15) == ">10"
    assert slices.spread_band(None) == "unknown"


def test_hour_from_mark_ts():
    # 1785189134 = 2026-07-27 21:52:14 UTC
    assert slices.utc_hour(1785189134) == 21
