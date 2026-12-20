"""Coin Optimizer: bucketing + aggregation logic (pure, network-free)."""
from __future__ import annotations

import coin_optimizer as co


def test_buckets_cover_24h():
    assert co._buckets(4) == [(0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)]
    assert co._buckets(24) == [(0, 24)]
    assert co._buckets(6) == [(0, 6), (6, 12), (12, 18), (18, 24)]
    assert co._buckets(5) == co._buckets(4)


def test_bucket_of():
    b = co._buckets(4)
    assert co._bucket_of(3, b) == (0, 4)
    assert co._bucket_of(4, b) == (4, 8)
    assert co._bucket_of(23, b) == (20, 24)
    assert co._bucket_of(-1, b) is None


def test_hour_of_parses_observed_at():
    assert co._hour_of("2026-07-14 09:31:05") == 9
    assert co._hour_of(None) is None
    assert co._hour_of("garbage") is None


def test_agg_per_contract_and_winrate():
    trades = [{"pnlUsd": 0.30, "won": True}, {"pnlUsd": -0.80, "won": False},
              {"pnlUsd": 0.30, "won": True}]
    a = co._agg(trades)
    assert a["n"] == 3 and a["wins"] == 2
    assert a["winRate"] == round(2 / 3, 4)
    assert abs(a["netCents"] - (sum(t["pnlUsd"] for t in trades) / 3 * 100)) < 1e-2


def test_agg_empty():
    a = co._agg([])
    assert a["n"] == 0 and a["winRate"] is None and a["netCents"] == 0.0


def test_luck_check_flags_a_sweep_that_only_matches_chance():
    aggs = [{"n": 50, "t": 2.5}] * 3 + [{"n": 50, "t": 0.1}] * 97 + [{"n": 5, "t": 9.0}]
    lc = co._luck_check(aggs, 30)
    assert lc["eligible"] == 100 and lc["significant"] == 3 and lc["expectedByChance"] == 2.5
    assert lc["beatsChance"] is False
    assert co._luck_check([{"n": 50, "t": 3.0}] * 40 + [{"n": 50, "t": 0.0}] * 60, 30)["beatsChance"]


def test_holdout_verdict():
    assert co._holdout_verdict(None) == "TOO FEW"
    assert co._holdout_verdict({"n": 10, "t": 5.0}) == "TOO FEW"
    assert co._holdout_verdict({"n": 80, "t": 2.4}) == "PASS"
    assert co._holdout_verdict({"n": 80, "t": 0.9}) == "UNPROVEN"
    assert co._holdout_verdict({"n": 80, "t": -1.0}) == "FAIL"
