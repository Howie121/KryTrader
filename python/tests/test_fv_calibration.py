"""fv_calibration: scoring, rescaling and the vol-scale fit (synthetic, no DB)."""
from __future__ import annotations

import random

import pytest

import fv_calibration as fc


def test_rescale_identity_and_direction():
    assert fc.rescale(0.8, 1.0) == pytest.approx(0.8, abs=1e-9)
    assert 0.5 < fc.rescale(0.8, 2.0) < 0.8            # more vol: less confident
    assert fc.rescale(0.8, 0.5) > 0.8
    assert fc.rescale(0.5, 3.0) == pytest.approx(0.5)


def test_scores():
    assert fc.brier([1.0, 0.0], [1, 0]) == 0.0
    assert fc.log_loss([0.5, 0.5], [1, 0]) == pytest.approx(0.6931, abs=1e-4)
    rel = fc.reliability([0.05, 0.07, 0.95], [0, 1, 1])
    assert rel[0] == {"bucket": "0.0-0.1", "n": 2, "forecast": 0.06, "observed": 0.5}


def _overconfident(n, k_true, seed=3):
    """Outcomes drawn from true p; the 'model' reports p sharpened by k_true."""
    rnd = random.Random(seed)
    rows = []
    for _ in range(n):
        p_true = rnd.uniform(0.05, 0.95)
        rows.append({"model": fc.rescale(p_true, 1 / k_true), "market": p_true,
                     "won": int(rnd.random() < p_true), "asset": "BTC", "mins_left": 3})
    return rows


def test_fit_recovers_an_overconfident_models_scale():
    rows = _overconfident(3000, 1.6)
    k = fc.fit_k([r["model"] for r in rows], [r["won"] for r in rows])
    assert 1.4 <= k <= 1.8
    rep = fc.report(rows)
    assert rep["volScale"]["helpsOnTest"] is True
    assert "does not beat" in rep["verdict"]               # the market here is the truth


def test_too_few_rows():
    assert fc.report(_overconfident(10, 1.0))["verdict"].startswith("TOO FEW")


def test_drift_alarm_flags_a_model_behind_the_market():
    rows = _overconfident(400, 2.5)
    rep = fc.report(rows)
    assert rep["drift"]["n"] == 100 and rep["drift"]["behindMarket"] is True
    honest = [dict(r, model=r["market"]) for r in rows]
    assert fc.report(honest)["drift"]["behindMarket"] is False


def test_rows_from_conn_filters_env_and_unsettled():
    import sqlite3
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE crypto15m_signals (id INTEGER PRIMARY KEY, model_prob REAL, up_prob REAL,"
                " up_won INTEGER, asset TEXT, mins_left REAL, resolved INTEGER, close_time TEXT, kalshi_env TEXT)")
    con.executemany("INSERT INTO crypto15m_signals (model_prob, up_prob, up_won, asset, mins_left, resolved,"
                    " close_time, kalshi_env) VALUES (?,?,?,?,?,?,?,?)", [
                        (0.7, 0.6, 1, "BTC", 3, 1, "2026-12-20T01:00:00Z", "production"),
                        (0.7, 0.6, None, "BTC", 3, 0, "2026-12-20T01:15:00Z", "production"),
                        (0.2, 0.3, 0, "ETH", 3, 1, "2026-12-20T01:00:00Z", "demo")])
    assert len(fc.rows_from_conn(con, "production")) == 1 and len(fc.rows_from_conn(con)) == 2


def test_vol_scale_setting_is_clamped_and_changes_the_model():
    import config
    assert config.merge_with_defaults({})["crypto15m_vol_scale"] == 1.0
    assert config.merge_with_defaults({"crypto15m_vol_scale": 9})["crypto15m_vol_scale"] == 3.0
    import crypto15m
    sharp = crypto15m.settlement_up_prob(101.0, 100.0, 0.002, 5.0)
    calm = crypto15m.settlement_up_prob(101.0, 100.0, 0.002 * 2, 5.0)
    assert 0.5 < calm < sharp
