"""maker_backtest: maker vs taker on recorded 15m signals, fills from the tape."""
from __future__ import annotations

import asyncio
import sqlite3
from datetime import datetime, timezone

import pytest

import kalshi_api
import maker_backtest as mb

T0 = datetime(2026, 12, 1, 12, 0, tzinfo=timezone.utc).timestamp()


def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).isoformat().replace("+00:00", "Z")


def _sig(i, side="yes", ask_c=70, won=True, window=None):
    return {"ticker": f"KXBTC15M-{i}", "window": window or f"w{i}", "obs": T0,
            "close": T0 + 600, "side": side, "ask_c": ask_c, "won": won}


def _print(dt, taker, yes, n=5):
    return {"created_time": _iso(T0 + dt), "taker_side": taker,
            "yes_price_dollars": f"{yes:.4f}", "count_fp": f"{n:.2f}"}


def test_load_signals_maps_the_favorite_to_a_side_and_skips_junk():
    c = sqlite3.connect(":memory:")
    c.execute("""CREATE TABLE crypto15m_signals (ticker, close_time, observed_at, favorite,
                 entry_cost, up_won, resolved)""")
    c.executemany("INSERT INTO crypto15m_signals VALUES (?,?,?,?,?,?,1)", [
        ("A", _iso(T0 + 600), "2026-12-01 12:00:00", "up", 0.70, 1),
        ("B", _iso(T0 + 600), "2026-12-01 12:00:00", "down", 0.65, 1),
        ("C", _iso(T0 + 600), "2026-12-01 12:00:00", "down", 1.0, 0),   # ask 100c: nothing to rest under
        ("D", _iso(T0 + 600), "2026-12-01 12:00:00", None, 0.6, 0),
    ])
    s = {x["ticker"]: x for x in mb.load_signals(c)}
    assert set(s) == {"A", "B"}
    assert (s["A"]["side"], s["A"]["won"], s["A"]["obs"]) == ("yes", True, T0)
    assert (s["B"]["side"], s["B"]["ask_c"], s["B"]["won"]) == ("no", 65, False)


def test_maker_fills_only_on_trade_through_inside_its_window():
    sigs = [_sig(1), _sig(2), _sig(3), _sig(4), _sig(5)]
    tapes = {
        "KXBTC15M-1": [_print(10, "no", 0.66)],             # through 67c, in window: fill
        "KXBTC15M-2": [_print(10, "no", 0.67)],             # AT the limit: no fill
        "KXBTC15M-3": [_print(2, "no", 0.60)],              # before latency: no fill
        "KXBTC15M-4": [_print(61, "no", 0.60)],             # after the window: no fill
        "KXBTC15M-5": None,                                 # unreadable: out of both arms
    }
    ev = mb.evaluate(sigs, tapes, offset_c=3, latency_s=5, window_s=60)
    assert ev["unread"] == 1 and len(ev["taker"]) == 4 and len(ev["maker"]) == 1
    fee_t = mb.backtest.kalshi_fee_per_contract(0.70, contracts=1)
    assert ev["taker"][0]["pnl"] == pytest.approx(0.30 - fee_t)
    assert ev["maker"][0]["pnl"] == pytest.approx(0.33 - 0.01)   # ceil(0.0175*.67*.33) = 1c


def test_a_no_favorite_fills_when_yes_buyers_trade_through_its_no_limit():
    s = _sig(1, side="no", ask_c=60, won=False)          # rest NO at 57c
    ev = mb.evaluate([s], {s["ticker"]: [_print(10, "yes", 0.44)]},  # NO px 56c < 57c
                     offset_c=3, latency_s=5, window_s=60)
    assert len(ev["maker"]) == 1 and ev["maker"][0]["pnl"] == pytest.approx(-0.57 - 0.01)


def test_clustered_ci_and_verdict_rules():
    rows = [{"window": f"w{i // 2}", "c": 1, "pnl": 0.05 if i % 3 else -0.02}
            for i in range(240)]
    m = mb.clustered(rows)
    assert m["fills"] == 240 and m["windows"] == 120 and m["ci95Cents"][0] > 0
    assert mb.verdict(m).startswith("maker profitable")
    m["halvesUsd"] = [1.0, -0.5]
    assert mb.verdict(m).startswith("can't tell")
    assert mb.verdict(mb.clustered(rows[:50])).startswith("too few")
    lose = [dict(r, pnl=-abs(r["pnl"])) for r in rows]
    assert mb.verdict(mb.clustered(lose)).startswith("maker loses")


def test_fetch_trades_window_pages_and_refuses_a_partial_tape(monkeypatch):
    pages = {"": {"trades": [{"id": 1}], "cursor": "c2"},
             "c2": {"trades": [{"id": 2}], "cursor": ""}}
    seen = []

    async def _pub_get(url, params=None):
        seen.append(params)
        return pages.get(params.get("cursor", ""))
    monkeypatch.setattr(kalshi_api, "_pub_get", _pub_get)
    got = asyncio.run(kalshi_api.fetch_trades_window("KX-1", 100, 200))
    assert [x["id"] for x in got] == [1, 2]
    assert seen[0]["min_ts"] == 100 and seen[0]["max_ts"] == 200
    assert asyncio.run(kalshi_api.fetch_trades_window("KX-1", 100, 200, max_pages=1)) is None
    pages["c2"] = None                                      # second page fails
    assert asyncio.run(kalshi_api.fetch_trades_window("KX-1", 100, 200)) is None
