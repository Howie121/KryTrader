"""paper_book._record: per-event P&L, fees in, with an honest interval."""
from __future__ import annotations

import pytest

import paper_book


def _buy(t, side, n, px, fee=0.0):
    return {"ticker": t, "side": side, "kind": "buy", "contracts": n,
            "fee_usd": fee, "cash_delta_usd": -(n * px / 100 + fee)}


def _settle(t, side, n, won):
    return {"ticker": t, "side": side, "kind": "settle", "contracts": n,
            "fee_usd": 0.0, "cash_delta_usd": n * 1.0 if won else 0.0}


@pytest.mark.parametrize("df,table", [(3, 3.182), (10, 2.228), (29, 2.045), (200, 1.972)])
def test_t_critical_value_matches_the_table(df, table):
    assert paper_book.t975(df) == pytest.approx(table, abs=0.01)


def test_both_markets_of_one_event_count_once_and_fees_are_in():
    rows = [_buy("KXG-A-X", "yes", 10, 40, fee=0.17), _buy("KXG-A-Y", "no", 5, 30, fee=0.08),
            _settle("KXG-A-X", "yes", 10, True), _settle("KXG-A-Y", "no", 5, False)]
    r = paper_book._record(rows)
    assert r["closedEvents"] == 1 and r["openEvents"] == 0
    assert r["pnlUsd"] == pytest.approx(10 - 4.17 - 1.58)
    assert r["feesUsd"] == pytest.approx(0.25)
    assert r["ci95PerEventUsd"] is None and r["verdict"].startswith("too few")


def test_an_event_with_anything_still_open_is_not_counted_yet():
    rows = [_buy("KXG-B-X", "yes", 1, 50), _buy("KXG-B-Y", "yes", 1, 50),
            _settle("KXG-B-X", "yes", 1, True)]
    r = paper_book._record(rows)
    assert (r["closedEvents"], r["openEvents"], r["pnlUsd"]) == (0, 1, 0.0)


def test_verdicts_need_thirty_events_and_follow_the_interval():
    win = [x for i in range(40) for x in (_buy(f"KXW-{i}-M", "yes", 1, 50),
                                          _settle(f"KXW-{i}-M", "yes", 1, i % 4 != 0))]
    r = paper_book._record(win)
    assert r["closedEvents"] == 40 and r["ci95PerEventUsd"][0] > 0
    assert r["verdict"].startswith("profitable")
    lose = [x for i in range(40) for x in (_buy(f"KXL-{i}-M", "yes", 1, 50),
                                           _settle(f"KXL-{i}-M", "yes", 1, i % 4 == 0))]
    assert paper_book._record(lose)["verdict"].startswith("losing")
    few = win[:2 * 29]
    assert paper_book._record(few)["verdict"].startswith("too few")


def test_a_sell_exit_is_realised_at_average_cost_and_bucketed_by_entry():
    rows = [_buy("KXS-C-M", "yes", 10, 85), _buy("KXS-C-M", "yes", 10, 87),
            {"ticker": "KXS-C-M", "side": "yes", "kind": "sell", "contracts": 20,
             "fee_usd": 0.05, "cash_delta_usd": 20 * 0.90 - 0.05}]
    r = paper_book._record(rows)
    assert r["pnlUsd"] == pytest.approx(18 - 0.05 - 17.2)
    [b] = r["byEntryCents"]
    assert (b["fromCents"], b["toCents"], b["n"], b["wins"]) == (80, 90, 1, 1)
