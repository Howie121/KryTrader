"""Maker vs taker on the app's own 15-minute crypto signals.

Read-only on the database; reads Kalshi's PUBLIC trade tape (no key).

For every resolved crypto15m signal, the favorite (up = YES, down = NO):
  TAKER  buys 1 contract at the observed ask and pays the taker fee.
  MAKER  rests a buy OFFSET cents under that ask, live LATENCY seconds after
         the observation, for WINDOW seconds (never past the close). It fills
         only when the public tape TRADES THROUGH its limit, by the same rule
         paper resting orders use (paper_exchange.trade_through_qty), and pays
         the maker fee. An unfilled signal is no trade.

Waiting is not free: a resting buy tends to fill when the price is falling
toward it, i.e. when the favorite is getting less likely (adverse selection).
That cost is in the numbers here because fills come from what really traded.

Unit: 1 contract per signal. Uncertainty: mean P&L per contract with a 95% CI
clustered by 15-minute window, because every asset in one window moves
together. A verdict needs MIN_FILLS fills and the same sign in both halves.

Run: python maker_backtest.py [--offset 3] [--latency 5] [--window 60]
Tapes are cached beside the database, so a rerun is offline. Decide offset,
latency and window BEFORE looking; trying several and keeping the best is
fitting noise.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sqlite3
import sys
from pathlib import Path
from typing import Optional

import backtest
import paper_book
from paper_exchange import _epoch, _maker_fee_usd, trade_through_qty

MIN_FILLS = 100


def load_signals(conn: sqlite3.Connection) -> list[dict]:
    """Resolved signals with a favorite and its ask, oldest window first."""
    try:
        rows = conn.execute(
            """SELECT ticker, close_time, observed_at, favorite, entry_cost, up_won
               FROM crypto15m_signals
               WHERE resolved=1 AND up_won IS NOT NULL AND favorite IN ('up','down')
               ORDER BY close_time, ticker""").fetchall()
    except sqlite3.OperationalError:
        return []
    out = []
    for t, close, obs, fav, cost, up_won in rows:
        o, c = _epoch(obs), _epoch(close)
        try:
            ask_c = round(float(cost) * 100)
        except (TypeError, ValueError):
            continue
        if o is None or c is None or not 2 <= ask_c <= 99:
            continue
        side = "yes" if fav == "up" else "no"
        out.append({"ticker": t, "window": close, "obs": o, "close": c, "side": side,
                    "ask_c": ask_c, "won": (int(up_won) == 1) == (side == "yes")})
    return out


def order_window(s: dict, latency_s: int, window_s: int) -> tuple[int, int]:
    """[live from, live until) in epoch seconds for a maker order on signal s."""
    a = int(s["obs"]) + int(latency_s)
    return a, int(min(s["obs"] + window_s, s["close"]))


def evaluate(signals: list[dict], tapes: dict, *, offset_c: int,
             latency_s: int, window_s: int) -> dict:
    """Taker and maker rows from signals and their tapes {ticker: prints|None}.
    A signal whose tape could not be read is left out of BOTH arms, so the
    comparison stays on the same markets."""
    taker, maker, unread = [], [], 0
    for s in signals:
        prints = tapes.get(s["ticker"])
        if prints is None:
            unread += 1
            continue
        win = 1.0 if s["won"] else 0.0
        fee_t = backtest.kalshi_fee_per_contract(s["ask_c"] / 100.0, contracts=1)
        taker.append({"window": s["window"], "c": 1,
                      "pnl": win - s["ask_c"] / 100.0 - fee_t})
        L = s["ask_c"] - int(offset_c)
        if L < 1:
            continue
        a, b = order_window(s, latency_s, window_s)
        # trade_through_qty excludes `since` itself; a print at second `a` counts
        if b > a and trade_through_qty(s["side"], "buy", L, prints, a - 1e-6, b) >= 1:
            maker.append({"window": s["window"], "c": 1,
                          "pnl": win - L / 100.0 - _maker_fee_usd(L, 1)})
    return {"signals": len(signals), "unread": unread, "taker": taker, "maker": maker}


def clustered(rows: list[dict]) -> dict:
    """Mean P&L per contract with a 95% CI clustered by window, plus the
    P&L of each half (by window order)."""
    C = sum(r["c"] for r in rows)
    out = {"fills": len(rows), "windows": 0, "meanCents": None, "ci95Cents": None,
           "pnlUsd": round(sum(r["pnl"] for r in rows), 2), "halvesUsd": None}
    if not C:
        return out
    mu = sum(r["pnl"] for r in rows) / C
    g: dict[str, float] = {}
    for r in rows:
        g[r["window"]] = g.get(r["window"], 0.0) + r["pnl"] - mu * r["c"]
    G = len(g)
    out.update(windows=G, meanCents=round(mu * 100, 3))
    if G >= 2:
        se = (G / (G - 1) * sum(v * v for v in g.values())) ** 0.5 / C
        h = paper_book.t975(G - 1) * se
        out["ci95Cents"] = [round((mu - h) * 100, 3), round((mu + h) * 100, 3)]
    ws = sorted(g)
    first = set(ws[:len(ws) // 2])
    out["halvesUsd"] = [round(sum(r["pnl"] for r in rows if r["window"] in first), 2),
                        round(sum(r["pnl"] for r in rows if r["window"] not in first), 2)]
    return out


def verdict(m: dict) -> str:
    if m["fills"] < MIN_FILLS:
        return f"too few: {m['fills']} maker fills (need {MIN_FILLS})"
    lo, hi = m["ci95Cents"] or (None, None)
    halves = m["halvesUsd"] or [0, 0]
    if lo is not None and lo > 0 and min(halves) > 0:
        return ("maker profitable on this history (CI above zero, both halves up); "
                "next step is a paper forward test, not money")
    if hi is not None and hi < 0:
        return "maker loses on this history (CI below zero)"
    return "can't tell (CI spans zero or the halves disagree)"


def report(ev: dict) -> dict:
    m = clustered(ev["maker"])
    return {"signals": ev["signals"], "unreadTapes": ev["unread"],
            "taker": clustered(ev["taker"]), "maker": m,
            "fillRate": round(len(ev["maker"]) / len(ev["taker"]), 3) if ev["taker"] else None,
            "verdict": verdict(m)}


def format_report(r: dict, args) -> str:
    def arm(name, a):
        ci = a["ci95Cents"]
        ci_s = f"{ci[0]:+.2f}..{ci[1]:+.2f}c" if ci else "n/a"
        mean = f"{a['meanCents']:+.2f}c" if a["meanCents"] is not None else "n/a"
        halves = a["halvesUsd"] or ["n/a", "n/a"]
        return (f"  {name:<6} fills {a['fills']:<5} windows {a['windows']:<5} "
                f"mean {mean}/contract, 95% CI {ci_s}, P&L ${a['pnlUsd']:+.2f} "
                f"(halves {halves[0]} / {halves[1]})")
    return "\n".join([
        f"Maker vs taker, 15-minute crypto favorites: offset {args.offset}c, "
        f"latency {args.latency}s, window {args.window}s",
        f"  signals {r['signals']}, tapes unreadable {r['unreadTapes']} (left out of both arms)",
        arm("taker", r["taker"]),
        arm("maker", r["maker"]),
        f"  maker fill rate {r['fillRate']}",
        f"verdict: {r['verdict']}",
    ])


async def fetch_tapes(signals: list[dict], latency_s: int, window_s: int,
                      cache_path: Path) -> dict:
    """{ticker: prints | None}. Prints are cached (compact) per order window;
    a failed read is not cached, so the next run asks again."""
    import kalshi_api
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    tapes, fresh = {}, 0
    for s in signals:
        a, b = order_window(s, latency_s, window_s)
        key = f"{s['ticker']}|{a}|{b}"
        if key not in cache:
            got = await kalshi_api.fetch_trades_window(s["ticker"], a - 1, b)
            if got is None:
                tapes[s["ticker"]] = None
                continue
            cache[key] = [{k: x.get(k) for k in
                           ("created_time", "taker_side", "yes_price_dollars", "count_fp", "count")}
                          for x in got]
            fresh += 1
            if fresh % 50 == 0:
                _save(cache_path, cache)
                print(f"  {fresh} tapes fetched", flush=True)
            await asyncio.sleep(0.1)
        tapes[s["ticker"]] = cache[key]
    if fresh:
        _save(cache_path, cache)
    return tapes


def _save(path: Path, cache: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cache))
    tmp.replace(path)


def main(argv: Optional[list] = None) -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", help="path to krypt-trader.db (default: auto-detect)")
    ap.add_argument("--offset", type=int, default=3, help="cents under the ask (default 3)")
    ap.add_argument("--latency", type=int, default=5, help="seconds before the order is live")
    ap.add_argument("--window", type=int, default=60, help="seconds the order rests")
    ap.add_argument("--limit", type=int, default=0, help="only the newest N signals")
    args = ap.parse_args(argv)
    if args.offset < 1 or args.latency < 0 or args.window <= args.latency:
        ap.error("need offset >= 1 and window > latency >= 0")
    db_path = backtest.resolve_db_path(args.db)
    if not db_path.exists():
        print(f"DB not found at: {db_path}")
        return 1
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        signals = load_signals(conn)
    finally:
        conn.close()
    if args.limit:
        signals = signals[-args.limit:]
    if not signals:
        print("No resolved 15-minute signals in this database yet.")
        return 0
    cache = db_path.with_name("maker_backtest_tapes.json")
    tapes = asyncio.run(fetch_tapes(signals, args.latency, args.window, cache))
    ev = evaluate(signals, tapes, offset_c=args.offset,
                  latency_s=args.latency, window_s=args.window)
    print(format_report(report(ev), args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
