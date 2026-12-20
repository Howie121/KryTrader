"""Fair-value calibration: how good is the model's probability, and how should
its volatility be scaled?

The edge in 15-minute crypto is a well-calibrated fair value (FV) model, not
an entry rule: a filter on top of a miscalibrated probability only picks which
mistakes to make. This module scores the model against SETTLED OUTCOMES (never
against Kalshi prices, which would just teach it to copy the market) and fits
one number, a volatility scale k.

Why one number is enough to tune: every model in crypto15m is
p = Phi(z) with z proportional to 1/sigma, so scaling sigma by k gives
p_k = Phi(Phi^-1(p) / k) from the logged p alone. k > 1 means the model was
overconfident (sigma too small); k < 1 underconfident.

Overfit guard: k is fitted on the older 2/3 of settled rows and judged on the
newest 1/3 it never saw. Read-only: no orders, no settings written.
"""
from __future__ import annotations

import math
import sqlite3
import sys
from statistics import NormalDist
from typing import Optional

_N = NormalDist()
_EPS = 1e-4
K_GRID = [round(0.5 + 0.05 * i, 2) for i in range(51)]       # 0.50 .. 3.00
MIN_ROWS = 60
DRIFT_ROWS = 100            # the alarm's rolling window
DRIFT_MARGIN = 0.01         # model Brier this much worse than the market = behind


def _clip(p: float) -> float:
    return min(1 - _EPS, max(_EPS, float(p)))


def rescale(p: float, k: float) -> float:
    """The model probability had its volatility been k times larger."""
    return _N.cdf(_N.inv_cdf(_clip(p)) / k)


def brier(ps: list[float], ys: list[int]) -> Optional[float]:
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps) if ps else None


def log_loss(ps: list[float], ys: list[int]) -> Optional[float]:
    if not ps:
        return None
    return -sum(math.log(_clip(p)) if y else math.log(1 - _clip(p)) for p, y in zip(ps, ys)) / len(ps)


def reliability(ps: list[float], ys: list[int], bins: int = 10) -> list[dict]:
    """Per probability bucket: mean forecast vs. how often it happened."""
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, p in enumerate(ps) if lo <= p < hi or (b == bins - 1 and p == 1.0)]
        if idx:
            out.append({"bucket": f"{lo:.1f}-{hi:.1f}", "n": len(idx),
                        "forecast": round(sum(ps[i] for i in idx) / len(idx), 3),
                        "observed": round(sum(ys[i] for i in idx) / len(idx), 3)})
    return out


def fit_k(ps: list[float], ys: list[int]) -> float:
    """Volatility scale minimising log loss (grid; the loss is smooth in k)."""
    return min(K_GRID, key=lambda k: log_loss([rescale(p, k) for p in ps], ys))


def report(rows: list[dict]) -> dict:
    """rows: chronological dicts with model (p up), market (p up or None),
    won (0/1), asset, mins_left."""
    rows = [r for r in rows if r.get("model") is not None and r.get("won") in (0, 1)]
    n = len(rows)
    out: dict = {"n": n, "minRows": MIN_ROWS}
    if n < MIN_ROWS:
        out["verdict"] = f"TOO FEW: {n} settled rows with a model probability (need {MIN_ROWS})"
        return out
    ps = [float(r["model"]) for r in rows]
    ys = [int(r["won"]) for r in rows]
    mk = [(float(r["market"]), int(r["won"])) for r in rows if r.get("market") is not None]
    out["model"] = {"brier": round(brier(ps, ys), 4), "logLoss": round(log_loss(ps, ys), 4)}
    if mk:
        out["market"] = {"n": len(mk), "brier": round(brier(*map(list, zip(*mk))), 4),
                         "logLoss": round(log_loss(*map(list, zip(*mk))), 4)}
    out["reliability"] = reliability(ps, ys)

    cut = (2 * n) // 3
    k = fit_k(ps[:cut], ys[:cut])
    test_raw, test_y = ps[cut:], ys[cut:]
    test_fit = [rescale(p, k) for p in test_raw]
    ll_raw, ll_fit = log_loss(test_raw, test_y), log_loss(test_fit, test_y)
    out["volScale"] = {"k": k, "trainRows": cut, "testRows": n - cut,
                       "testLogLossRaw": round(ll_raw, 4), "testLogLossScaled": round(ll_fit, 4),
                       "helpsOnTest": ll_fit < ll_raw}
    by_asset: dict = {}
    for r, p in zip(rows, ps):
        by_asset.setdefault(r.get("asset") or "?", ([], []))
        by_asset[r.get("asset") or "?"][0].append(p)
        by_asset[r.get("asset") or "?"][1].append(int(r["won"]))
    out["byAsset"] = {a: {"n": len(v[0]), "brier": round(brier(*v), 4)} for a, v in sorted(by_asset.items())}

    recent = [(float(r["model"]), float(r["market"]), int(r["won"]))
              for r in rows[-DRIFT_ROWS:] if r.get("market") is not None]
    if len(recent) >= DRIFT_ROWS // 2:
        bm = brier([a for a, _, _ in recent], [y for _, _, y in recent])
        bk = brier([b for _, b, _ in recent], [y for _, _, y in recent])
        out["drift"] = {"n": len(recent), "modelBrier": round(bm, 4), "marketBrier": round(bk, 4),
                        "behindMarket": bm > bk + DRIFT_MARGIN}

    beats = mk and out["model"]["brier"] < out["market"]["brier"]
    out["verdict"] = (
        f"Model {'beats' if beats else 'does not beat'} the market's own price on accuracy"
        + (f" (Brier {out['model']['brier']} vs {out['market']['brier']})." if mk else ".")
        + f" Best vol scale k={k} on older data; on the newest third it "
        + ("helps" if ll_fit < ll_raw else "does not help") + ".")
    return out


def rows_from_conn(conn, env: Optional[str] = None) -> list[dict]:
    """Settled 15-minute signals, oldest first (one Kalshi env when given)."""
    sql = ("SELECT model_prob, up_prob, up_won, asset, mins_left FROM crypto15m_signals "
           "WHERE resolved = 1 AND up_won IS NOT NULL AND model_prob IS NOT NULL")
    args: tuple = ()
    if env:
        sql += " AND (kalshi_env = ? OR kalshi_env IS NULL)"
        args = (env,)
    cur = conn.execute(sql + " ORDER BY close_time, id", args)
    return [{"model": m, "market": u, "won": int(w), "asset": a, "mins_left": ml}
            for m, u, w, a, ml in cur.fetchall()]


def load_rows(db_path: str) -> list[dict]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return rows_from_conn(con)
    finally:
        con.close()


def _fmt(rep: dict) -> str:
    lines = [f"FV calibration: {rep['n']} settled signals"]
    if "model" in rep:
        lines.append(f"  model  Brier {rep['model']['brier']}  log loss {rep['model']['logLoss']}")
    if "market" in rep:
        lines.append(f"  market Brier {rep['market']['brier']}  log loss {rep['market']['logLoss']}")
    if "volScale" in rep:
        v = rep["volScale"]
        lines.append(f"  vol scale k={v['k']} (fit on {v['trainRows']}); newest {v['testRows']}: "
                     f"log loss {v['testLogLossRaw']} -> {v['testLogLossScaled']}")
    for b in rep.get("reliability", []):
        lines.append(f"    {b['bucket']}: n={b['n']:<4} forecast {b['forecast']:.3f} observed {b['observed']:.3f}")
    if "drift" in rep:
        d = rep["drift"]
        lines.append(f"  last {d['n']}: model Brier {d['modelBrier']} vs market {d['marketBrier']}"
                     f"{'  BEHIND MARKET' if d['behindMarket'] else ''}")
    lines.append(rep["verdict"])
    return "\n".join(lines)


if __name__ == "__main__":
    print(_fmt(report(load_rows(sys.argv[1]))))
