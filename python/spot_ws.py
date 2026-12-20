"""Coinbase WebSocket spot feed — the BRTI-proxy price source for 15m crypto.

Kalshi's crypto up/down markets settle on a 60-second AVERAGE of the CF
Benchmarks Real-Time Index (BRTI): in the final minute before close the index
is sampled about once per second and those ~60 prints are averaged into the
settlement value. Coinbase is a BRTI constituent exchange (Binance is NOT),
so its keyless public ticker stream is the closest free real-time proxy for
the number Kalshi actually settles against — the REST spot chain
(CryptoCompare → Coinbase → CoinGecko) mixes non-constituent venues and its
cache makes model inputs up to ~14s stale.

Two jobs:
  1. Live spot prices for the Coinbase-listed assets (BTC/ETH/SOL/XRP/DOGE;
     HYPE and BNB aren't listed and stay on the REST chain).
  2. A once-per-second sample ring per asset, so the settlement model can
     track the PARTIAL settlement average during a window's final minute —
     with 30 of 60 prints in, only the remaining 30 are uncertain, which makes
     the late-window probability far sharper than any terminal-spot model.

STRICT ACCELERATOR like kalshi_ws: every consumer falls back to the REST
chain per-asset whenever the socket is down, an asset isn't covered, or a
price is stale. Never MORE fragile than pure REST — only fresher.

Opt out with KRYPT_SPOT_WS=0 (env) or the `crypto15m_spot_ws` config key.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
from collections import deque
from typing import Optional

import ws_ssl

logger = logging.getLogger("spot_ws")

try:
    import websockets
    _WS_IMPORT_OK = True
except Exception:
    websockets = None
    _WS_IMPORT_OK = False

_URL = os.environ.get("KRYPT_SPOT_WS_URL") or "wss://advanced-trade-ws.coinbase.com"

_DISABLED = os.environ.get("KRYPT_SPOT_WS", "1").strip().lower() in (
    "0", "off", "false", "no",
)

PRODUCTS: dict[str, str] = {
    "BTC": "BTC-USD",
    "ETH": "ETH-USD",
    "SOL": "SOL-USD",
    "XRP": "XRP-USD",
    "DOGE": "DOGE-USD",
}
_ASSET_BY_PRODUCT = {v: k for k, v in PRODUCTS.items()}


# -- BRTI constituent venues -------------------------------------------------
# CF Benchmarks builds BRTI from several constituent exchanges. One venue is a
# noisy proxy (its own spread, its own lag); the median of four keyless public
# feeds tracks the index far closer and survives any one feed dropping. Each
# adapter turns one decoded message into [(asset, price)].

def _parse_coinbase(m) -> list:
    if not isinstance(m, dict) or m.get("channel") != "ticker":
        return []
    out = []
    for ev in m.get("events") or []:
        for tk in (ev or {}).get("tickers") or []:
            asset = _ASSET_BY_PRODUCT.get((tk or {}).get("product_id") or "")
            if asset:
                out.append((asset, tk.get("price")))
    return out


def _parse_kraken(m) -> list:
    if not isinstance(m, dict) or m.get("channel") != "ticker":
        return []
    out = []
    for d in m.get("data") or []:
        if not isinstance(d, dict):
            continue
        asset = str(d.get("symbol") or "").split("/")[0]
        try:
            px = (float(d["bid"]) + float(d["ask"])) / 2
        except (KeyError, TypeError, ValueError):
            px = d.get("last")
        out.append((asset, px))
    return out


def _parse_bitstamp(m) -> list:
    if not isinstance(m, dict) or m.get("event") != "trade":
        return []
    ch = str(m.get("channel") or "")
    if not ch.startswith("live_trades_") or not ch.endswith("usd"):
        return []
    return [(ch[len("live_trades_"):-3].upper(), (m.get("data") or {}).get("price"))]


def _parse_gemini(m) -> list:
    if not isinstance(m, dict) or m.get("type") != "update":
        return []
    return [(str(e.get("symbol"))[:-3], e.get("price"))
            for e in m.get("events") or []
            if isinstance(e, dict) and e.get("type") == "trade"
            and str(e.get("symbol") or "").endswith("USD")]


_ASSETS = sorted(PRODUCTS)
VENUES: dict = {
    "coinbase": {"url": _URL, "parse": _parse_coinbase, "subs": [
        {"type": "subscribe", "channel": "heartbeats"},
        {"type": "subscribe", "channel": "ticker", "product_ids": sorted(PRODUCTS.values())}]},
    "kraken": {"url": "wss://ws.kraken.com/v2", "parse": _parse_kraken, "subs": [
        {"method": "subscribe", "params": {"channel": "ticker",
                                           "symbol": [f"{a}/USD" for a in _ASSETS]}}]},
    "bitstamp": {"url": "wss://ws.bitstamp.net", "parse": _parse_bitstamp, "subs": [
        {"event": "bts:subscribe", "data": {"channel": f"live_trades_{a.lower()}usd"}}
        for a in _ASSETS]},
    "gemini": {"url": "wss://api.gemini.com/v1/multimarketdata?symbols="
                      + ",".join(f"{a}USD" for a in _ASSETS)
                      + "&trades=true&bids=false&offers=false&heartbeat=true",
               "parse": _parse_gemini, "subs": []},
}
_ENABLED_VENUES = [v.strip() for v in (os.environ.get("KRYPT_SPOT_VENUES")
                                       or ",".join(VENUES)).split(",")
                   if v.strip() in VENUES]


def composite(quotes) -> Optional[float]:
    """Median of the fresh venue prices (mean of the middle two when even)."""
    q = sorted(x for x in quotes if x and x > 0)
    if not q:
        return None
    n = len(q)
    return q[n // 2] if n % 2 else (q[n // 2 - 1] + q[n // 2]) / 2

_FRESH_SEC = 10.0
_SILENT_TIMEOUT_SEC = 30.0
_RECONNECT_MAX_SEC = 60.0
_SAMPLES_MAX = 180
_SETTLE_WINDOW_SEC = 60


class _Client:
    def __init__(self) -> None:
        self.connected: bool = False
        self._stop: bool = False
        self._tasks: dict = {}
        self._wss: dict = {}
        self.venue_px: dict = {v: {} for v in VENUES}
        self.venue_connected: dict = {v: False for v in VENUES}
        self._sampler_task: Optional[asyncio.Task] = None
        self.last_msg_t: float = 0.0
        self.prices: dict[str, tuple[float, float]] = {}
        self.samples: dict[str, deque] = {
            a: deque(maxlen=_SAMPLES_MAX) for a in PRODUCTS
        }


    def start(self) -> None:
        if _DISABLED or not _WS_IMPORT_OK:
            if not _WS_IMPORT_OK and not _DISABLED:
                logger.warning("spot_ws: `websockets` not installed — staying on REST")
            return
        self._stop = False
        loop = asyncio.get_event_loop()
        for v in _ENABLED_VENUES:
            t = self._tasks.get(v)
            if t is None or t.done():
                self._tasks[v] = loop.create_task(self._run(v), name=f"spot_ws_{v}")
        logger.info(f"spot_ws: starting ({', '.join(_ENABLED_VENUES)})")
        if self._sampler_task is None or self._sampler_task.done():
            self._sampler_task = loop.create_task(self._sampler(), name="spot_ws_sampler")

    async def stop(self) -> None:
        self._stop = True
        for ws in list(self._wss.values()):
            try:
                await ws.close()
            except Exception:
                pass
        self._wss.clear()
        for t in (*self._tasks.values(), self._sampler_task):
            if t is not None:
                t.cancel()
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        self._tasks.clear()
        self._sampler_task = None
        self.venue_connected = {v: False for v in VENUES}
        self.connected = False

    def is_running(self) -> bool:
        return any(not t.done() for t in self._tasks.values())


    def _set_connected(self, venue: str, up: bool) -> None:
        self.venue_connected[venue] = up
        self.connected = any(self.venue_connected.values())

    async def _run(self, venue: str) -> None:
        attempt = 0
        while not self._stop:
            try:
                await self._connect_once(venue)
                attempt = 0
            except asyncio.CancelledError:
                raise
            except Exception as e:
                if self._stop:
                    return
                attempt += 1
                backoff = min(2.0 ** attempt, _RECONNECT_MAX_SEC)
                backoff *= random.uniform(0.75, 1.25)
                logger.warning(
                    f"spot_ws[{venue}]: disconnected ({type(e).__name__}: {e}); "
                    f"reconnect in {backoff:.0f}s"
                )
                self._set_connected(venue, False)
                try:
                    await asyncio.sleep(backoff)
                except asyncio.CancelledError:
                    raise

    async def _connect_once(self, venue: str) -> None:
        spec = VENUES[venue]
        kwargs = dict(ping_interval=10, ping_timeout=10, close_timeout=5,
                      max_size=2 ** 22, ssl=ws_ssl.client_context())
        async with websockets.connect(spec["url"], **kwargs) as ws:
            self._wss[venue] = ws
            self._set_connected(venue, True)
            last = time.time()
            for sub in spec["subs"]:
                await ws.send(json.dumps(sub))
            logger.info(f"spot_ws[{venue}]: connected")
            while not self._stop:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                except asyncio.TimeoutError:
                    if time.time() - last > _SILENT_TIMEOUT_SEC:
                        logger.warning(f"spot_ws[{venue}]: silent link, forcing reconnect")
                        return
                    continue
                last = self.last_msg_t = time.time()
                try:
                    self.handle_venue(venue, json.loads(raw))
                except Exception as e:
                    logger.debug(f"spot_ws[{venue}]: handle error: {e}")
        self._set_connected(venue, False)
        self._wss.pop(venue, None)


    def handle_message(self, m) -> None:
        """One Coinbase message (kept for callers and tests that feed one venue)."""
        self.handle_venue("coinbase", m)

    def handle_venue(self, venue: str, m, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        try:
            pairs = VENUES[venue]["parse"](m)
        except Exception:
            return
        for asset, px in pairs:
            if asset not in PRODUCTS:
                continue
            try:
                px = float(px)
            except (TypeError, ValueError):
                continue
            if px > 0:
                self.venue_px[venue][asset] = (now, px)
                self._recompose(asset, now)

    def _recompose(self, asset: str, now: float) -> None:
        fresh = [q[asset][1] for q in self.venue_px.values()
                 if asset in q and now - q[asset][0] <= _FRESH_SEC]
        c = composite(fresh)
        if c is not None:
            self.prices[asset] = (now, c)

    def venues_live(self, asset: str, now: Optional[float] = None) -> int:
        now = time.time() if now is None else now
        return sum(1 for q in self.venue_px.values()
                   if asset in q and now - q[asset][0] <= _FRESH_SEC)


    def _sample_once(self, now: Optional[float] = None) -> None:
        """Append at most one (second, price) sample per asset per wall second
        — mirroring BRTI's one-print-per-second cadence so window_partial's
        count maps 1:1 onto settlement prints."""
        if now is None:
            import kalshi_auth
            now = kalshi_auth.server_now()
        sec = int(now)
        for asset, (ts, px) in list(self.prices.items()):
            if now - ts > _FRESH_SEC:
                continue
            ring = self.samples[asset]
            if ring and ring[-1][0] >= sec:
                continue
            ring.append((sec, px))

    async def _sampler(self) -> None:
        while not self._stop:
            try:
                self._sample_once()
            except Exception as e:
                logger.debug(f"spot_ws: sampler error: {e}")
            await asyncio.sleep(1.0)


    def spot(self, asset: str) -> Optional[float]:
        rec = self.prices.get((asset or "").upper())
        if not rec:
            return None
        ts, px = rec
        if time.time() - ts > _FRESH_SEC:
            return None
        return px

    def fresh_spots(self) -> dict[str, float]:
        """Live prices fresh enough to trust, keyed by asset. Empty when the
        socket is down/cold — callers then use the REST chain untouched."""
        if not self.connected:
            return {}
        now = time.time()
        return {
            a: px for a, (ts, px) in self.prices.items()
            if now - ts <= _FRESH_SEC
        }

    def window_partial(
        self, asset: str, close_epoch: float, now: Optional[float] = None,
    ) -> tuple[float, int]:
        """(sum, count) of the one-per-second prints observed so far inside a
        window's final-minute settlement span [close−60s, close). This is the
        realized part of Kalshi's settlement average; (0, 0) when nothing has
        been observed (model degrades to the buffer-free approximation)."""
        ring = self.samples.get((asset or "").upper())
        if not ring:
            return 0.0, 0
        if now is None:
            import kalshi_auth
            now = kalshi_auth.server_now()
        start = close_epoch - _SETTLE_WINDOW_SEC
        end = min(now, close_epoch)
        total, count = 0.0, 0
        for sec, px in ring:
            if start <= sec < end:
                total += px
                count += 1
        return total, count

    def stats(self) -> dict:
        return {
            "enabled": not _DISABLED and _WS_IMPORT_OK,
            "connected": self.connected,
            "assets": sorted(self.fresh_spots()),
            "venues": {v: self.venue_connected.get(v, False) for v in _ENABLED_VENUES},
            "venuesLive": {a: self.venues_live(a) for a in PRODUCTS},
            "lastMsgAgeSec": round(max(0.0, time.time() - self.last_msg_t), 1)
            if self.connected else None,
        }


_client = _Client()


def start() -> None:
    _client.start()


async def stop() -> None:
    await _client.stop()


def is_connected() -> bool:
    return _client.connected


def is_running() -> bool:
    return _client.is_running()


def spot(asset: str) -> Optional[float]:
    return _client.spot(asset)


def fresh_spots() -> dict[str, float]:
    return _client.fresh_spots()


def window_partial(asset: str, close_epoch: float, now: Optional[float] = None) -> tuple[float, int]:
    return _client.window_partial(asset, close_epoch, now)


def stats() -> dict:
    return _client.stats()
