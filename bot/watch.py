"""/watch: forecasts that run by themselves each time a candle closes.

A watch is one small file: what to forecast, the candle it last forecast from, and when the next candle closes.
A scheduled function looks at the files every few minutes and starts a worker only for the watches that are due,
so a watch costs what its forecasts cost and nothing in between.

Standard library only: the scheduled function runs in the light image.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

TICK = 300            # seconds between two looks at the watches (the schedule in bot/modal_app.py)
MIN_INTERVAL = 900    # shortest candle that can be watched: M15
MAX_WATCHES = 10
EARLY = 5             # a look this many seconds before a close still counts (clocks differ a little)
RETRY_CAP = 7200      # the longest wait between two tries for a candle that has not arrived, or after an error
WARN_AT, PAUSE_AT = 3, 12   # errors in a row: tell the owner, then stop trying
MONDAY = 345600       # 1970-01-05 00:00 UTC, the first Monday after the epoch


def key(req: dict) -> str:
    """What makes two watches the same one: the market and the timeframe. Paths, model and horizon can be changed."""
    if req.get("kind") == "yahoo":
        what = "y:" + str(req.get("symbol", "")).upper()
    else:
        what = f"c:{str(req.get('base', '')).upper()}/{str(req.get('quote', '')).upper()}:{'perp' if req.get('perp') else 'spot'}:{req.get('exchange') or ''}"
    return f"{what}:{req.get('interval')}"


def watch_id(req: dict) -> str:
    return hashlib.sha1(key(req).encode()).hexdigest()[:10]


def folder(data_dir: Path) -> Path:
    return Path(data_dir) / "watch"


def path(data_dir: Path, wid: str) -> Path:
    if not isinstance(wid, str) or not wid.isalnum() or len(wid) > 20:
        raise ValueError("bad watch id")
    return folder(data_dir) / f"{wid}.json"


def read(data_dir: Path, wid: str) -> dict | None:
    try:
        rec = json.loads(path(data_dir, wid).read_text())
    except Exception:
        return None
    return rec if isinstance(rec, dict) and isinstance(rec.get("req"), dict) else None


def read_all(data_dir: Path) -> list[dict]:
    """Every watch, oldest first."""
    out = []
    for f in sorted(folder(data_dir).glob("*.json")) if folder(data_dir).is_dir() else []:
        rec = read(data_dir, f.stem)
        if rec:
            out.append({**rec, "id": f.stem})
    return sorted(out, key=lambda r: (r.get("created") or 0, r["id"]))


def write(data_dir: Path, rec: dict) -> None:
    p = path(data_dir, rec["id"])
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, p)


def remove(data_dir: Path, wid: str) -> bool:
    try:
        path(data_dir, wid).unlink()
        return True
    except (OSError, ValueError):
        return False


def new(req: dict, chat_id: int, base_url: str, now: float | None = None) -> dict:
    return {"id": watch_id(req), "req": req, "chat_id": chat_id, "base_url": base_url, "created": time.time() if now is None else now,
            "last": None, "next": 0.0, "misses": 0, "fails": 0, "runs": 0, "usd": 0.0, "paused": None}


def due(records: list[dict], now: float | None = None) -> list[dict]:
    now = time.time() if now is None else now
    return [r for r in records if not r.get("paused") and float(r.get("next") or 0) <= now + EARLY]


def retry_after(tries: int) -> float:
    """Seconds to wait before try number `tries` + 1: one tick, then twice as long each time, up to the cap."""
    return float(min(RETRY_CAP, TICK * 2 ** max(0, min(tries, 12) - 1)))


def crypto_close(interval_s: int, now: float) -> float:
    """When the 24/7 candle that is forming at `now` closes (UTC). Weeks start on Monday, everything else at midnight."""
    origin = MONDAY if interval_s >= 604800 else 0
    return origin + ((now - origin) // interval_s + 1) * interval_s


def per_month(interval_s: int, always_open: bool, times: list | None = None) -> float:
    """About how many candles close in 30 days. times: candle start times (epoch seconds) of a market with trading hours."""
    if always_open or not times or len(times) < 20:
        return 30 * 86400 / interval_s * (1.0 if always_open else 5 / 7 * (1 if interval_s >= 86400 else 0.3))
    recent = [t for t in times if t >= times[-1] - 28 * 86400]
    span = max(recent[-1] - recent[0], interval_s)
    return (len(recent) - 1) / span * 30 * 86400 if len(recent) > 1 else 30 * 86400 / interval_s
