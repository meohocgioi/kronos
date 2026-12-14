"""What the bot costs on Modal: an estimate per result, and per day for /status.

Modal bills a container for every second it exists, working or not: a worker that has answered stays up for its
scale-down window in case another message follows, and that wait is billed like work. So one message costs
(start-up + work + the wait that follows) x the worker's price per second, plus a little for the web endpoint that
received it. The bot writes one small record per message it handled; this module turns records into dollars.

These are ESTIMATES from Modal's public prices and the resources the bot requests. Modal's own figures, where the
account's plan lets the bot read them, are shown by /status next to these.
Standard library only.
"""
from __future__ import annotations

import time

# https://modal.com/pricing, read on 14 Dec 2026. A container is billed for the larger of what it requests and uses.
CPU_PER_CORE_SECOND = 0.0000131
MEMORY_PER_GIB_SECOND = 0.00000222
REGION_MULTIPLIER = {"broad": 1.15, "narrow": 1.75}  # https://modal.com/docs/guide/region-selection
BROAD_REGIONS = {"us", "eu", "ap", "uk", "ca", "me", "sa", "jp", "au", "mx", "af"}
MONTHLY_CREDIT = 30.0     # the Starter plan's free credit per month
BOOT_GUESS = 20.0         # start-up seconds assumed for a forecast made before the bot kept records
OVERHEAD_GUESS = 8.0      # fetching candles, drawing, sending: seconds assumed around such a forecast's sampling time


def prices(cores: float, memory_mib: int, region: str | None, idle: float, web_idle: float) -> dict:
    """Dollars per second for the worker and the web endpoint, and how long each waits before it shuts down."""
    k = 1.0 if not region else REGION_MULTIPLIER["broad" if region in BROAD_REGIONS else "narrow"]
    return {"worker": (cores * CPU_PER_CORE_SECOND + memory_mib / 1024 * MEMORY_PER_GIB_SECOND) * k, "idle": idle,
            "web": 0.125 * CPU_PER_CORE_SECOND + 0.125 * MEMORY_PER_GIB_SECOND, "web_idle": web_idle}  # Modal's minimum container


def one(cost: dict, seconds: float, boot: float = 0.0) -> float:
    """A message handled on its own: start-up, the work, and the full wait that follows."""
    return (boot + seconds + cost["idle"]) * cost["worker"] + (1 + cost["web_idle"]) * cost["web"]


def priced(events: list[dict], cost: dict, now: float | None = None) -> list[dict]:
    """events: [{"t0": epoch, "t1": epoch, "boot": s, "n": results}] -> the same, oldest first, each with "usd".

    The wait after a message is billed only until the next message arrives (the same container takes it), and
    for the newest one only as far as it has run by now.
    """
    now = time.time() if now is None else now
    out = sorted((e for e in events if isinstance(e.get("t0"), (int, float)) and isinstance(e.get("t1"), (int, float))), key=lambda e: e["t0"])
    for i, e in enumerate(out):
        until = out[i + 1]["t0"] if i + 1 < len(out) else now
        w = e.get("w") or cost
        work = max(0.0, e["t1"] - e["t0"]) + max(0.0, e.get("boot") or 0.0)
        usd = (work + min(w["idle"], max(0.0, until - e["t1"]))) * w["worker"] + (1 + min(w["web_idle"], max(0.0, until - e["t0"]))) * w["web"]
        out[i] = {**e, "usd": usd}
    return out


def from_results(results: list[dict], before: float) -> list[dict]:
    """Records for forecasts stored before the bot kept any: [{"at": epoch, "seconds": sampling time}] -> events."""
    out, last_end = [], 0.0
    for r in sorted(results, key=lambda r: r["at"]):
        if r["at"] >= before:
            continue
        t0 = r["at"] - r.get("seconds", 0.0) - OVERHEAD_GUESS
        out.append({"t0": t0, "t1": r["at"], "boot": BOOT_GUESS if t0 - last_end > 60 else 0.0, "n": 1, "guess": True})
        last_end = r["at"]
    return out


def by_day(events: list[dict], days: int, now: float | None = None) -> list[dict]:
    """The last `days` UTC days, newest first: [{"day": "YYYY-MM-DD", "n": results, "usd": ..., "guess": bool}]."""
    now = time.time() if now is None else now
    day = lambda t: time.strftime("%Y-%m-%d", time.gmtime(t))
    rows = {day(now - 86400 * i): {"day": day(now - 86400 * i), "n": 0, "usd": 0.0, "guess": False} for i in range(days)}
    for e in events:
        row = rows.get(day(e["t0"]))
        if row:
            row["n"] += int(e.get("n") or 0)
            row["usd"] += e.get("usd", 0.0)
            row["guess"] = row["guess"] or bool(e.get("guess"))
    return list(rows.values())


def month_total(events: list[dict], now: float | None = None) -> float:
    now = time.time() if now is None else now
    month = time.strftime("%Y-%m", time.gmtime(now))
    return sum(e.get("usd", 0.0) for e in events if time.strftime("%Y-%m", time.gmtime(e["t0"])) == month)


def money(usd: float) -> str:
    """Enough digits to tell a tenth of a cent: $0.0042, $0.31, $12.40."""
    return f"${usd:.4f}" if 0 < abs(usd) < 0.1 else f"${usd:.2f}"
