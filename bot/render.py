"""Turn sampled paths into the result record, the chart image and the Telegram caption."""
from __future__ import annotations

import html
import io

import numpy as np
import pandas as pd

from .parse import TF_LABEL

SHOW_PATHS = 40
DISCLAIMER = "Kết quả nghiên cứu, không phải lời khuyên đầu tư."


def decimals(p: float) -> int:
    return 1 if p >= 1000 else 2 if p >= 100 else 3 if p >= 1 else 4 if p >= 0.01 else 6 if p >= 0.0001 else 8


def fmt(v: float, dec: int) -> str:
    return f"{v:,.{dec}f}"


def pct(v: float, last: float) -> str:
    return f"{(v / last - 1) * 100:+.2f}%"


def epoch(t) -> int:
    return int(pd.Timestamp(t).tz_localize("UTC").timestamp())


def summarize(rid: str, req: dict, market, future: pd.DatetimeIndex, paths: list, seconds: float, device: str) -> dict:
    df, p = market.df, np.array(paths, dtype="float64")
    last = float(df["close"].iloc[-1])
    ends = p[:, -1]
    q = lambda k: np.percentile(p, k, 0).tolist()
    p10, p25, p50, p75, p90 = q(10), q(25), q(50), q(75), q(90)
    up = float((ends > last).mean() * 100)
    d_med = (p50[-1] / last - 1) * 100
    spread = (p90[-1] - p10[-1]) / last * 100
    leans = abs(d_med) > spread * 0.15 and abs(up - 50) >= 10
    verdict = "Nghiêng TĂNG" if leans and d_med > 0 else "Nghiêng GIẢM" if leans else "Không rõ hướng"
    pick = np.linspace(0, len(p) - 1, min(SHOW_PATHS, len(p))).astype(int)
    hist = df.tail(400)
    return {
        "id": rid, "req": req, "label": market.label, "source": market.source, "tz": market.tz, "always_open": market.always_open,
        "interval": req["interval"], "tf": TF_LABEL.get(req["interval"], req["interval"]), "steps": len(future),
        "model": f"Kronos-{req['model']}", "paths_n": len(p), "seconds": round(seconds, 1), "device": device,
        "created": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "last": last, "last_t": epoch(df["timestamps"].iloc[-1]), "dec": decimals(last),
        "candles": [{"time": epoch(r.timestamps), "open": r.open, "high": r.high, "low": r.low, "close": r.close, "volume": r.volume}
                    for r in hist.itertuples()],
        "future": [epoch(t) for t in future],
        "p10": p10, "p25": p25, "p50": p50, "p75": p75, "p90": p90,
        "sample_paths": p[pick].tolist(), "up_pct": round(up, 1), "verdict": verdict, "leans": int(np.sign(d_med)) if leans else 0,
    }


def title(r: dict) -> str:
    return f"{r['label']} · {r['source']} · {r['tf']}"


def when(t: int, interval_s: int) -> str:
    d = pd.Timestamp(t, unit="s")
    return d.strftime("%d/%m/%Y") if interval_s >= 86400 else d.strftime("%d/%m %H:%M")


def caption(r: dict, url: str | None, interval_s: int) -> str:
    d, last, e = r["dec"], r["last"], -1
    icon = "🟢" if r["leans"] > 0 else "🔴" if r["leans"] < 0 else "⚪"
    lines = [
        f"<b>{html.escape(title(r))}</b>",
        f"Dự báo {r['steps']} nến {r['tf']} → {when(r['future'][e], interval_s)} ({r['tz']})",
        "",
        f"Giá đóng cửa gần nhất: <b>{fmt(last, d)}</b>",
        f"Median: <b>{fmt(r['p50'][e], d)}</b> ({pct(r['p50'][e], last)})",
        f"Dải 10–90%: {fmt(r['p10'][e], d)} – {fmt(r['p90'][e], d)} ({pct(r['p10'][e], last)} … {pct(r['p90'][e], last)})",
        f"Dải 25–75%: {fmt(r['p25'][e], d)} – {fmt(r['p75'][e], d)}",
        f"Paths kết thúc cao hơn: <b>{r['up_pct']:.0f}%</b> / {r['paths_n']}",
        f"{icon} <b>{r['verdict']}</b>",
        "",
        f"<i>{r['model']} · {r['seconds']:.0f}s · {DISCLAIMER}</i>",
    ]
    if url:
        lines.insert(-1, f'📈 <a href="{html.escape(url)}">Biểu đồ tương tác</a> (gửi link này cho bạn bè được)')
    return "\n".join(lines)


def png(r: dict, interval_s: int) -> bytes:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BG, PANEL, FG, MUTED, GRID, UP, DOWN, ACC = "#0f1218", "#161a22", "#e6e9ef", "#8a93a3", "#262c37", "#26c08b", "#f0616d", "#6b9bff"
    c = r["candles"][-110:]
    n, steps, d, last = len(c), r["steps"], r["dec"], r["last"]
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100, facecolor=BG)
    ax.set_facecolor(PANEL)
    for i, k in enumerate(c):
        col = UP if k["close"] >= k["open"] else DOWN
        ax.vlines(i, k["low"], k["high"], color=col, linewidth=1)
        lo, hi = sorted((k["open"], k["close"]))
        ax.bar(i, max(hi - lo, last * 1e-5), bottom=lo, width=0.68, color=col, linewidth=0)
    fx = np.arange(n - 1, n + steps)
    join = lambda a: np.concatenate([[last], a])
    for sp in r["sample_paths"]:
        ax.plot(fx, join(sp), color=ACC, alpha=0.13, linewidth=0.8)
    ax.fill_between(fx, join(r["p10"]), join(r["p90"]), color=ACC, alpha=0.14, linewidth=0)
    ax.fill_between(fx, join(r["p25"]), join(r["p75"]), color=ACC, alpha=0.20, linewidth=0)
    ax.plot(fx, join(r["p10"]), color=ACC, linewidth=1, linestyle="--")
    ax.plot(fx, join(r["p90"]), color=ACC, linewidth=1, linestyle="--")
    ax.plot(fx, join(r["p50"]), color=ACC, linewidth=2.4)
    ax.axhline(last, color=MUTED, linewidth=0.8, linestyle=":")
    ax.axvline(n - 1, color=GRID, linewidth=1)
    xr = n + steps - 1
    for key, name in (("p90", "90%"), ("p50", "median"), ("p10", "10%")):
        v = r[key][-1]
        ax.annotate(f" {name} {fmt(v, d)} ({pct(v, last)})", (xr, v), color=FG if key == "p50" else MUTED, fontsize=10.5,
                    va="center", fontweight="bold" if key == "p50" else "normal", annotation_clip=False)
    times = [k["time"] for k in c] + r["future"]
    ticks = np.linspace(0, len(times) - 1, 8).astype(int)
    ax.set_xticks(ticks)
    ax.set_xticklabels([when(times[i], interval_s) for i in ticks], color=MUTED, fontsize=9.5)
    ax.set_xlim(-1, xr + max(2, (n + steps) * 0.02))
    ax.tick_params(axis="y", colors=MUTED, labelsize=9.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: fmt(v, d)))
    ax.grid(color=GRID, linewidth=0.6)
    for s in ax.spines.values():
        s.set_visible(False)
    col = UP if r["leans"] > 0 else DOWN if r["leans"] < 0 else MUTED
    fig.text(0.035, 0.945, title(r), color=FG, fontsize=17, fontweight="bold", ha="left")
    fig.text(0.035, 0.905, f"Dự báo {steps} nến {r['tf']} · {r['model']} · {r['paths_n']} paths · giờ {r['tz']}", color=MUTED, fontsize=11)
    fig.text(0.965, 0.945, r["verdict"], color=col, fontsize=15, fontweight="bold", ha="right")
    fig.text(0.965, 0.905, f"{r['up_pct']:.0f}% paths kết thúc cao hơn {fmt(last, d)}", color=MUTED, fontsize=11, ha="right")
    fig.text(0.035, 0.02, f"Kronos Forecast · {r['created']} · {DISCLAIMER}", color=MUTED, fontsize=9)
    fig.subplots_adjust(left=0.075, right=0.80, top=0.87, bottom=0.085)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()
