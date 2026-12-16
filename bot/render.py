"""Turn sampled paths into the result record, the chart image and the Telegram caption."""
from __future__ import annotations

import html
import io
import math

import numpy as np
import pandas as pd

from . import rich, usage
from .parse import TF_LABEL

SHOW_PATHS = 40
PHOTO_ID = "chart"  # the name the chart image has inside a rich message
DISCLAIMER = "Kết quả nghiên cứu, không phải lời khuyên đầu tư."
ODD_SHARE = 90        # a median forecast larger than this share of the market's own moves is called out, not labelled a lean
ODD_MIN_MOVES = 100   # stretches of the forecast's length the history must hold before they are measured directly
ODD_FLOOR = 0.01      # percent; a market that moves less than this (a stablecoin pair) is not judged by its own moves
ODD_QUIET = 1.0       # percent; such a market is still not shown as leaning towards a median move larger than this


def decimals(p: float, spread: float = 0.0) -> int:
    """Decimal places to show a price with: about four significant digits, and enough to tell the two ends of the
    forecast band (`spread` wide) apart. 0.0000001234 keeps its digits; EURUSD is not shown as 1.084 - 1.085."""
    p = abs(p)
    if not (p > 0 and math.isfinite(p)):
        return 2
    d = 1 if p >= 1000 else 2 if p >= 100 else 3 if p >= 1 else 4 if p >= 0.01 else 3 - math.floor(math.log10(p))
    if spread > 0 and math.isfinite(spread):
        d = max(d, min(1 - math.floor(math.log10(spread)), d + 3))
    return min(d, 14)


def fmt(v: float, dec: int) -> str:
    return f"{v:,.{dec}f}"


def pct(v: float, last: float) -> str:
    return f"{(v / last - 1) * 100:+.2f}%"


def epoch(t) -> int:
    return int(pd.Timestamp(t).tz_localize("UTC").timestamp())


def usual_move(close, steps: int) -> float | None:
    """About the size, in percent, that nine in ten of this market's own moves over `steps` candles stay under.

    It is the larger of two estimates: what its one-candle moves imply for that many candles, and, when the history
    holds enough stretches of that length, what was measured over them (a trending market moves further than its
    single candles suggest). None for a market that has hardly moved at all: nothing can be called unusual there.
    """
    c = np.asarray(close, dtype="float64")
    if len(c) < 3:
        return None
    usual = float(np.percentile(np.abs(c[1:] / c[:-1] - 1), ODD_SHARE)) * math.sqrt(steps)
    if len(c) - steps >= ODD_MIN_MOVES:
        usual = max(usual, float(np.percentile(np.abs(c[steps:] / c[:-steps] - 1), ODD_SHARE)))
    usual *= 100
    usual = round(usual, 1 if usual >= 1 else 2)  # as the warning prints it, so its two numbers can never read the same
    return usual if usual >= ODD_FLOOR else None


def summarize(rid: str, req: dict, market, future: pd.DatetimeIndex, paths: list, seconds: float, device: str) -> dict:
    df, p = market.df, np.array(paths, dtype="float64")
    last = float(df["close"].iloc[-1])
    # Kronos works on a linear scale and can put a path below zero for a market that has fallen a long way. Such a
    # path stays in the count (dropping it would throw away the most bearish outcomes) and is recorded as zero.
    floored = float((p <= 0).any(axis=1).mean() * 100)
    p = np.maximum(p, 0.0)
    ends = p[:, -1]
    q = lambda k: np.percentile(p, k, 0).tolist()
    p10, p25, p50, p75, p90 = q(10), q(25), q(50), q(75), q(90)
    up = float((ends > last).mean() * 100)
    d_med = (p50[-1] / last - 1) * 100
    spread = (p90[-1] - p10[-1]) / last * 100
    # Kronos can answer a market far from its recent average with a snap back that the market has never made in so
    # few candles (a weekly AAPL chart: -56% in six weeks). Such a result is shown as it is, but not as a lean.
    usual = usual_move(df["close"], len(future))
    limit = usual if usual is not None else ODD_QUIET if len(df) >= 3 else None
    odd = limit is not None and round(abs(d_med), 2) > limit
    leans = not odd and abs(d_med) > spread * 0.15 and abs(up - 50) >= 10
    verdict = "Dự báo bất thường" if odd else "Nghiêng TĂNG" if leans and d_med > 0 else "Nghiêng GIẢM" if leans else "Không rõ hướng"
    pick = np.linspace(0, len(p) - 1, min(SHOW_PATHS, len(p))).astype(int)
    hist = df.tail(400)
    return {
        "id": rid, "req": req, "label": market.label, "source": market.source, "tz": market.tz, "always_open": market.always_open,
        "interval": req["interval"], "tf": TF_LABEL.get(req["interval"], req["interval"]), "steps": len(future),
        "model": f"Kronos-{req['model']}", "paths_n": len(p), "seconds": round(seconds, 1), "device": device,
        "created": pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H:%M UTC"),
        "last": last, "last_t": epoch(df["timestamps"].iloc[-1]), "dec": decimals(last, p90[-1] - p10[-1]),
        "floored_pct": round(floored, 2), "odd": odd, "usual_pct": usual,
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


def until(r: dict, interval_s: int) -> str:
    """When the forecast ends: the moment its last candle closes (a chart labels a candle with its opening time)."""
    t = r["future"][-1]
    if interval_s >= 604800:
        return f"hết tuần bắt đầu {when(t, interval_s)}"
    if interval_s >= 86400:
        return f"hết ngày {when(t, interval_s)}"
    return when(t + interval_s, interval_s)


def floored_note(r: dict) -> str | None:
    f = r.get("floored_pct") or 0
    share = f"{f:.0f}%" if f >= 1 else "Dưới 1%"
    return f"⚠️ {share} paths bị model cho giá ≤ 0 (ghi là 0): mã này đã rơi quá sâu so với thang đo của Kronos." if f else None


FAR_STD = 1.5  # the last close this many standard deviations from the mean of the candles given to Kronos is "far"


def odd_cause(r: dict) -> list[str]:
    """For a result marked as odd: the usual reason, when it applies. Kronos sees prices relative to the mean of the
    candles it is given, and far from that mean its paths jump back toward it (measured in bot/README.md)."""
    z, mean, last = r.get("wz"), r.get("wmean"), r["last"]
    if not r.get("odd") or z is None or not mean or abs(z) < FAR_STD or (r["p50"][-1] - last) * (mean - last) <= 0:
        return []
    out = [f"Lý do hay gặp: giá đang {'thấp' if last < mean else 'cao'} hơn {abs(last / mean - 1) * 100:.0f}% so với mức trung bình "
           f"({fmt(mean, r['dec'])}) của {r.get('history') or 'các'} nến đưa cho model, và Kronos hay đoán giá bật về mức đó."]
    if str(r.get("model", "")).endswith("base"):
        out.append("Model small ít bị như vậy hơn base (đổi trong /setting).")
    return out


def mark_far(r: dict) -> None:
    """Once r["wz"] and r["wmean"] are known: a forecast that points back at a mean the price is far from is not a lean.

    Three years of H4 candles of four coins, 360 such moments: these forecasts pointed at the mean nine times in ten
    and the price went that way half the time; the 10-90% band held the real price one time in four (bot/README.md).
    """
    z, mean, last = r.get("wz"), r.get("wmean"), r["last"]
    if r.get("odd") or z is None or not mean or abs(z) < FAR_STD or (r["p50"][-1] - last) * (mean - last) <= 0:
        return
    r["far"] = True
    if r.get("leans"):
        r["leans"], r["verdict"] = 0, "Không rõ hướng"


def far_note(r: dict) -> str | None:
    if not r.get("far") or r.get("odd"):
        return None
    last, mean = r["last"], r["wmean"]
    return (f"⚠️ Giá đang {'thấp' if last < mean else 'cao'} hơn {abs(last / mean - 1) * 100:.0f}% so với mức trung bình ({fmt(mean, r['dec'])}) của "
            f"{r.get('history') or 'các'} nến đưa cho model. Lúc như vậy Kronos hay đoán giá bật về mức trung bình đó, nên bot không ghi hướng, "
            f"và dải dự báo kém tin cậy hơn thường lệ.")


def odd_lines(r: dict, cause: bool = True) -> list[str]:
    """Why a result is marked as odd, in short sentences (empty for an ordinary result). cause=False: only the first two."""
    if not r.get("odd"):
        return []
    n, u = r["steps"], r.get("usual_pct")
    why = f"mã này hiếm khi đi quá ±{u:.{1 if u >= 1 else 2}f}% trong {n} nến" if u is not None else "mã này gần như đứng yên trong dữ liệu đã có"
    return [f"Median {pct(r['p50'][-1], r['last'])} sau {n} nến là mức bất thường: {why}.",
            "Nhiều khả năng model đọc sai, đừng coi đây là tín hiệu."] + (odd_cause(r) if cause else [])


def odd_note(r: dict) -> str | None:
    return "⚠️ " + " ".join(odd_lines(r)) if r.get("odd") else None


def caption(r: dict, url: str | None, interval_s: int) -> str:
    d, last, e = r["dec"], r["last"], -1
    icon = "⚠️" if r.get("odd") else "🟢" if r["leans"] > 0 else "🔴" if r["leans"] < 0 else "⚪"
    lines = [
        f"<b>{html.escape(title(r))}</b>",
        f"Dự báo {r['steps']} nến {r['tf']} → {until(r, interval_s)} ({r['tz']})",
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
    for note in (" ".join(odd_lines(r)), far_note(r), floored_note(r)):
        if note:
            lines.insert(-2, note)
    if url:
        lines.insert(-1, f'📈 <a href="{html.escape(url)}">Biểu đồ tương tác</a> (gửi link này cho bạn bè được)')
    return "\n".join(lines)


def sampling_note(r: dict) -> str:
    """The Kronos sampling settings of a result when they differ from upstream's defaults (else empty)."""
    q = r.get("req") or {}
    t, top_p, top_k = q.get("temp", 1.0), q.get("top_p", 0.9), q.get("top_k", 0)
    parts = ([f"T {t:g}"] if t != 1.0 else []) + ([f"top-k {top_k}"] if top_k else [f"top-p {top_p:g}"] if top_p != 0.9 else [])
    return " · ".join(parts)


def rich_result(r: dict, url: str | None, interval_s: int, buttons: str = "", photo: bool = True, lead: str = "") -> str:
    """The result as a Telegram rich message: title, the chart, a table of the numbers, the verdict, the buttons."""
    d, last, e = r["dec"], r["last"], -1
    esc = rich.esc
    icon = "⚠️" if r.get("odd") else "🟢" if r["leans"] > 0 else "🔴" if r["leans"] < 0 else "⚪"
    rows = [
        ("Giá đóng cửa gần nhất", f"<b>{fmt(last, d)}</b>"),
        ("Median", f"<b>{fmt(r['p50'][e], d)}</b> ({pct(r['p50'][e], last)})"),
        ("Dải 10–90%", f"{fmt(r['p10'][e], d)} – {fmt(r['p90'][e], d)}"),
        ("Dải 10–90% so với giá", f"{pct(r['p10'][e], last)} … {pct(r['p90'][e], last)}"),
        ("Dải 25–75%", f"{fmt(r['p25'][e], d)} – {fmt(r['p75'][e], d)}"),
        ("Paths kết thúc cao hơn", f"<b>{r['up_pct']:.0f}%</b> / {r['paths_n']}"),
    ]
    out = [f"<p>{esc(lead)}</p>" if lead else "", f"<h3>{esc(title(r))}</h3>",
           f"<p>Dự báo {r['steps']} nến {r['tf']} → {esc(until(r, interval_s))} ({esc(r['tz'])})</p>"]
    if photo:
        out.append(f'<img src="tg://photo?id={PHOTO_ID}"/>')
    out.append(rich.table(rows))
    out.append(f"<p>{icon} <b>{esc(r['verdict'])}</b></p>")
    for note in (" ".join(odd_lines(r)), far_note(r), floored_note(r)):
        if note:
            out.append(f"<blockquote>{esc(note)}</blockquote>")
    if not url:
        out.append("<p>(Không lưu được kết quả nên lần này không có link và nút bấm.)</p>")
    out.append(buttons)
    hist = f" · {r['history']} nến lịch sử" if r.get("history") else ""
    extra = f" · {sampling_note(r)}" if sampling_note(r) else ""
    cost = f" · chi phí ≈ {usage.money(r['cost'])}" if r.get("cost") else ""
    out.append(f"<footer>{esc(r['model'])} · {r['paths_n']} paths{hist}{esc(extra)} · {r['seconds']:.0f}s{cost} · {DISCLAIMER}</footer>")
    return "".join(out)


def _fit(text, renderer, right_px: float, min_size: float = 9.0) -> None:
    """Shrink a left-aligned figure text until it ends before right_px; past the smallest size, cut it with an ellipsis."""
    while text.get_window_extent(renderer).x1 > right_px and text.get_fontsize() > min_size:
        text.set_fontsize(text.get_fontsize() - 0.5)
    s = text.get_text()
    while text.get_window_extent(renderer).x1 > right_px and len(s) > 8:
        s = s[:-2].rstrip(" ·(")
        text.set_text(s + "…")


def _spread_labels(values: list[float], lo: float, hi: float, gap: float) -> list[float]:
    """Heights for labels that belong at `values` (highest first) so that neighbours are at least `gap` apart and,
    when they fit, all inside lo..hi. The middle label stays where it belongs whenever it can."""
    ys = list(values)
    mid = len(ys) // 2
    for i in range(mid - 1, -1, -1):
        ys[i] = max(ys[i], ys[i + 1] + gap)
    for i in range(mid + 1, len(ys)):
        ys[i] = min(ys[i], ys[i - 1] - gap)
    if ys[0] > hi:
        ys = [y - (ys[0] - hi) for y in ys]
    if ys[-1] < lo:
        ys = [y + (lo - ys[-1]) for y in ys]
    return ys


def figure(r: dict, interval_s: int):
    """The chart as a matplotlib figure (the caller closes it)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BG, PANEL, FG, MUTED, GRID, UP, DOWN, ACC = "#0f1218", "#161a22", "#e6e9ef", "#8a93a3", "#262c37", "#26c08b", "#f0616d", "#6b9bff"
    WARN = "#e0a84a"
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
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi)  # fixed from here on, so the labels below are placed against the final scale
    ends = [("p90", "90%"), ("p50", "median"), ("p10", "10%")]
    heights = _spread_labels([r[key][-1] for key, _ in ends], lo, hi, (hi - lo) * 0.04)  # a narrow band would stack them
    labels = []
    for (key, name), y in zip(ends, heights):
        v = r[key][-1]
        labels.append(ax.annotate(f" {name} {fmt(v, d)} ({pct(v, last)})", (xr, y), color=FG if key == "p50" else MUTED, fontsize=10.5,
                                  va="center", fontweight="bold" if key == "p50" else "normal", annotation_clip=False))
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
    col = WARN if r.get("odd") else UP if r["leans"] > 0 else DOWN if r["leans"] < 0 else MUTED
    head = fig.text(0.035, 0.945, title(r), color=FG, fontsize=17, fontweight="bold", ha="left")
    sub = fig.text(0.035, 0.905, f"Dự báo {steps} nến {r['tf']} · {r['model']} · {r['paths_n']} paths · giờ {r['tz']}", color=MUTED, fontsize=11)
    verdict = fig.text(0.965, 0.945, r["verdict"], color=col, fontsize=15, fontweight="bold", ha="right")
    share = fig.text(0.965, 0.905, f"{r['up_pct']:.0f}% paths kết thúc cao hơn {fmt(last, d)}", color=MUTED, fontsize=11, ha="right")
    renderer = fig.canvas.get_renderer()
    _fit(head, renderer, verdict.get_window_extent(renderer).x0 - 24)  # a long name must not run into the verdict
    _fit(sub, renderer, share.get_window_extent(renderer).x0 - 24)
    fig.text(0.035, 0.02, f"Kronos Forecast · {r['created']} · {DISCLAIMER}", color=MUTED, fontsize=9)
    top = 0.87
    if r.get("odd"):  # said on the picture itself, which is what gets forwarded; above the plot, so it covers nothing
        top = 0.835
        note = fig.text(0.035, 0.865, "  ".join(odd_lines(r, cause=False)), color=WARN, fontsize=10.5, ha="left")
        _fit(note, renderer, 0.965 * fig.bbox.width)
    fig.subplots_adjust(left=0.075, right=0.80, top=top, bottom=0.085)
    # Prices with many digits (0.000003653, or a six-figure index) need more room than the usual margins have.
    width = fig.bbox.width
    ticks_w = max((t.get_window_extent(renderer).width for t in ax.get_yticklabels()), default=0.0)
    labels_w = max(t.get_window_extent(renderer).width for t in labels)
    fig.subplots_adjust(left=min(max(0.075, (ticks_w + 30) / width), 0.2), right=max(min(0.80, 1 - (labels_w + 28) / width), 0.66))
    return fig


def png(r: dict, interval_s: int) -> bytes:
    import matplotlib.pyplot as plt

    fig = figure(r, interval_s)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()
