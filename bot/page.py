"""The shareable interactive chart page for one forecast result (read-only, self-contained)."""
from __future__ import annotations

import html
import json

from .render import DISCLAIMER, far_note, floored_note, fmt, odd_note, pct, sampling_note, title, until, when

TEMPLATE = r"""<!doctype html>
<html lang="vi"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<meta property="og:title" content="__TITLE__"><meta property="og:description" content="__DESC__">
<meta property="og:image" content="__IMG__"><meta name="twitter:card" content="summary_large_image">
<style>
:root{--bg:#f6f7f9;--panel:#fff;--fg:#16191f;--muted:#636b78;--line:#dde1e7;--up:#0e9f6e;--down:#d9434f;--accent:#2f6fdf;
--warn:#a86a00;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color-scheme:light}
@media (prefers-color-scheme:dark){:root{--bg:#0f1218;--panel:#161a22;--fg:#e6e9ef;--muted:#8a93a3;--line:#262c37;--up:#26c08b;--down:#f0616d;--accent:#6b9bff;--warn:#e0a84a;color-scheme:dark}}
*{box-sizing:border-box}[hidden]{display:none!important}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif;padding:16px}
.wrap{max-width:1180px;margin:0 auto;display:grid;grid-template-columns:minmax(0,1fr);gap:12px}
h1{font:600 19px var(--mono);margin:0}.sub{color:var(--muted);font-size:13px}
header{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:baseline}
.pill{font-size:12px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;padding:3px 10px;border-radius:999px;border:1px solid currentColor;color:var(--muted)}
.pill.up{color:var(--up)}.pill.down{color:var(--down)}.pill.warn{color:var(--warn)}
.alert{border:1px solid var(--warn);border-left-width:4px;border-radius:8px;background:var(--panel);padding:9px 12px;font-size:13.5px}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;background:var(--line);border:1px solid var(--line);border-radius:8px;overflow:hidden}
.stat{background:var(--panel);padding:9px 12px;display:grid;gap:2px;min-width:0}
.stat>span{font-size:11px;color:var(--muted);letter-spacing:.04em;text-transform:uppercase}
.stat b{font:500 16px var(--mono);overflow-wrap:anywhere}.stat i{font:normal 12px var(--mono);color:var(--muted)}
.up{color:var(--up)}.down{color:var(--down)}
.box{background:var(--panel);border:1px solid var(--line);border-radius:8px;position:relative;overflow:hidden}
#chart{height:min(62vh,560px);min-height:340px}
#ro{position:absolute;top:6px;left:10px;right:70px;z-index:3;font:12px var(--mono);color:var(--muted);pointer-events:none;display:flex;flex-wrap:wrap;gap:3px 10px}
#ro b{color:var(--fg);font-weight:500}
.ctl{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;font-size:13px}
.ctl label{display:inline-flex;gap:5px;align-items:center;cursor:pointer}
button{font:13px system-ui;color:var(--fg);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:5px 11px;cursor:pointer}
.card{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:12px 14px;min-width:0}
.card h2{font-size:12px;margin:0 0 6px;letter-spacing:.04em;text-transform:uppercase;color:var(--muted)}
.tbl{overflow-x:auto}table{border-collapse:collapse;width:100%;font:12.5px var(--mono)}
th,td{text-align:right;padding:4px 8px;border-bottom:1px solid var(--line);white-space:nowrap}th:first-child,td:first-child{text-align:left}
th{font:500 11.5px system-ui;color:var(--muted)}
.foot{color:var(--muted);font-size:12.5px}
.err{padding:30px;text-align:center;color:var(--muted)}
</style></head><body><div class="wrap">
<header><h1>__TITLE__</h1><span class="sub">__SUB__</span><span class="pill __VCLS__">__VERDICT__</span></header>
__ALERT__
<section class="stats">__STATS__</section>
<div class="box"><div id="ro"></div><div id="chart"><div class="err">Đang tải biểu đồ…</div></div></div>
<div class="ctl">
<label><input type="checkbox" id="o-med" checked> Median</label>
<label><input type="checkbox" id="o-band" checked> Dải 10–90%</label>
<label><input type="checkbox" id="o-mid"> Dải 25–75%</label>
<label><input type="checkbox" id="o-paths"> Các path mẫu</label>
<button id="z-fc" type="button">Phóng vào dự báo</button><button id="z-all" type="button">Xem toàn bộ</button>
</div>
<div class="card"><h2>Dự báo theo từng nến (giờ __TZ__)</h2><div class="tbl"><table><thead><tr><th>Nến mở lúc</th><th>10%</th><th>Median</th><th>90%</th><th>±</th></tr></thead><tbody>__ROWS__</tbody></table></div></div>
<div class="foot">Kronos vẽ nhiều đường giá có thể xảy ra cho các nến sắp tới. Đường đậm là median; dải 10–90% chứa 80% số đường. Median gần 0% trong một dải rộng nghĩa là model không thấy lợi thế. Model chỉ dùng giá và khối lượng, và hướng dự báo có thể đổi khi đổi khung nến hoặc số nến lịch sử. __DISC____FLOORED__<br>Tạo lúc __CREATED__ · __MODEL__ · __PATHS__ paths · __HIST__ nến lịch sử · nguồn dữ liệu: __SOURCE__</div>
</div>
<script src="https://unpkg.com/lightweight-charts@4.1.3/dist/lightweight-charts.standalone.production.js"></script>
<script>
const R = __JSON__;
(function () {
  const el = document.getElementById("chart");
  if (!window.LightweightCharts) { el.innerHTML = '<div class="err">Không tải được thư viện biểu đồ. Hãy tải lại trang.</div>'; return; }
  el.innerHTML = "";
  const LC = LightweightCharts, $ = (i) => document.getElementById(i);
  const f = (v) => v.toLocaleString("en-US", { minimumFractionDigits: R.dec, maximumFractionDigits: R.dec });
  const css = () => { const s = getComputedStyle(document.documentElement), g = (k) => s.getPropertyValue(k).trim();
    return { bg: g("--panel"), fg: g("--fg"), muted: g("--muted"), line: g("--line"), up: g("--up"), down: g("--down"), acc: g("--accent") }; };
  const chart = LC.createChart(el, { autoSize: true, timeScale: { timeVisible: true, secondsVisible: false, rightOffset: 4, borderVisible: false },
    rightPriceScale: { borderVisible: false, scaleMargins: { top: 0.08, bottom: 0.2 } }, crosshair: { mode: LC.CrosshairMode.Normal },
    localization: { timeFormatter: (t) => new Date(t * 1000).toISOString().slice(0, 16).replace("T", " ") + " " + R.tz } });
  const pf = { type: "price", precision: R.dec, minMove: Math.pow(10, -R.dec) };
  const candles = chart.addCandlestickSeries({ priceLineVisible: false, borderVisible: false, priceFormat: pf });
  const vol = chart.addHistogramSeries({ priceScaleId: "vol", priceFormat: { type: "volume" }, lastValueVisible: false, priceLineVisible: false });
  chart.priceScale("vol").applyOptions({ scaleMargins: { top: 0.84, bottom: 0 } });
  const lo = { lastValueVisible: false, priceLineVisible: false, crosshairMarkerVisible: false, priceFormat: pf };
  const join = (a) => [{ time: R.last_t, value: R.last }, ...R.future.map((t, i) => ({ time: t, value: a[i] }))];
  const paths = R.sample_paths.map((p) => { const s = chart.addLineSeries({ ...lo, lineWidth: 1, visible: false }); s.setData(join(p)); return s; });
  const mk = (a, o) => { const s = chart.addLineSeries({ ...lo, ...o }); s.setData(join(a)); return s; };
  const p25 = mk(R.p25, { lineWidth: 1, lineStyle: LC.LineStyle.Dotted, visible: false }), p75 = mk(R.p75, { lineWidth: 1, lineStyle: LC.LineStyle.Dotted, visible: false });
  const p10 = mk(R.p10, { lineWidth: 1, lineStyle: LC.LineStyle.Dashed, lastValueVisible: true, title: "10%" });
  const p90 = mk(R.p90, { lineWidth: 1, lineStyle: LC.LineStyle.Dashed, lastValueVisible: true, title: "90%" });
  const med = mk(R.p50, { lineWidth: 2, lastValueVisible: true, title: "median", crosshairMarkerVisible: true });
  const now = candles.createPriceLine({ price: R.last, lineWidth: 1, lineStyle: LC.LineStyle.Dotted, axisLabelVisible: false, title: "giá cuối" });
  candles.setData(R.candles.map(({ time, open, high, low, close }) => ({ time, open, high, low, close })));
  function paint() { const c = css();
    chart.applyOptions({ layout: { background: { type: "solid", color: c.bg }, textColor: c.muted, fontSize: 11 }, grid: { vertLines: { color: c.line }, horzLines: { color: c.line } } });
    candles.applyOptions({ upColor: c.up, downColor: c.down, wickUpColor: c.up, wickDownColor: c.down });
    [p10, p90, p25, p75, med].forEach((s) => s.applyOptions({ color: c.acc })); paths.forEach((s) => s.applyOptions({ color: c.acc + "40" }));
    vol.setData(R.candles.map((b) => ({ time: b.time, value: b.volume, color: (b.close >= b.open ? c.up : c.down) + "55" }))); now.applyOptions({ color: c.muted }); }
  paint(); matchMedia("(prefers-color-scheme: dark)").addEventListener("change", paint);
  $("o-med").onchange = (e) => med.applyOptions({ visible: e.target.checked });
  $("o-band").onchange = (e) => [p10, p90].forEach((s) => s.applyOptions({ visible: e.target.checked }));
  $("o-mid").onchange = (e) => [p25, p75].forEach((s) => s.applyOptions({ visible: e.target.checked }));
  $("o-paths").onchange = (e) => paths.forEach((s) => s.applyOptions({ visible: e.target.checked }));
  const n = R.future.length, iv = R.candles.length > 1 ? R.candles[R.candles.length - 1].time - R.candles[R.candles.length - 2].time : 3600;
  const zoom = () => chart.timeScale().setVisibleRange({ from: R.last_t - iv * Math.max(60, n * 4), to: R.future[n - 1] });
  zoom(); $("z-fc").onclick = zoom; $("z-all").onclick = () => chart.timeScale().fitContent();
  const ro = $("ro"), idle = () => { ro.innerHTML = "<span>Chạm hoặc rê chuột lên biểu đồ để xem giá</span>"; }; idle();
  chart.subscribeCrosshairMove((p) => { if (!p || !p.time) return idle(); const c = p.seriesData.get(candles);
    if (c) { ro.innerHTML = `<span>O <b>${f(c.open)}</b></span><span>H <b>${f(c.high)}</b></span><span>L <b>${f(c.low)}</b></span><span>C <b>${f(c.close)}</b></span>`; return; }
    const i = R.future.indexOf(p.time); if (i >= 0) ro.innerHTML = `<span>Dự báo</span><span>10% <b>${f(R.p10[i])}</b></span><span>median <b>${f(R.p50[i])}</b></span><span>90% <b>${f(R.p90[i])}</b></span>`; });
})();
</script></body></html>"""


def build(r: dict, base_url: str, interval_s: int) -> str:
    d, last, e = r["dec"], r["last"], -1
    cls = lambda v: "up" if v > last else "down" if v < last else ""
    stats = [
        ("Giá đóng nến " + when(r["last_t"], interval_s), fmt(last, d), f"giờ {r['tz']}"),
        (f"Median sau {r['steps']} nến · {until(r, interval_s)}", f'<span class="{cls(r["p50"][e])}">{fmt(r["p50"][e], d)}</span>', pct(r["p50"][e], last)),
        ("Dải 10–90%", f"{fmt(r['p10'][e], d)} – {fmt(r['p90'][e], d)}", f"{pct(r['p10'][e], last)} … {pct(r['p90'][e], last)}"),
        ("Dải 25–75%", f"{fmt(r['p25'][e], d)} – {fmt(r['p75'][e], d)}", f"{pct(r['p25'][e], last)} … {pct(r['p75'][e], last)}"),
        ("Paths kết thúc cao hơn", f"{r['up_pct']:.0f}%", f"trên {r['paths_n']} paths"),
    ]
    stats_html = "".join(f'<div class="stat"><span>{html.escape(k)}</span><b>{b}</b><i>{html.escape(i)}</i></div>' for k, b, i in stats)
    n = r["steps"]
    every = max(1, -(-n // 14))
    idx = list(range(every - 1, n, every))
    if idx[-1] != n - 1:
        idx.append(n - 1)
    rows = "".join(f'<tr><td>{when(r["future"][i], interval_s)}</td><td>{fmt(r["p10"][i], d)}</td><td class="{cls(r["p50"][i])}">{fmt(r["p50"][i], d)}</td>'
                   f'<td>{fmt(r["p90"][i], d)}</td><td class="{cls(r["p50"][i])}">{pct(r["p50"][i], last)}</td></tr>' for i in idx)
    t = html.escape(title(r))
    data = {k: r[k] for k in ("dec", "tz", "last", "last_t", "candles", "future", "p10", "p25", "p50", "p75", "p90", "sample_paths")}
    rep = {
        "__TITLE__": t, "__SUB__": html.escape(f"Dự báo {n} nến {r['tf']} · {r['model']} · {r['paths_n']} paths"),
        "__DESC__": html.escape(f"{r['verdict']}: median {pct(r['p50'][e], last)} sau {n} nến {r['tf']}, {r['up_pct']:.0f}% paths tăng. {DISCLAIMER}"),
        "__IMG__": f"{base_url}/c/{r['id']}.png", "__VCLS__": "warn" if r.get("odd") else "up" if r["leans"] > 0 else "down" if r["leans"] < 0 else "",
        "__ALERT__": f'<div class="alert">{html.escape(odd_note(r))}</div>' if r.get("odd") else "",
        "__VERDICT__": html.escape(r["verdict"]), "__STATS__": stats_html, "__ROWS__": rows, "__TZ__": html.escape(r["tz"]),
        "__DISC__": DISCLAIMER, "__FLOORED__": "".join(" " + html.escape(n) for n in (far_note(r), floored_note(r)) if n), "__CREATED__": r["created"], "__MODEL__": html.escape(r["model"] + (" · " + sampling_note(r) if sampling_note(r) else "")), "__PATHS__": str(r["paths_n"]),
        "__SOURCE__": html.escape(r["source"]), "__HIST__": str(r.get("history", len(r["candles"]))), "__JSON__": json.dumps(data, separators=(",", ":")).replace("</", "<\\/"),
    }
    out = TEMPLATE
    for k, v in rep.items():
        out = out.replace(k, v)
    return out
