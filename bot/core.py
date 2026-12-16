"""Handle one Telegram update: understand it, run the forecast, reply with the chart.

Everything platform-specific (how Kronos is run, how files are persisted) comes in through Ctx,
so this module runs the same on Modal and in a local test.
"""
from __future__ import annotations

import io
import json
import math
import os
import re
import secrets
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import requests

from . import market, render, rich, store, usage
from . import watch as watchlib
from . import settings as cfg
from .parse import DEFAULT_STEPS, INTERVALS, MAX_PATHS, MAX_STEPS, MAX_WORK, TF_LABEL, ParseError, Req, parse

LOOKBACK = 512
EXAMPLES = [
    ("#LTC:Binance H4 500", "LTC perp Binance, nến 4h, 500 paths"),
    ("btc d1", "BTC, nến ngày"),
    ("sol bybit m15 300 tới 3 giờ", "SOL Bybit, nến 15 phút, 300 paths, dự báo 3 giờ"),
    ("eth h4 30 nến base", "30 nến tới, model base"),
    ("eth/btc okx d1 spot", "cặp ETH/BTC spot trên OKX"),
    ("HOSE:HPG D1", "cổ phiếu Việt Nam"),
    ("NASDAQ:AAPL H1", "cổ phiếu Mỹ"),
    ("FX:EURUSD H4", "forex"),
    ("OANDA:XAUUSD D1", "vàng"),
]
CAVEAT = ("Kronos chỉ nhìn giá và khối lượng của khoảng 500 nến gần nhất. Thử lại 960 dự báo trên dữ liệu quá khứ của 8 mã, "
          "hướng dự báo chỉ đúng khoảng một nửa số lần (ngang tung đồng xu), và giá thật nằm trong dải 10–90% khoảng 6/10 lần "
          "chứ không phải 8/10. Vì vậy hãy xem đây là tham khảo, đừng coi hướng là tín hiệu mua bán.",
          "Hướng dự báo có thể đổi khi đổi khung nến, và với mã vừa tăng hoặc giảm mạnh (hay gặp ở D1, W1) model hay đoán giá "
          "bật ngược về mức trung bình. Khi mức đó vượt quá biến động thường thấy của mã, bot ghi “Dự báo bất thường” thay cho hướng.")


def help_html(s: dict, note: str | None = None) -> str:
    """The /help message. s: the owner's settings, so the defaults shown are the ones in force."""
    code = lambda t: f"<code>{rich.esc(t)}</code>"
    out = [f"<p>{rich.esc(note)}</p>" if note else "",
           "<h3>Kronos Forecast</h3><p>Gõ mã để xem dự báo.</p>",
           "<h4>Ví dụ</h4>",
           rich.ul([f"{code(c)} — {rich.esc(what)}" for c, what in EXAMPLES]),
           "<h4>Mặc định (khi bạn không ghi)</h4>",
           f"<p>{rich.esc(cfg.summary(s))}</p><p>Cặp USDT nếu chỉ ghi tên coin. Đổi các mặc định này bằng /setting.</p>",
           "<h4>Cách ghi</h4>",
           rich.table([
               ("Khung nến", "M1 M5 M15 M30 H1 H2 H4 H6 H12 D1 W1"),
               ("Dự báo bao xa", f"{code('tới 3 ngày')}, {code('tới 12 giờ')}, {code('30 nến')}"),
               ("Số paths", "một số đứng riêng, ví dụ " + code("300")),
               ("Model", f"{code('mini')}, {code('small')}, {code('base')}"),
               ("Thị trường", f"{code('perp')} hoặc {code('spot')}"),
               ("File CSV", "gửi file là bot tự nhận khung nến; chú thích tuỳ chọn, ví dụ " + code("300 base")),
           ]),
           "<h4>Theo dõi tự động</h4>",
           f"<p>{code('/watch btc h4')} — bot tự chạy dự báo mỗi khi một nến H4 của BTC đóng. {code('/watch')} xem danh sách, "
           f"{code('/unwatch btc h4')} để dừng.</p>",
           "<h4>Lưu ý</h4>",
           "".join(f"<blockquote>{rich.esc(c)}</blockquote>" for c in CAVEAT),
           rich.row([rich.button("▶️ BTC H4", data="ex:btc h4"), rich.button("▶️ ETH D1", data="ex:eth d1"),
                     rich.button("▶️ HPG D1", data="ex:HOSE:HPG d1")]),
           rich.row([rich.button("🔔 Theo dõi", data="cmd:watch"), rich.button("⚙️ Cài đặt", data="cmd:setting"),
                     rich.button("📊 Chi phí", data="cmd:status"), rich.button("🔧 Kiểm tra", data="cmd:diag")]),
           "<footer>/help — hướng dẫn · /watch — theo dõi tự động · /setting — thông số Kronos · /status — credit và chi phí · "
           "/diag — kiểm tra máy chủ và kết nối tới các sàn</footer>"]
    return "".join(out)


@dataclass
class Ctx:
    token: str
    data_dir: Path
    base_url: str                                   # public URL of the web endpoint, no trailing slash
    forecast: Callable[..., dict]                   # (model, rows, ts, future_ts, n_paths) -> {"paths": [...], "device": str}
    info: Callable[[], dict] | None = None          # hardware, speed and a self-check of the sampler (for /diag)
    warm: Callable[[str], None] | None = None       # start loading a model in the background
    max_work: int = MAX_WORK                        # largest paths x candles one request may ask for
    owner: int | None = None                        # force this Telegram user id as the owner (else: first /start)
    answer_callbacks: bool = True                   # False when the webhook endpoint already answered the button press
    commit: Callable[[], None] = lambda: None       # persist data_dir
    reload: Callable[[], None] = lambda: None       # refresh data_dir before reading
    api: str = "https://api.telegram.org"
    sent: list = field(default_factory=list)        # filled in tests
    refused: list = field(default_factory=list)     # (method, Telegram's reason) for every call that failed
    strict: bool = False                            # True: a refused rich message is not sent again as plain text
    rich_failed: bool = False                       # a refusal was already noted for /diag during this update
    cost: dict | None = None                        # usage.prices(...) of the server this runs on; None: costs are not tracked
    started: float = 0.0                            # when the worker began this update (epoch seconds)
    boot: float = 0.0                               # seconds the worker took to start for this update (0 if it was running)
    billing: Callable[[], dict] | None = None       # the hosting account's own figures, for /status
    versions: Callable[[], list] | None = None      # upstream.rows(): what runs here and whether newer exists, for /status
    watch_cost: dict | None = None                  # usage.prices(...) of the worker that runs the watches (it shuts down sooner)
    heartbeat: Callable[[], dict | None] | None = None  # {"t": epoch} of the scheduler's last look at the watches, for /diag


def scrub(ctx: Ctx, text: str) -> str:
    """Error text that is safe to log or show: a failed request's message contains its URL, and the URL the bot token."""
    return text.replace(ctx.token, "<token>") if ctx.token else text


def tg(ctx: Ctx, method: str, files: dict | None = None, timeout: float = 60, **params) -> dict:
    if isinstance(params.get("text"), str):
        params["text"] = params["text"][:4000]  # Telegram refuses messages over 4096 characters
    data = {k: (json.dumps(v) if isinstance(v, (dict, list, bool)) else v) for k, v in params.items() if v is not None}
    try:
        r = requests.post(f"{ctx.api}/bot{ctx.token}/{method}", data=data, files=files, timeout=timeout)
        out = r.json()
    except Exception as e:
        print(f"[tg] {method} failed: {type(e).__name__}: {scrub(ctx, str(e))[:300]}", flush=True)
        ctx.refused.append((method, f"{type(e).__name__} (không gọi được Telegram)"))
        return {}
    if not out.get("ok"):
        print(f"[tg] {method} -> {out.get('description')}", flush=True)
        ctx.refused.append((method, str(out.get("description"))[:300]))
    result = out.get("result")
    return result if isinstance(result, dict) else {"ok": True} if result else {}


def send(ctx: Ctx, chat_id: int, body: str, photo: bytes | None = None, edit: int | None = None, detect: bool = False,
         quiet: bool = False, fallback: Callable[[], dict] | None = None, timeout: float = 60) -> dict:
    """Send (or, with edit=message id, replace) a Telegram rich message. body: rich HTML, see bot/rich.py.

    photo: PNG bytes shown where the body has <img src="tg://photo?id=chart"/>.
    detect: let Telegram turn /commands, links and the like in the text into something to tap. Off by default: a
    message full of prices would get some of them read as phone numbers.
    If Telegram refuses the rich form, the same content goes out the plain way (fallback(), or the text without its
    buttons), so the owner is never left without an answer; the refusal is kept for /diag.
    """
    msg: dict = {"html": body[:rich.LIMIT]}
    if not detect:
        msg["skip_entity_detection"] = True
    files = None
    if photo is not None:
        msg["media"] = [{"id": render.PHOTO_ID, "media": {"type": "photo", "media": f"attach://{render.PHOTO_ID}"}}]
        files = {render.PHOTO_ID: ("kronos.png", photo, "image/png")}
    seen = len(ctx.refused)
    if edit:
        out = tg(ctx, "editMessageText", timeout=timeout, chat_id=chat_id, message_id=edit, rich_message=msg)
    else:
        out = tg(ctx, "sendRichMessage", files=files, timeout=timeout, chat_id=chat_id, rich_message=msg,
                 disable_notification=True if quiet else None)
    if out or ctx.strict:
        return out
    why = ctx.refused[seen][1] if len(ctx.refused) > seen else ""
    if "not modified" in why:  # an edit that changes nothing (the same button pressed twice) is not a failure
        return {"ok": True}
    if not ctx.rich_failed:  # once per update is enough for /diag
        ctx.rich_failed = True
        try:
            store.add_error(ctx.data_dir, "tin nhắn rich bị Telegram từ chối, đã gửi dạng thường", why)
            ctx.commit()
        except Exception:
            traceback.print_exc()
    if fallback:
        return fallback()
    text = rich.plain(body)
    if edit:
        return tg(ctx, "editMessageText", timeout=timeout, chat_id=chat_id, message_id=edit, text=text)
    if photo is not None:
        return tg(ctx, "sendPhoto", files={"photo": ("kronos.png", photo, "image/png")}, timeout=timeout, chat_id=chat_id, caption=text[:1000])
    return tg(ctx, "sendMessage", timeout=timeout, chat_id=chat_id, text=text)


def say(ctx: Ctx, chat_id: int, text: str, edit: int | None = None, quiet: bool = False) -> dict:
    """A short plain-text answer, as a rich message."""
    return send(ctx, chat_id, rich.p(text), edit=edit, detect=True, quiet=quiet)


# ---------------------------------------------------------------- state

def load_state(ctx: Ctx) -> dict:
    for attempt in range(3):  # a refresh of the storage can fail for a moment
        try:
            ctx.reload()
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    return store.read_state(ctx.data_dir)  # raises if the file is damaged: never a new owner because of a bad file


def note_error(ctx: Ctx, what: str, e: BaseException) -> None:
    """Keep the error where /diag can show it later; the server's own log is only kept for a day."""
    try:
        store.add_error(ctx.data_dir, what, f"{type(e).__name__}: {scrub(ctx, str(e))[:300]}")
        ctx.commit()
    except Exception:
        traceback.print_exc()


def save_state(ctx: Ctx, state: dict) -> None:
    store.write_json(ctx.data_dir / "state.json", state)
    ctx.commit()


def load_result(ctx: Ctx, rid: str) -> dict | None:
    try:
        path = store.result_path(ctx.data_dir, rid, "json")
    except ValueError:
        return None
    if not path.exists():
        ctx.reload()
    return store.read_json(path)


# ---------------------------------------------------------------- forecast

def describe(req: Req) -> str:
    what = req.symbol if req.kind == "yahoo" else "file CSV" if req.kind == "csv" else \
        f"{req.base}/{req.quote} {'perp' if req.perp else 'spot'}" + (f" · {market.NICE.get(req.exchange, req.exchange)}" if req.exchange else "")
    far = f"{req.steps} nến" if req.steps else f"tới {req.horizon}"
    return f"{what} · {TF_LABEL.get(req.interval, req.interval)} · {far} · {req.paths} paths · {req.model}"


def watchable(req: Req) -> bool:
    return req.kind != "csv" and market.seconds(req.interval) >= watchlib.MIN_INTERVAL


def watch_button(rid: str, req: Req, watching: bool) -> tuple[str, str] | None:
    """(label, callback data) of the button that starts or stops watching what a result shows."""
    if not watchable(req):
        return None
    return ("🔕 Dừng theo dõi", f"uw:{watchlib.watch_id(req.to_dict())}") if watching else ("🔔 Theo dõi", f"w:{rid}")


def keyboard(rid: str, req: Req, url: str, watching: bool = False) -> dict:
    """Buttons under a result. At most four short labels per row, so phones don't cut them off."""
    wb = watch_button(rid, req, watching)
    rows = [[{"text": "📈 Biểu đồ tương tác", "url": url}] + ([{"text": wb[0], "callback_data": wb[1]}] if wb else [])]
    if req.kind != "csv":
        tfs = [t for t in ("1h", "4h", "1d", "1w") if t != req.interval][:3]
        rows.append([{"text": "🔁 Lại", "callback_data": f"re:{rid}"}] +
                    [{"text": TF_LABEL[t], "callback_data": f"tf:{rid}:{t}"} for t in tfs])
        rows.append([{"text": f"{n} paths", "callback_data": f"p:{rid}:{n}"} for n in (200, 500, 1000) if n != req.paths][:2] +
                    [{"text": f"{n} nến", "callback_data": f"st:{rid}:{n}"} for n in (6, 12, 30) if n != req.steps][:2])
    return {"inline_keyboard": rows}


def buttons(rid: str, req: Req, url: str, watching: bool = False) -> str:
    """The same buttons as keyboard(), as rows inside a rich message."""
    wb = watch_button(rid, req, watching)
    rows = [rich.row([rich.button("📈 Biểu đồ tương tác", url=url, style="primary")] + ([rich.button(wb[0], data=wb[1])] if wb else []))]
    if req.kind != "csv":
        tfs = [t for t in ("1h", "4h", "1d", "1w") if t != req.interval][:3]
        rows.append(rich.row([rich.button("🔁 Lại", data=f"re:{rid}")] + [rich.button(TF_LABEL[t], data=f"tf:{rid}:{t}") for t in tfs]))
        rows.append(rich.row([rich.button(f"{n} paths", data=f"p:{rid}:{n}") for n in (200, 500, 1000) if n != req.paths][:2] +
                             [rich.button(f"{n} nến", data=f"st:{rid}:{n}") for n in (6, 12, 30) if n != req.steps][:2]))
    return "".join(rows)


SMALL_STD, SAFE_STD = 1e-3, 1e-2


def unit_scale(rows: np.ndarray) -> tuple[float, float]:
    """Powers of ten to quote prices and volume in before they go to Kronos: (price factor, volume factor).

    Kronos normalises every column as (x - mean) / (std + 1e-5). For a coin priced around 0.00001 that 1e-5 is
    larger than the standard deviation itself, so the model is shown an almost flat line and what it forecasts is
    noise. Quoting the same market per thousand or per million coins (what exchanges do with 1000PEPE) changes
    nothing real and gives the model a series it can read. Ordinary prices are left exactly as they are.
    """
    def up(std: float) -> float:
        return 10.0 ** math.ceil(math.log10(SAFE_STD / std)) if 0 < std < SMALL_STD else 1.0

    o, h, l, c, v = (rows[:, i] for i in range(5))
    stds = [s for s in (float(np.std(x)) for x in (o, h, l, c)) if s > 0]
    kp = up(min(stds)) if stds else 1.0
    amount = v * (o + h + l + c) / 4 * kp  # the sixth column Kronos builds for itself
    return kp, max(up(float(np.std(v))), up(float(np.std(amount))))


def infer_interval(ts) -> str | None:
    """The candle size of a series, from the most common gap between rows (gaps for nights and weekends are rarer)."""
    gaps = ts.diff().dt.total_seconds().dropna()
    if gaps.empty:
        return None
    gap = float(gaps.mode().iloc[0])
    return next((name for name in INTERVALS if market.seconds(name) == gap), None)


def run(ctx: Ctx, chat_id: int, req: Req, csv_text: str | None = None, watch: dict | None = None, mark: bool = False) -> dict:
    """Make one forecast and send it. Returns {"state": "sent", "r": the result} or {"state": "error", "error": text}.

    watch: the record of the watch this run is for. Such a run says nothing until it has a result (nobody asked just
    now), and returns {"state": "same"} when no candle has closed since the watch's last forecast.
    mark: the result is the first of a watch being set up, so its button offers to stop the watch.
    """
    t_run = time.time()
    mid = None if watch else say(ctx, chat_id, f"⏳ {describe(req)}\nĐang lấy dữ liệu…").get("message_id")

    def tell(text: str) -> None:
        if not watch:
            say(ctx, chat_id, text, edit=mid)

    try:
        if ctx.warm:
            ctx.warm(req.model)  # the model loads while the candles are being fetched
        if req.kind == "csv":
            try:
                full = market.load_csv(io.StringIO(csv_text), market.SEEN)
            except market.DataError:
                raise
            except Exception as e:  # not a table, wrong separator, unreadable dates...
                raise market.DataError(f"Không đọc được file CSV ({type(e).__name__}). File cần các cột time, open, high, low, close.")
            if len(full) < 64:
                raise market.DataError(f"File chỉ có {len(full)} nến dùng được; Kronos cần ít nhất 64.")
            found = infer_interval(full["timestamps"].tail(LOOKBACK))  # the file itself says what its candles are
            if found is None:
                raise market.DataError("Mình không nhận ra khung nến của file: khoảng cách giữa các dòng không khớp khung nào "
                                       "bot hỗ trợ (" + ", ".join(TF_LABEL[i] for i in INTERVALS) + ").")
            if req.interval_given and req.interval != found:
                raise market.DataError(f"File này là nến {TF_LABEL[found]} nhưng chú thích ghi {TF_LABEL[req.interval]}. "
                                       f"Bạn gửi lại với chú thích đúng, hoặc bỏ khung nến khỏi chú thích để bot tự nhận.")
            req.interval = found
            full = market.drop_forming(full, market.seconds(found))
            if len(full) < 64:
                raise market.DataError(f"File chỉ có {len(full)} nến đã đóng; Kronos cần ít nhất 64.")
            mk = market.Market(full.tail(LOOKBACK).reset_index(drop=True), "file CSV", "UTC", False, "CSV", seen=full["timestamps"])
        elif req.kind == "yahoo":
            mk = market.load_yahoo(req.symbol, req.interval, LOOKBACK)
        else:
            mk = market.load_crypto(req.base, req.quote, req.perp, req.exchange, req.interval, LOOKBACK, alts=req.alts)
            if mk.reading:  # found under another reading of the ticker: the buttons under the result go straight there
                req.base, req.quote, req.perp = req.alts[mk.reading - 1]
            req.alts = None

        if watch and watch.get("last") == render.epoch(mk.df["timestamps"].iloc[-1]):
            return {"state": "same"}  # the candle the watch is waiting for is not in the data yet
        iv = market.seconds(req.interval)
        prices = mk.df[["open", "high", "low", "close", "volume"]].to_numpy(dtype="float64")
        if not np.isfinite(prices).all():
            raise market.DataError("Dữ liệu có ô trống hoặc không phải số. Kronos cần đủ open, high, low, close cho mọi nến.")
        if (prices[:, :4] <= 0).any():
            raise market.DataError("Dữ liệu có giá bằng 0 hoặc âm nên không dự báo được.")
        if np.ptp(prices[:, 3]) == 0:
            raise market.DataError(f"Giá đóng cửa không đổi suốt {len(prices)} nến gần nhất nên không có gì để dự báo.")

        hz = market.seconds(req.horizon) if req.horizon else None
        if hz is not None and hz < iv:
            raise ParseError(f"Khoảng dự báo ({req.horizon}) ngắn hơn một nến {TF_LABEL.get(req.interval, req.interval)}.")
        future = market.future_index(mk.df["timestamps"], iv, mk.always_open, steps=req.steps, hz=hz, seen=mk.seen)
        steps = len(future)
        if steps > MAX_STEPS:
            raise ParseError(f"Như vậy là {steps} nến, vượt giới hạn {MAX_STEPS}. Hãy chọn khung nến lớn hơn hoặc dự báo ngắn hơn.")
        if steps * req.paths > ctx.max_work:
            fits = max(4, ctx.max_work // steps)
            if req.paths_given:
                raise ParseError(f"{req.paths} paths × {steps} nến là quá nặng (giới hạn {ctx.max_work:,} path-nến). "
                                 f"Giảm còn khoảng {fits} paths hoặc dự báo ít nến hơn.")
            req.paths = fits  # nobody asked for the default number; use what fits this horizon

        tell(f"🧠 {mk.label} · {mk.source} · {TF_LABEL.get(req.interval, req.interval)}\n"
             f"Đang chạy Kronos-{req.model}: {req.paths} paths × {steps} nến…")
        df = mk.df
        given = prices[-req.history:] if req.history else prices  # the owner may give Kronos a shorter history (/setting)
        kp, kv = unit_scale(given)  # 1, 1 except for prices or volumes too small for Kronos's normalisation
        rows = given if kp == kv == 1 else given * np.array([kp, kp, kp, kp, kv])
        t0 = time.time()
        out = ctx.forecast(req.model, rows.tolist(), [render.epoch(t) for t in df["timestamps"]][-len(rows):],
                           [render.epoch(t) for t in future], req.paths, T=req.temp, top_p=req.top_p, top_k=req.top_k)
        took = time.time() - t0
        paths = np.asarray(out["paths"], dtype="float64") / kp
        if paths.ndim != 2 or paths.shape[1] != steps or not np.isfinite(paths).all():
            raise RuntimeError("Kronos trả về kết quả không hợp lệ")

        rid = secrets.token_urlsafe(9)
        r = render.summarize(rid, req.to_dict(), mk, future, paths, out.get("seconds", took), out.get("device", ""))
        if r["floored_pct"] > 50:
            raise market.DataError("Kronos cho giá âm ở hơn nửa số đường giá: mã này đã rơi quá sâu trong các nến gần đây, "
                                   "ngoài thang đo mà model dùng được. Bạn thử khung nến nhỏ hơn nhé.")
        r["history"] = out.get("history", len(rows))
        seen_closes = given[-r["history"]:, 3]  # what Kronos was shown: far from their mean it predicts a jump back to it
        if len(seen_closes) > 1 and seen_closes.std() > 0:
            r["wmean"], r["wz"] = float(seen_closes.mean()), round(float((seen_closes[-1] - seen_closes.mean()) / seen_closes.std()), 2)
            render.mark_far(r)
        if req.kind != "csv":  # for /watch: when the next candle is finished, and about how many close in a month
            try:
                r["next_close"] = market.next_close(mk, iv)
                times = None if mk.always_open else [render.epoch(t) for t in (mk.seen if mk.seen is not None else df["timestamps"])]
                r["per_month"] = round(watchlib.per_month(iv, mk.always_open, times), 1)
            except Exception:  # the forecast itself is fine without them
                traceback.print_exc()
        if ctx.cost:  # start-up + everything up to here + two seconds to send + the wait before the worker shuts down
            r["cost"] = round(usage.one(ctx.cost, time.time() - (ctx.started or t_run) + 2, ctx.boot), 5)
        img = render.png(r, iv)
        url = f"{ctx.base_url}/c/{rid}"
        unsaved = None
        try:
            store.write_json(store.result_path(ctx.data_dir, rid, "json"), r)
            store.write_bytes(store.result_path(ctx.data_dir, rid, "png"), img)
            ctx.commit()
        except Exception as e:  # the forecast is done; without storage it only loses its link and buttons
            traceback.print_exc()
            unsaved, url = e, None

        watching = bool(watch) or mark or (watchable(req) and watchlib.path(ctx.data_dir, watchlib.watch_id(req.to_dict())).exists())
        lead = f"🔔 Theo dõi tự động: nến {TF_LABEL.get(req.interval, req.interval)} vừa đóng." if watch else ""

        def old_way() -> dict:  # only if Telegram refuses the rich message
            text = (lead + "\n" if lead else "") + render.caption(r, url, iv) \
                + ("" if url else "\n(Không lưu được kết quả nên lần này không có link và nút bấm.)")
            return tg(ctx, "sendPhoto", files={"photo": ("kronos.png", img, "image/png")}, chat_id=chat_id,
                      caption=text, parse_mode="HTML", reply_markup=keyboard(rid, req, url, watching) if url else None)

        sent = send(ctx, chat_id, render.rich_result(r, url, iv, buttons(rid, req, url, watching) if url else "", lead=lead),
                    photo=img, fallback=old_way)
        ctx.sent.append(r)
        print(f"[run] {describe(req)} -> {rid}: sampling {r['seconds']}s on {r['device']}", flush=True)
        if sent and mid:
            tg(ctx, "deleteMessage", chat_id=chat_id, message_id=mid)
        elif not sent:
            tell(f"Đã có kết quả nhưng không gửi được ảnh. Xem tại: {url}" if url else
                 "Đã có kết quả nhưng không gửi được ảnh, bạn thử lại nhé.")
        if unsaved:  # after the reply: writing the note commits the storage, which can take long while storage is failing
            note_error(ctx, "lưu kết quả " + describe(req), unsaved)
        return {"state": "sent", "r": r} if sent else {"state": "error", "error": "Telegram không nhận tin nhắn kết quả"}
    except (ParseError, market.DataError) as e:
        tell(f"⚠️ {e}")
        return {"state": "error", "error": str(e)}
    except Exception as e:
        traceback.print_exc()
        tell(f"❌ Có lỗi khi chạy dự báo: {type(e).__name__}: {scrub(ctx, str(e))[:300]}\nBạn thử lại sau ít phút nhé.")
        note_error(ctx, describe(req), e)
        return {"state": "error", "error": f"{type(e).__name__}: {scrub(ctx, str(e))[:200]}"}
    except BaseException:  # the server is taking this worker away (preemption, time limit): don't leave "Đang chạy…" behind
        if mid:
            tg(ctx, "editMessageText", timeout=8, chat_id=chat_id, message_id=mid, rich_message={
                "html": rich.p("⚠️ Máy chủ ngắt giữa chừng. Nếu vài phút nữa chưa có kết quả, bạn gửi lại lệnh nhé.")})
        raise


# ---------------------------------------------------------------- diagnostics

def diag_lines(ctx: Ctx) -> list[str]:
    """What the server is, how fast it samples, whether the fast sampler matches the reference, and what it can reach."""
    lines = [f"Khu vực máy chủ: {os.environ.get('MODAL_REGION', 'không rõ')}"]
    if ctx.info:
        try:
            i = ctx.info()
            c = i.get("check") or {}
            ok = c.get("paths") and c.get("identical_paths") == c.get("paths")
            lines.append(f"Máy chạy Kronos: {i['device']} · {i.get('cpu', '')}")
            lines.append(f"Tốc độ: 500 paths × 6 nến trong {i['seconds_500x6']:.1f} giây (torch {i.get('torch')}, "
                         f"{i.get('threads')} luồng / {i.get('host_cores')} lõi máy chủ)")
            lines.append(f"{'✅' if ok else '❌'} So với Kronos gốc: {c.get('identical_paths')}/{c.get('paths')} đường giá giống hệt"
                         + (f" (lệch tối đa {c['max_rel_diff'] * 100:.5f}%)" if ok and c.get("max_rel_diff") is not None else ""))
        except Exception as e:
            lines.append(f"❌ Máy chạy Kronos: {type(e).__name__}: {str(e)[:200]}")
    try:
        ip = requests.get("https://ipinfo.io/json", timeout=10).json()
        lines.append(f"IP ra ngoài: {ip.get('country', '?')} · {ip.get('city', '?')} · {ip.get('org', '?')}")
    except Exception:
        pass
    for ex_id, sym in (("binance", "BTC/USDT:USDT"), ("binance", "BTC/USDT"), ("okx", "BTC/USDT:USDT"), ("bybit", "BTC/USDT:USDT")):
        name = f"{market.NICE[ex_id]} {'perp' if ':' in sym else 'spot'}"
        try:
            t0 = time.time()
            df = market.fetch(market._exchange(ex_id), sym, "4h", 70)
            lines.append(f"✅ {name}: {len(df)} nến ({time.time() - t0:.1f}s)")
        except Exception as e:
            lines.append(f"❌ {name}: {type(e).__name__}")
            if ex_id == "binance" and ":" not in sym:  # spot forecasts also work through Binance's market-data host
                try:
                    df = market.fetch(market._exchange("binance", data_host=True), sym, "4h", 70)
                    lines[-1] = f"✅ {name}: {len(df)} nến, qua máy chủ dữ liệu công khai của Binance"
                except Exception:
                    pass
    try:
        t0 = time.time()
        mk = market.load_yahoo("NASDAQ:AAPL", "1d", 70)
        lines.append(f"✅ Yahoo Finance: {len(mk.df)} nến ({time.time() - t0:.1f}s)")
    except Exception as e:
        lines.append(f"❌ Yahoo Finance: {type(e).__name__}")
    return lines


def diag_html(lines: list[str], errors: list) -> str:
    out = ["<h3>🔧 Kiểm tra máy chủ</h3>", rich.ul([rich.esc(l) for l in lines]), "<h4>Lỗi gần đây</h4>"]
    if errors:
        out.append(rich.ul([rich.esc(f"{e.get('at', '?')} · {e.get('what', '')} → {e.get('error', '')}"[:300]) for e in errors]))
    else:
        out.append("<p>Không có.</p>")
    out.append(rich.row([rich.button("⚙️ Cài đặt", data="cmd:setting"), rich.button("❓ Hướng dẫn", data="cmd:help")]))
    return "".join(out)


def diag(ctx: Ctx, chat_id: int, owner: int | None = None) -> None:
    say(ctx, chat_id, "Đang kiểm tra, chờ khoảng nửa phút…")
    lines = diag_lines(ctx)
    # Only in the owner's own chat, never in diag_lines: the deploy log that prints those is public.
    if owner:
        lines.append(f"Chủ bot: ID Telegram {owner} ("
                     + ("cố định bằng KRONOS_OWNER_ID)" if ctx.owner else "người đầu tiên gõ /start; muốn cố định thì đặt secret KRONOS_OWNER_ID)"))
    lines.append(heartbeat_line(ctx))
    errors = store.read_errors(ctx.data_dir)[-5:]
    send(ctx, chat_id, diag_html(lines, errors))


def heartbeat_line(ctx: Ctx, now: float | None = None) -> str:
    """Whether the scheduled look at the watches is really happening."""
    now = time.time() if now is None else now
    try:
        beat = ctx.heartbeat() if ctx.heartbeat else None
    except Exception as e:
        return f"Bộ hẹn giờ của /watch: không đọc được ({type(e).__name__})"
    if not beat or not beat.get("t"):
        return "Bộ hẹn giờ của /watch: chưa thấy chạy lần nào"
    ago = max(0.0, now - float(beat["t"]))
    ok = "✅" if ago < 3 * watchlib.TICK else "❌"
    return f"{ok} Bộ hẹn giờ của /watch: lần kiểm tra gần nhất cách đây {ago / 60:.0f} phút (mỗi {watchlib.TICK // 60} phút một lần)"


# ---------------------------------------------------------------- /status: credit and cost

DAYS = 10


def versions_html(rows: list[dict]) -> str:
    """The versions table of /status. rows: [{"name", "version", "updated": dd/mm/yyyy or "", "state"}]."""
    if not rows:
        return ""
    esc = rich.esc
    return ("<h4>Phiên bản</h4>"
            + rich.table([(esc(r["name"]), esc(r["version"]), esc(r.get("updated") or "–")) for r in rows], head=("Thành phần", "Phiên bản", "Cập nhật lần cuối"))
            + rich.ul([f"<b>{esc(r['name'])}:</b> {esc(r['state'])}" for r in rows if r.get("state")]))


def status_html(cost: dict, events: list[dict], modal: dict, now: float, versions: list[dict] | None = None) -> str:
    """events: usage.priced(...) records. modal: what the hosting account itself reports (see modal_app._billing)."""
    money, esc = usage.money, rich.esc
    month = modal.get("month") or {}
    daily = modal.get("daily")                      # {"YYYY-MM-DD": dollars} from Modal, or None when the plan has no report
    credit = usage.MONTHLY_CREDIT
    est_month = usage.month_total(events, now)
    used = month.get("metered", est_month)
    mm, yyyy = time.strftime("%m", time.gmtime(now)), int(time.strftime("%Y", time.gmtime(now)))
    renew = f"01/{int(mm) % 12 + 1:02d}/{yyyy + (mm == '12')}"
    src = "số của Modal" if month else "bot ước tính"
    top = [("Credit miễn phí mỗi tháng", f"<b>{money(credit)}</b>"),
           (f"Đã dùng tháng {mm} ({src})", f"<b>{money(used)}</b>"),
           ("Credit còn lại", f"<b>{money(max(0.0, credit - used))}</b>"),
           ("Phải trả thêm tháng này", f"<b>{money(month['billed'] if month else max(0.0, used - credit))}</b>"),
           ("Credit làm mới", renew)]
    days = usage.by_day(events, DAYS, now)
    if daily is not None and not any(daily.values()) and any(d["usd"] for d in days[1:]):
        daily = None  # a report with nothing in it for days the bot did work on: not a real answer, keep the estimates
    rows, total_n, total_usd = [], 0, 0.0
    for d in days:
        real = daily.get(d["day"]) if daily is not None else None
        usd = d["usd"] if real is None else real
        mark = "" if real is not None else "≈ "
        total_n, total_usd = total_n + d["n"], total_usd + usd
        rows.append((f"{d['day'][8:]}/{d['day'][5:7]}", str(d["n"]), f"{mark}{money(usd)}" if usd or d["n"] else "–"))
    rows.append(("<b>Tổng</b>", f"<b>{total_n}</b>", f"<b>{money(total_usd)}</b>"))
    out = ["<h3>📊 Credit và chi phí</h3>", rich.table(top),
           f"<h4>{DAYS} ngày gần nhất (ngày tính theo giờ UTC)</h4>", rich.table(rows, head=("Ngày", "Số kết quả", "Chi tiêu"))]
    if total_n:
        out.append(f"<p>Trung bình mỗi kết quả trong {DAYS} ngày: <b>{money(total_usd / total_n)}</b></p>")
    notes = [f"Modal tính tiền theo giây máy bật: máy chạy dự báo giá {cost['worker'] * 3600:.3f} $/giờ và còn bật thêm {cost['idle']:.0f} giây "
             "sau mỗi tin nhắn để chờ lệnh tiếp theo. Chi tiêu của một ngày gồm cả các lệnh không ra kết quả (/help, /setting, /status…)."]
    if not month:
        notes.append("Gói Modal hiện tại không cho bot đọc số dư thật" + (f" ({esc(modal['month_error'])})" if modal.get("month_error") else "")
                     + ", nên mọi con số là bot tự ước tính từ thời gian máy chạy và bảng giá công khai của Modal. Số chính xác xem tại "
                     "modal.com → Settings → Usage & Billing. Ước tính không gồm chi phí mỗi lần cập nhật bot.")
    elif daily is None:
        notes.append("Tổng của tháng là số của Modal; chi tiêu từng ngày (≈) là bot ước tính vì gói Modal hiện tại không có báo cáo theo ngày.")
    else:
        notes.append("Số có dấu ≈ là bot ước tính (ngày hôm nay chưa có trong báo cáo của Modal); các số còn lại là của Modal, tính cho cả tài khoản.")
    if any(e.get("guess") for e in events):
        notes.append("Những ngày trước khi bot bắt đầu ghi chi phí được ước tính lại từ các kết quả đã lưu.")
    out.append("".join(f"<blockquote>{n}</blockquote>" for n in notes))
    out.append(versions_html(versions or []))
    out.append(rich.row([rich.button("🔄 Cập nhật", data="cmd:status"), rich.button("⚙️ Cài đặt", data="cmd:setting"),
                         rich.button("❓ Hướng dẫn", data="cmd:help")]))
    return "".join(out)


def status(ctx: Ctx, chat_id: int, edit: int | None = None) -> None:
    """/status: this month's credit and the last ten days, a row per day."""
    if not ctx.cost:
        say(ctx, chat_id, "Máy chủ này không theo dõi chi phí.")
        return
    now = time.time()
    since = now - 86400 * 45
    recorded = store.read_usage(ctx.data_dir, since)
    first = min((e["t0"] for e in recorded if isinstance(e.get("t0"), (int, float))), default=now)
    events = usage.priced(usage.from_results(store.stored_results(ctx.data_dir, since), first) + recorded, ctx.cost, now)
    modal: dict = {}
    if ctx.billing:
        try:
            modal = ctx.billing() or {}
        except Exception as e:
            modal = {"month_error": type(e).__name__}
    rows: list = []
    if ctx.versions:
        try:
            rows = ctx.versions() or []
        except Exception:
            traceback.print_exc()
    send(ctx, chat_id, status_html(ctx.cost, events, modal, now, rows), edit=edit)


# ---------------------------------------------------------------- settings

RESET_WORDS = ("reset", "default", "macdinh", "mặcđịnh", "mặc định", "mac dinh")


def settings_note(ctx: Ctx, s: dict, note: str | None) -> str | None:
    """What was just changed, plus a word when the default paths and candles together are more than one forecast may use."""
    if s["paths"] * s["steps"] > ctx.max_work:
        fits = max(4, ctx.max_work // s["steps"])
        note = ((note + " ") if note else "") + f"Với {s['steps']} nến, bot sẽ tự giảm còn {fits} paths mỗi dự báo."
    return note


def change_settings(ctx: Ctx, state: dict, pairs: list[tuple[str, str]] | None) -> tuple[dict, str]:
    """Apply (name, text) pairs, or reset when pairs is None; store; return the settings in force and what to say."""
    now = cfg.load(state)
    if pairs is None:
        new, said = dict(cfg.DEFAULTS), "Đã đưa mọi thông số về mặc định."
    else:
        new, done = now, []
        for name, text in pairs:
            new, spec = cfg.set_value(new, name, text)
            done.append(f"{spec.label} → {spec.show(new[spec.key])}")
        said = "Đã đổi: " + "; ".join(done) + "."
    if new != now:
        save_state(ctx, {**state, "settings": cfg.changed(new)})
    return new, said


def setting_command(ctx: Ctx, chat_id: int, state: dict, text: str) -> None:
    """/setting · /setting paths 300 · /setting t 0.8 model base · /setting reset"""
    words = [w for w in re.split(r"[\s=:;]+|,(?!\d)", text.strip()) if w][1:]
    s, note = cfg.load(state), None
    try:
        if " ".join(words).lower() in RESET_WORDS:
            s, note = change_settings(ctx, state, None)
        elif len(words) % 2:
            raise cfg.SettingError("Mỗi thông số cần một giá trị đi kèm, ví dụ: /setting paths 300")
        elif words:
            s, note = change_settings(ctx, state, list(zip(words[::2], words[1::2])))
    except cfg.SettingError as e:
        note = f"⚠️ {e}"
    send(ctx, chat_id, cfg.view(s, settings_note(ctx, s, note)), detect=True)


def setting_button(ctx: Ctx, chat_id: int, state: dict, rest: str, mid: int | None) -> None:
    """A button of the /setting message: store the value and redraw that same message."""
    key, _, value = rest.partition(":")
    s, note = cfg.load(state), None
    try:
        s, note = change_settings(ctx, state, None if key == "reset" else [(key, value)])
    except cfg.SettingError as e:
        note = f"⚠️ {e}"
    send(ctx, chat_id, cfg.view(s, settings_note(ctx, s, note)), edit=mid, detect=True)


# ---------------------------------------------------------------- /watch: a forecast each time a candle closes

SHOW_TZ, SHOW_TZ_NAME = 7 * 3600, "giờ VN"  # the watch list shows times in the owner's own time
ALL_WORDS = ("all", "tatca", "tất cả", "tat ca", "hết", "het")


def clock(t: float) -> str:
    return time.strftime("%H:%M %d/%m", time.gmtime(t + SHOW_TZ))


def watch_name(req: Req, short: bool = False) -> str:
    tf = TF_LABEL.get(req.interval, req.interval)
    if short:
        return f"{req.symbol.split(':')[-1] if req.kind == 'yahoo' else req.base} {tf}"
    what = req.symbol if req.kind == "yahoo" else f"{req.base}/{req.quote} {'perp' if req.perp else 'spot'}" + (
        f" · {market.NICE.get(req.exchange, req.exchange)}" if req.exchange else "")
    return f"{what} · {tf}"


def watch_each(ctx: Ctx, rec: dict) -> float | None:
    """Dollars one run of this watch costs: what its runs have cost so far, or a guess before the first one."""
    if rec.get("runs") and rec.get("usd"):
        return rec["usd"] / rec["runs"]
    if not ctx.watch_cost:
        return None
    return usage.one(ctx.watch_cost, float(rec.get("seconds") or 10.0) + usage.OVERHEAD_GUESS, usage.BOOT_GUESS)


def watch_html(ctx: Ctx, recs: list[dict], note: str | None = None, now: float | None = None) -> str:
    now = time.time() if now is None else now
    code = lambda t: f"<code>{rich.esc(t)}</code>"
    out = [f"<p>{rich.esc(note)}</p>" if note else "", "<h3>🔔 Theo dõi tự động</h3>"]
    if not recs:
        out.append(f"<p>Chưa theo dõi mã nào.</p><p>Gõ {code('/watch btc h4')} để bot tự chạy dự báo mỗi khi một nến H4 của BTC đóng, "
                   f"hoặc bấm 🔔 Theo dõi dưới một kết quả.</p>")
    else:
        rows, total, known = [], 0.0, True
        for rec in recs:
            req = Req.from_dict(rec["req"])
            each = watch_each(ctx, rec)
            month = each * float(rec.get("per_month") or 0) if each is not None and rec.get("per_month") else None
            total, known = total + (month or 0.0), known and month is not None
            nxt = "⏸ tạm dừng" if rec.get("paused") else "trong ít phút" if float(rec.get("next") or 0) <= now else clock(rec["next"])
            rows.append((rich.esc(f"{watch_name(req)} · {req.steps} nến" if req.steps else f"{watch_name(req)} · tới {req.horizon}"),
                         rich.esc(nxt), str(int(rec.get("runs") or 0)), "≈ " + usage.money(month) if month is not None else "—"))
        out.append(rich.table(rows, head=("Mã · khung · dự báo", "Lần tới", "Đã chạy", "Mỗi tháng")))
        out.append(f"<p>Giờ ghi theo {SHOW_TZ_NAME}." + (f" Tổng cộng ≈ {usage.money(total)} mỗi tháng (ước tính)." if known and total else "") + "</p>")
        paused = [rec for rec in recs if rec.get("paused")]
        if paused:
            out.append("<blockquote>" + rich.esc("⏸ Mã tạm dừng là mã lỗi nhiều lần liên tiếp. Gõ lại lệnh /watch của mã đó để bật lại.") + "</blockquote>")
        stops = [rich.button("🔕 " + watch_name(Req.from_dict(rec["req"]), short=True), data=f"uwl:{rec['id']}") for rec in recs]
        out += [rich.row(stops[i:i + 3]) for i in range(0, len(stops), 3)]
    out.append(rich.row(([rich.button("🔕 Dừng tất cả", data="uwl:all", style="danger")] if len(recs) > 1 else [])
                        + [rich.button("🔄 Cập nhật", data="uwl:"), rich.button("❓ Hướng dẫn", data="cmd:help")]))
    out.append(f"<footer>Bot kiểm tra {watchlib.TICK // 60} phút một lần, nên kết quả tới trong vài phút sau khi nến đóng. Mỗi lần chạy tốn như một "
               f"lần dự báo. /watch btc h4 — thêm · /unwatch btc h4 — dừng · tối đa {watchlib.MAX_WATCHES} mã · khung nhỏ nhất M15</footer>")
    return "".join(out)


def watch_list(ctx: Ctx, chat_id: int, note: str | None = None, edit: int | None = None) -> None:
    """edit: the id of a watch list to replace (its own buttons were pressed) instead of sending another one."""
    ctx.reload()
    send(ctx, chat_id, watch_html(ctx, watchlib.read_all(ctx.data_dir), note), detect=True, edit=edit)


def _watch_refusal(ctx: Ctx, req: Req) -> str | None:
    """Why this cannot be watched, or None."""
    if req.kind == "csv":
        return "File CSV không theo dõi tự động được: bot không tự lấy được nến mới của file."
    if market.seconds(req.interval) < watchlib.MIN_INTERVAL:
        return f"Khung nhỏ nhất theo dõi được là M15 (bot kiểm tra {watchlib.TICK // 60} phút một lần, và khung nhỏ hơn sẽ rất tốn credit)."
    recs = watchlib.read_all(ctx.data_dir)
    if len(recs) >= watchlib.MAX_WATCHES and watchlib.watch_id(req.to_dict()) not in {r["id"] for r in recs}:
        return f"Đang theo dõi {len(recs)} mã, là mức tối đa. Dừng bớt một mã bằng /watch rồi thêm lại nhé."
    return None


def _watch_save(ctx: Ctx, chat_id: int, req: Req, r: dict) -> None:
    """Store the watch for `req` after the forecast `r` of the same request, and show the list.

    That forecast is not counted among the watch's runs: it was asked for by hand and cost what a chat forecast costs.
    """
    now = time.time()
    fresh = watchlib.new(req.to_dict(), chat_id, ctx.base_url, now)
    old = watchlib.read(ctx.data_dir, fresh["id"]) or {}
    nxt = float(r.get("next_close") or 0)
    rec = {**fresh, **{k: old[k] for k in ("created", "runs", "usd") if k in old},
           "last": r.get("last_t"), "next": nxt if nxt > now else 0.0, "seconds": r.get("seconds"), "per_month": r.get("per_month")}
    watchlib.write(ctx.data_dir, rec)
    ctx.commit()
    when = f"lúc {clock(rec['next'])} ({SHOW_TZ_NAME}), khi nến đang chạy đóng" if rec["next"] else f"trong khoảng {watchlib.TICK // 60} phút tới"
    watch_list(ctx, chat_id, f"✅ {'Đã cập nhật' if old else 'Đã bật'} theo dõi {watch_name(req)}. Lần chạy tự động tới: {when}.")


def watch_add(ctx: Ctx, chat_id: int, state: dict, words: str) -> None:
    """/watch btc h4: forecast now (which also proves the symbol works), then again each time a candle closes."""
    try:
        req = parse(words, cfg.load(state))
    except ParseError as e:
        say(ctx, chat_id, f"⚠️ {e}")
        return
    ctx.reload()
    why = _watch_refusal(ctx, req)
    if why:
        say(ctx, chat_id, f"⚠️ {why}")
        return
    out = run(ctx, chat_id, req, mark=True)
    if out.get("state") != "sent":
        say(ctx, chat_id, "Chưa bật theo dõi, vì lần chạy thử ở trên không ra kết quả.")
        return
    _watch_save(ctx, chat_id, req, out["r"])  # req now holds the reading of the ticker that was found


def watch_from_result(ctx: Ctx, chat_id: int, rid: str) -> None:
    """The 🔔 button under a result: watch what that result shows, without forecasting it once more."""
    prev = load_result(ctx, rid) if rid else None
    if not prev or not isinstance(prev.get("req"), dict):
        say(ctx, chat_id, "Kết quả này đã cũ. Gõ /watch kèm mã và khung nến, ví dụ: /watch btc h4")
        return
    req = Req.from_dict(prev["req"])
    ctx.reload()
    why = _watch_refusal(ctx, req)
    if why:
        say(ctx, chat_id, f"⚠️ {why}")
        return
    _watch_save(ctx, chat_id, req, prev)


def watch_remove(ctx: Ctx, chat_id: int, arg: str, typed: bool = False, edit: int | None = None) -> None:
    """A stop button (arg: a watch id or "all") or /unwatch followed by words (typed). edit: as in watch_list."""
    ctx.reload()
    recs = watchlib.read_all(ctx.data_dir)
    arg = arg.strip()
    if arg.lower() in ALL_WORDS:
        gone = recs
    elif not typed:
        gone = [r for r in recs if r["id"] == arg]
    elif arg.isdigit():
        gone = recs[int(arg) - 1:int(arg)] if int(arg) >= 1 else []
    else:
        try:
            req = parse(arg, {})
        except ParseError as e:
            say(ctx, chat_id, f"⚠️ {e}")
            return
        name = req.symbol.upper() if req.kind == "yahoo" else req.base.upper()
        same = lambda r: (r["req"].get("symbol", "").upper() if r["req"].get("kind") == "yahoo" else r["req"].get("base", "").upper()) == name
        gone = [r for r in recs if same(r) and (not req.interval_given or r["req"].get("interval") == req.interval)]
        if len(gone) > 1:
            watch_list(ctx, chat_id, f"Có {len(gone)} mục khớp với “{arg}”. Bấm nút 🔕 của mục bạn muốn dừng.")
            return
    if not gone:
        watch_list(ctx, chat_id, "Không có mục theo dõi nào khớp." if typed else "Mục này đã dừng từ trước.", edit=edit)
        return
    for r in gone:
        watchlib.remove(ctx.data_dir, r["id"])
    ctx.commit()
    watch_list(ctx, chat_id, "🔕 Đã dừng theo dõi " + ", ".join(watch_name(Req.from_dict(r["req"])) for r in gone) + ".", edit=edit)


def run_watches(ctx: Ctx, ids: list[str]) -> list[tuple[str, str]]:
    """The scheduled part: forecast every due watch among `ids` and note when each is due next. Returns (id, what happened)."""
    t0 = ctx.started or time.time()
    done: list[tuple[str, str]] = []
    try:
        owner = ctx.owner or load_state(ctx).get("owner_id")
        for wid in ids:
            rec = watchlib.read(ctx.data_dir, wid)
            if not rec or rec.get("paused") or float(rec.get("next") or 0) > time.time() + watchlib.EARLY or rec.get("chat_id") != owner:
                done.append((wid, "skipped"))  # removed or handled since the scheduler looked, or left by an earlier owner
                continue
            if any(what != "skipped" for _, what in done):  # the start-up was paid once, by the first watch of this batch
                ctx.started, ctx.boot = time.time(), 0.0
            req = Req.from_dict(rec["req"])
            ctx.base_url = rec.get("base_url") or ctx.base_url
            try:
                out = run(ctx, rec["chat_id"], req, watch={**rec, "id": wid})
            except Exception as e:
                traceback.print_exc()
                out = {"state": "error", "error": f"{type(e).__name__}: {scrub(ctx, str(e))[:200]}"}
            done.append((wid, out["state"]))
            try:
                ctx.reload()
            except Exception:
                traceback.print_exc()
            rec = watchlib.read(ctx.data_dir, wid)
            if not rec:  # stopped while its forecast was being made
                continue
            now, name = time.time(), watch_name(req)
            if out["state"] == "sent":
                r = out["r"]
                nxt = float(r.get("next_close") or 0)
                rec.update(last=r.get("last_t"), next=nxt if nxt > now else now + watchlib.TICK, misses=0, fails=0, seconds=r.get("seconds"),
                           per_month=r.get("per_month") or rec.get("per_month"), runs=int(rec.get("runs") or 0) + 1,
                           usd=float(rec.get("usd") or 0) + float(r.get("cost") or 0))
            elif out["state"] == "same":
                rec["misses"] = int(rec.get("misses") or 0) + 1
                rec["next"] = now + watchlib.retry_after(rec["misses"])
            else:
                rec["fails"] = fails = int(rec.get("fails") or 0) + 1
                rec["next"] = now + watchlib.retry_after(fails)
                if fails >= watchlib.PAUSE_AT:
                    rec["paused"] = str(out.get("error") or "lỗi")[:200]
                    say(ctx, rec["chat_id"], f"⏸ Đã tạm dừng theo dõi {name} sau {fails} lần lỗi liên tiếp.\nLỗi gần nhất: {rec['paused']}\n"
                                             f"Gõ /watch kèm mã và khung nến để bật lại.")
                elif fails == watchlib.WARN_AT:
                    say(ctx, rec["chat_id"], f"⚠️ Theo dõi {name}: {fails} lần liên tiếp chưa chạy được.\nLỗi: {str(out.get('error') or '')[:200]}\n"
                                             f"Bot sẽ thử lại thưa dần và tạm dừng sau {watchlib.PAUSE_AT} lần.")
            watchlib.write(ctx.data_dir, {**rec, "id": wid})
            ctx.commit()
    finally:
        if ctx.cost:
            try:
                store.add_usage(ctx.data_dir, {"t0": t0, "t1": time.time(), "boot": round(ctx.boot, 1), "n": len(ctx.sent), "w": ctx.cost,
                                               "watch": True})
                ctx.commit()
            except Exception:
                traceback.print_exc()
    return done


# ---------------------------------------------------------------- updates

def handle_update(ctx: Ctx, update: dict) -> None:
    """Handle one update, then note what it used (when costs are tracked)."""
    t0 = ctx.started or time.time()
    try:
        _handle(ctx, update)
    finally:
        if ctx.cost:
            try:
                store.add_usage(ctx.data_dir, {"t0": t0, "t1": time.time(), "boot": round(ctx.boot, 1), "n": len(ctx.sent), "w": ctx.cost})
                ctx.commit()
            except Exception:  # a record that cannot be written must not cost the owner their answer
                traceback.print_exc()


def _handle(ctx: Ctx, update: dict) -> None:
    cb = update.get("callback_query")
    msg = update.get("message") or (cb or {}).get("message") or {}
    user = (cb or update.get("message") or {}).get("from") or {}
    chat = msg.get("chat") or {}
    chat_id = chat.get("id")
    if not chat_id or not user.get("id") or chat.get("type") != "private":
        return  # only one-to-one chats; groups and channels are ignored

    try:
        state = load_state(ctx)
    except Exception:
        # Nothing is decided about ownership here. In production only the owner's messages (or a first /start) get
        # this far, so the sender may be told; the error is raised again so the failed call shows up on the server.
        say(ctx, chat_id, "⚠️ Bot chưa đọc được bộ nhớ lưu trữ. Bạn gửi lại lệnh sau ít phút nhé.")
        raise
    owner = ctx.owner or state.get("owner_id")
    text = ((update.get("message") or {}).get("text") or "").strip()
    if not owner:
        if text.startswith("/start"):
            try:
                save_state(ctx, {**state, "owner_id": user["id"]})
            except Exception:
                # Not stored for good: put the file back as it was, or this worker alone would believe in the new owner
                path = ctx.data_dir / "state.json"
                try:
                    store.write_json(path, state) if state else path.unlink(missing_ok=True)
                except Exception:  # the error raised below stays the first one, and the sender is still told
                    traceback.print_exc()
                say(ctx, chat_id, "⚠️ Chưa lưu được chủ bot do lỗi lưu trữ. Bạn gõ /start lại sau ít phút nhé.")
                raise
            send(ctx, chat_id, help_html(cfg.load(state), "✅ Bot đã khóa theo tài khoản của bạn. Từ giờ chỉ bạn ra lệnh được."), detect=True)
        else:
            say(ctx, chat_id, "Gõ /start để bắt đầu.")
        return
    if user["id"] != owner:
        if text.startswith("/start"):
            say(ctx, chat_id, f"Đây là bot riêng, không nhận lệnh từ tài khoản khác.\n(ID Telegram của bạn: {user['id']})")
        return

    try:
        _route(ctx, update, chat_id, text, owner, state)
    except Exception as e:  # never leave the owner without an answer
        traceback.print_exc()
        say(ctx, chat_id, f"❌ Có lỗi ngoài dự kiến: {type(e).__name__}: {scrub(ctx, str(e))[:300]}\nBạn thử lại nhé.")
        note_error(ctx, text[:60] or "tin nhắn không phải chữ", e)


def _forecast_text(ctx: Ctx, chat_id: int, text: str, state: dict) -> None:
    try:
        req = parse(text, cfg.load(state))
    except ParseError as e:
        say(ctx, chat_id, f"⚠️ {e}")
        return
    run(ctx, chat_id, req)


def _route(ctx: Ctx, update: dict, chat_id: int, text: str, owner: int | None = None, state: dict | None = None) -> None:
    state = state or {}
    cb = update.get("callback_query")
    if cb:
        if ctx.answer_callbacks:
            tg(ctx, "answerCallbackQuery", callback_query_id=cb.get("id"))
        kind, _, rest = (cb.get("data") or "").partition(":")
        if kind == "set":
            setting_button(ctx, chat_id, state, rest, (cb.get("message") or {}).get("message_id"))
            return
        if kind == "w":
            watch_from_result(ctx, chat_id, rest)
            return
        if kind == "uw":  # under a result: the result stays, the list comes as a new message
            watch_remove(ctx, chat_id, rest)
            return
        if kind == "uwl":  # the watch list's own buttons: the list is replaced where it stands
            mid = (cb.get("message") or {}).get("message_id")
            watch_remove(ctx, chat_id, rest, edit=mid) if rest else watch_list(ctx, chat_id, edit=mid)
            return
        if kind == "cmd":
            if rest == "watch":
                watch_list(ctx, chat_id)
            elif rest == "setting":
                setting_command(ctx, chat_id, state, "/setting")
            elif rest == "diag":
                diag(ctx, chat_id, owner)
            elif rest == "status":
                status(ctx, chat_id, (cb.get("message") or {}).get("message_id"))
            else:
                send(ctx, chat_id, help_html(cfg.load(state)), detect=True)
            return
        if kind == "ex":  # an example from /help
            _forecast_text(ctx, chat_id, rest, state)
            return
        rid, _, arg = rest.partition(":")
        prev = load_result(ctx, rid) if rid else None
        if not prev or not isinstance(prev.get("req"), dict):
            say(ctx, chat_id, "Kết quả này đã cũ, bạn gõ lại lệnh nhé.")
            return
        req = Req.from_dict(prev["req"])
        if kind == "tf" and arg in INTERVALS:
            req.interval = arg
            if req.horizon:  # a horizon written for the old timeframe rarely fits the new one
                req.horizon, req.steps = None, DEFAULT_STEPS
        elif kind == "p" and arg.isdigit() and 4 <= int(arg) <= MAX_PATHS:
            req.paths, req.paths_given = int(arg), True
        elif kind == "st" and arg.isdigit() and 1 <= int(arg) <= MAX_STEPS:
            req.horizon, req.steps = None, int(arg)
        elif kind != "re":
            say(ctx, chat_id, "Nút này không còn dùng được, bạn gõ lại lệnh nhé.")
            return
        run(ctx, chat_id, req)
        return

    m = update.get("message") or {}
    doc = m.get("document")
    if doc:
        if not (doc.get("file_name") or "").lower().endswith(".csv"):
            say(ctx, chat_id, "Mình chỉ đọc được file .csv (cột time, open, high, low, close, volume).")
            return
        if (doc.get("file_size") or 0) > 5_000_000:
            say(ctx, chat_id, "File lớn quá (tối đa 5 MB).")
            return
        try:
            req = parse("CSVFILE " + (m.get("caption") or ""), cfg.load(state))
        except ParseError as e:
            say(ctx, chat_id, f"⚠️ {e}\nChú thích của file chỉ cần số paths, ví dụ: 300 (bot tự nhận khung nến).")
            return
        req.kind, req.exchange = "csv", None
        info = tg(ctx, "getFile", file_id=doc.get("file_id"))
        try:
            got = requests.get(f"{ctx.api}/file/bot{ctx.token}/{info['file_path']}", timeout=60)
            got.raise_for_status()
            csv_text = got.content.decode("utf-8-sig", "replace")
        except Exception:
            say(ctx, chat_id, "Không tải được file từ Telegram, bạn gửi lại nhé.")
            return
        run(ctx, chat_id, req, csv_text)
        return

    if not text:
        say(ctx, chat_id, "Mình chỉ đọc tin nhắn chữ và file .csv. Gõ /help để xem cách dùng.")
        return
    cmd = text.split()[0].split("@")[0].lower()
    if cmd in ("/start", "/help"):
        send(ctx, chat_id, help_html(cfg.load(state)), detect=True)
    elif cmd == "/diag":
        diag(ctx, chat_id, owner)
    elif cmd in ("/status", "/cost", "/chiphi"):
        status(ctx, chat_id)
    elif cmd in ("/setting", "/settings", "/set", "/caidat"):
        setting_command(ctx, chat_id, state, text)
    elif cmd in ("/watch", "/theodoi"):
        words = text.split(None, 1)[1].strip() if len(text.split(None, 1)) > 1 else ""
        watch_add(ctx, chat_id, state, words) if words else watch_list(ctx, chat_id)
    elif cmd in ("/unwatch", "/botheodoi"):
        words = text.split(None, 1)[1].strip() if len(text.split(None, 1)) > 1 else ""
        watch_remove(ctx, chat_id, words, typed=True) if words else watch_list(ctx, chat_id)
    elif cmd.startswith("/") and cmd not in ("/f", "/forecast"):
        say(ctx, chat_id, "Mình không có lệnh đó. Gõ /help để xem cách dùng.")
    else:
        _forecast_text(ctx, chat_id, text, state)


# ---------------------------------------------------------------- self-test against Telegram

def rich_selftest(ctx: Ctx, chat_id: int, r: dict, img: bytes, interval_s: int) -> list[tuple[str, str]]:
    """Send every kind of message the bot makes to chat_id, silently, and delete each at once: does Telegram accept them?

    Returns (what, "" or Telegram's reason for refusing). Run after a deploy; the rich message format is new and the
    only real judge of it is Telegram's own server. ctx.strict must be True so nothing falls back to plain text.
    """
    s = cfg.load({})
    req = Req.from_dict(r.get("req") or {})
    cases = [
        ("tin nhắn ngắn", lambda: say(ctx, chat_id, "⏳ Kiểm tra tự động sau khi cập nhật bot.\nTin nhắn này tự xoá.", quiet=True)),
        ("hướng dẫn (/help)", lambda: send(ctx, chat_id, help_html(s, "✅ Kiểm tra"), detect=True, quiet=True)),
        ("cài đặt (/setting)", lambda: send(ctx, chat_id, cfg.view(s, "Kiểm tra"), detect=True, quiet=True)),
        ("kiểm tra máy chủ (/diag)", lambda: send(ctx, chat_id, diag_html(["✅ Dòng kiểm tra: 500 paths × 6 nến trong 3.0 giây", "IP ra ngoài: 203.0.113.7"],
                                                                      [{"at": "01/01 00:00 UTC", "what": "ví dụ", "error": "ValueError: ví dụ"}]), quiet=True)),
        ("credit và chi phí (/status)", lambda: send(ctx, chat_id, status_html(
            usage.prices(2, 3072, "ap", 60, 120), usage.priced([{"t0": time.time() - 90, "t1": time.time() - 80, "n": 1}], usage.prices(2, 3072, "ap", 60, 120)),
            {"month_error": "ví dụ"}, time.time(), [{"name": "Bot", "version": "bản 1 · abc1234", "updated": "01/01/2026", "state": "Ví dụ."},
                                                    {"name": "Kronos (mã nguồn)", "version": "abc1234", "updated": "", "state": "Ví dụ."}]), quiet=True)),
        ("kết quả kèm ảnh và nút bấm", lambda: send(ctx, chat_id, render.rich_result(r, "https://example.com/c/selfcheck", interval_s,
                                                                                buttons("selfcheck", req, "https://example.com/c/selfcheck")),
                                                    photo=img, quiet=True)),
        ("danh sách theo dõi (/watch)", lambda: send(ctx, chat_id, watch_html(ctx, [
            {**watchlib.new(req.to_dict(), chat_id, ""), "next": time.time() + 3600, "runs": 3, "usd": 0.006, "per_month": 720.0},
            {**watchlib.new({**req.to_dict(), "interval": "4h"}, chat_id, ""), "paused": "ví dụ", "per_month": 180.0}], "✅ Kiểm tra"),
            detect=True, quiet=True)),
        ("kết quả của theo dõi tự động", lambda: send(ctx, chat_id, render.rich_result(
            r, "https://example.com/c/selfcheck", interval_s, buttons("selfcheck", req, "https://example.com/c/selfcheck", watching=True),
            lead="🔔 Theo dõi tự động: nến H1 vừa đóng."), photo=img, quiet=True)),
    ]
    out = []
    reason = lambda since: ctx.refused[since][1] if len(ctx.refused) > since else "không có câu trả lời"
    for n, (what, do) in enumerate(cases):
        since = len(ctx.refused)
        mid = do().get("message_id")
        out.append((what, "" if mid else reason(since)))
        if mid and n == 0:  # a forecast's status message is edited in place: check that too
            since = len(ctx.refused)
            out.append(("sửa tin nhắn tại chỗ", "" if say(ctx, chat_id, "🧠 Kiểm tra sửa tin nhắn…", edit=mid) else reason(since)))
        if mid:
            tg(ctx, "deleteMessage", chat_id=chat_id, message_id=mid)
    return out
