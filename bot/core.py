"""Handle one Telegram update: understand it, run the forecast, reply with the chart.

Everything platform-specific (how Kronos is run, how files are persisted) comes in through Ctx,
so this module runs the same on Modal and in a local test.
"""
from __future__ import annotations

import io
import json
import math
import os
import secrets
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import requests

from . import market, render, store
from .parse import DEFAULT_STEPS, INTERVALS, MAX_PATHS, MAX_STEPS, MAX_WORK, TF_LABEL, ParseError, Req, parse

LOOKBACK = 512
HELP = """<b>Kronos Forecast</b> — gõ mã để xem dự báo.

<b>Ví dụ</b>
<code>#LTC:Binance H4 500</code> — LTC perp Binance, nến 4h, 500 paths
<code>btc d1</code> — BTC, nến ngày
<code>sol bybit m15 300 tới 3 giờ</code>
<code>eth h4 30 nến base</code> — 30 nến tới, model base
<code>eth/btc okx d1 spot</code>
<code>HOSE:HPG D1</code> · <code>NASDAQ:AAPL H1</code> · <code>FX:EURUSD H4</code> · <code>OANDA:XAUUSD D1</code>

<b>Mặc định</b> (khi bạn không ghi)
• Cặp USDT, hợp đồng perp; thêm <code>spot</code> nếu muốn spot
• Nến H4, dự báo 6 nến tới, 500 paths, model small
• Sàn: Binance → OKX → Bybit, sàn nào lấy được thì dùng

<b>Khung nến:</b> M1 M5 M15 M30 H1 H2 H4 H6 H12 D1 W1
<b>Dự báo bao xa:</b> <code>tới 3 ngày</code>, <code>tới 12 giờ</code>, <code>30 nến</code>
<b>Model:</b> <code>mini</code>, <code>small</code>, <code>base</code>
<b>File CSV:</b> gửi file là bot tự nhận khung nến; chú thích tuỳ chọn, ví dụ <code>300 base</code>

<b>Lưu ý:</b> Kronos chỉ nhìn giá và khối lượng của khoảng 500 nến gần nhất. Thử lại 960 dự báo trên dữ liệu quá khứ của 8 mã, hướng dự báo chỉ đúng khoảng một nửa số lần (ngang tung đồng xu), và giá thật nằm trong dải 10–90% khoảng 6/10 lần chứ không phải 8/10. Vì vậy hãy xem đây là tham khảo, đừng coi hướng là tín hiệu mua bán.
Hướng dự báo có thể đổi khi đổi khung nến, và với mã vừa tăng hoặc giảm mạnh (hay gặp ở D1, W1) model hay đoán giá bật ngược về mức trung bình. Khi mức đó vượt quá biến động thường thấy của mã, bot ghi <b>Dự báo bất thường</b> thay cho hướng.

/help — xem lại hướng dẫn · /diag — kiểm tra máy chủ và kết nối tới các sàn"""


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


def scrub(ctx: Ctx, text: str) -> str:
    """Error text that is safe to log or show: a failed request's message contains its URL, and the URL the bot token."""
    return text.replace(ctx.token, "<token>") if ctx.token else text


def tg(ctx: Ctx, method: str, files: dict | None = None, timeout: float = 60, **params) -> dict:
    if isinstance(params.get("text"), str):
        params["text"] = params["text"][:4000]  # Telegram refuses messages over 4096 characters
    data = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items() if v is not None}
    try:
        r = requests.post(f"{ctx.api}/bot{ctx.token}/{method}", data=data, files=files, timeout=timeout)
        out = r.json()
    except Exception as e:
        print(f"[tg] {method} failed: {type(e).__name__}: {scrub(ctx, str(e))[:300]}", flush=True)
        return {}
    if not out.get("ok"):
        print(f"[tg] {method} -> {out.get('description')}", flush=True)
    return out.get("result") or {}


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


def keyboard(rid: str, req: Req, url: str) -> dict:
    """Buttons under a result. At most four short labels per row, so phones don't cut them off."""
    rows = [[{"text": "📈 Biểu đồ tương tác", "url": url}]]
    if req.kind != "csv":
        tfs = [t for t in ("1h", "4h", "1d", "1w") if t != req.interval][:3]
        rows.append([{"text": "🔁 Lại", "callback_data": f"re:{rid}"}] +
                    [{"text": TF_LABEL[t], "callback_data": f"tf:{rid}:{t}"} for t in tfs])
        rows.append([{"text": f"{n} paths", "callback_data": f"p:{rid}:{n}"} for n in (200, 500, 1000) if n != req.paths][:2] +
                    [{"text": f"{n} nến", "callback_data": f"st:{rid}:{n}"} for n in (6, 12, 30) if n != req.steps][:2])
    return {"inline_keyboard": rows}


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


def run(ctx: Ctx, chat_id: int, req: Req, csv_text: str | None = None) -> None:
    status = tg(ctx, "sendMessage", chat_id=chat_id, text=f"⏳ {describe(req)}\nĐang lấy dữ liệu…")
    mid = status.get("message_id")

    def say(text: str) -> None:
        if mid:
            tg(ctx, "editMessageText", chat_id=chat_id, message_id=mid, text=text)
        else:
            tg(ctx, "sendMessage", chat_id=chat_id, text=text)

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

        say(f"🧠 {mk.label} · {mk.source} · {TF_LABEL.get(req.interval, req.interval)}\n"
            f"Đang chạy Kronos-{req.model}: {req.paths} paths × {steps} nến…")
        df = mk.df
        kp, kv = unit_scale(prices)  # 1, 1 except for prices or volumes too small for Kronos's normalisation
        rows = prices if kp == kv == 1 else prices * np.array([kp, kp, kp, kp, kv])
        t0 = time.time()
        out = ctx.forecast(req.model, rows.tolist(), [render.epoch(t) for t in df["timestamps"]],
                           [render.epoch(t) for t in future], req.paths)
        took = time.time() - t0
        paths = np.asarray(out["paths"], dtype="float64") / kp
        if paths.ndim != 2 or paths.shape[1] != steps or not np.isfinite(paths).all():
            raise RuntimeError("Kronos trả về kết quả không hợp lệ")

        rid = secrets.token_urlsafe(9)
        r = render.summarize(rid, req.to_dict(), mk, future, paths, out.get("seconds", took), out.get("device", ""))
        if r["floored_pct"] > 50:
            raise market.DataError("Kronos cho giá âm ở hơn nửa số đường giá: mã này đã rơi quá sâu trong các nến gần đây, "
                                   "ngoài thang đo mà model dùng được. Bạn thử khung nến nhỏ hơn nhé.")
        r["history"] = out.get("history", len(df))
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

        text = render.caption(r, url, iv) + ("" if url else "\n(Không lưu được kết quả nên lần này không có link và nút bấm.)")
        sent = tg(ctx, "sendPhoto", files={"photo": ("kronos.png", img, "image/png")}, chat_id=chat_id,
                  caption=text, parse_mode="HTML", reply_markup=keyboard(rid, req, url) if url else None)
        ctx.sent.append(r)
        print(f"[run] {describe(req)} -> {rid}: sampling {r['seconds']}s on {r['device']}", flush=True)
        if sent and mid:
            tg(ctx, "deleteMessage", chat_id=chat_id, message_id=mid)
        elif not sent:
            say(f"Đã có kết quả nhưng không gửi được ảnh. Xem tại: {url}" if url else
                "Đã có kết quả nhưng không gửi được ảnh, bạn thử lại nhé.")
        if unsaved:  # after the reply: writing the note commits the storage, which can take long while storage is failing
            note_error(ctx, "lưu kết quả " + describe(req), unsaved)
    except (ParseError, market.DataError) as e:
        say(f"⚠️ {e}")
    except Exception as e:
        traceback.print_exc()
        say(f"❌ Có lỗi khi chạy dự báo: {type(e).__name__}: {scrub(ctx, str(e))[:300]}\nBạn thử lại sau ít phút nhé.")
        note_error(ctx, describe(req), e)
    except BaseException:  # the server is taking this worker away (preemption, time limit): don't leave "Đang chạy…" behind
        if mid:
            tg(ctx, "editMessageText", timeout=8, chat_id=chat_id, message_id=mid,
               text="⚠️ Máy chủ ngắt giữa chừng. Nếu vài phút nữa chưa có kết quả, bạn gửi lại lệnh nhé.")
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


def diag(ctx: Ctx, chat_id: int, owner: int | None = None) -> None:
    tg(ctx, "sendMessage", chat_id=chat_id, text="Đang kiểm tra, chờ khoảng nửa phút…")
    lines = diag_lines(ctx)
    # Only in the owner's own chat, never in diag_lines: the deploy log that prints those is public.
    if owner:
        lines.append(f"Chủ bot: ID Telegram {owner} ("
                     + ("cố định bằng KRONOS_OWNER_ID)" if ctx.owner else "người đầu tiên gõ /start; muốn cố định thì đặt secret KRONOS_OWNER_ID)"))
    errors = store.read_errors(ctx.data_dir)[-5:]
    lines.append("Lỗi gần đây: " + ("không có" if not errors else ""))
    lines += [f"• {e.get('at', '?')} · {e.get('what', '')} → {e.get('error', '')}"[:300] for e in errors]
    tg(ctx, "sendMessage", chat_id=chat_id, text="\n".join(lines))


# ---------------------------------------------------------------- updates

def handle_update(ctx: Ctx, update: dict) -> None:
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
        tg(ctx, "sendMessage", chat_id=chat_id, text="⚠️ Bot chưa đọc được bộ nhớ lưu trữ. Bạn gửi lại lệnh sau ít phút nhé.")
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
                tg(ctx, "sendMessage", chat_id=chat_id, text="⚠️ Chưa lưu được chủ bot do lỗi lưu trữ. Bạn gõ /start lại sau ít phút nhé.")
                raise
            tg(ctx, "sendMessage", chat_id=chat_id, parse_mode="HTML",
               text="✅ Bot đã khóa theo tài khoản của bạn. Từ giờ chỉ bạn ra lệnh được.\n\n" + HELP)
        else:
            tg(ctx, "sendMessage", chat_id=chat_id, text="Gõ /start để bắt đầu.")
        return
    if user["id"] != owner:
        if text.startswith("/start"):
            tg(ctx, "sendMessage", chat_id=chat_id,
               text=f"Đây là bot riêng, không nhận lệnh từ tài khoản khác.\n(ID Telegram của bạn: {user['id']})")
        return

    try:
        _route(ctx, update, chat_id, text, owner)
    except Exception as e:  # never leave the owner without an answer
        traceback.print_exc()
        tg(ctx, "sendMessage", chat_id=chat_id,
           text=f"❌ Có lỗi ngoài dự kiến: {type(e).__name__}: {scrub(ctx, str(e))[:300]}\nBạn thử lại nhé.")
        note_error(ctx, text[:60] or "tin nhắn không phải chữ", e)


def _route(ctx: Ctx, update: dict, chat_id: int, text: str, owner: int | None = None) -> None:
    cb = update.get("callback_query")
    if cb:
        if ctx.answer_callbacks:
            tg(ctx, "answerCallbackQuery", callback_query_id=cb.get("id"))
        kind, _, rest = (cb.get("data") or "").partition(":")
        rid, _, arg = rest.partition(":")
        prev = load_result(ctx, rid) if rid else None
        if not prev or not isinstance(prev.get("req"), dict):
            tg(ctx, "sendMessage", chat_id=chat_id, text="Kết quả này đã cũ, bạn gõ lại lệnh nhé.")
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
            tg(ctx, "sendMessage", chat_id=chat_id, text="Nút này không còn dùng được, bạn gõ lại lệnh nhé.")
            return
        run(ctx, chat_id, req)
        return

    m = update.get("message") or {}
    doc = m.get("document")
    if doc:
        if not (doc.get("file_name") or "").lower().endswith(".csv"):
            tg(ctx, "sendMessage", chat_id=chat_id, text="Mình chỉ đọc được file .csv (cột time, open, high, low, close, volume).")
            return
        if (doc.get("file_size") or 0) > 5_000_000:
            tg(ctx, "sendMessage", chat_id=chat_id, text="File lớn quá (tối đa 5 MB).")
            return
        try:
            req = parse("CSVFILE " + (m.get("caption") or ""))
        except ParseError as e:
            tg(ctx, "sendMessage", chat_id=chat_id, text=f"⚠️ {e}\nChú thích của file chỉ cần số paths, ví dụ: 300 (bot tự nhận khung nến).")
            return
        req.kind = "csv"
        info = tg(ctx, "getFile", file_id=doc.get("file_id"))
        try:
            got = requests.get(f"{ctx.api}/file/bot{ctx.token}/{info['file_path']}", timeout=60)
            got.raise_for_status()
            csv_text = got.content.decode("utf-8-sig", "replace")
        except Exception:
            tg(ctx, "sendMessage", chat_id=chat_id, text="Không tải được file từ Telegram, bạn gửi lại nhé.")
            return
        run(ctx, chat_id, req, csv_text)
        return

    if not text:
        tg(ctx, "sendMessage", chat_id=chat_id, text="Mình chỉ đọc tin nhắn chữ và file .csv. Gõ /help để xem cách dùng.")
        return
    cmd = text.split()[0].split("@")[0].lower()
    if cmd in ("/start", "/help"):
        tg(ctx, "sendMessage", chat_id=chat_id, text=HELP, parse_mode="HTML")
    elif cmd == "/diag":
        diag(ctx, chat_id, owner)
    elif cmd.startswith("/") and cmd not in ("/f", "/forecast"):
        tg(ctx, "sendMessage", chat_id=chat_id, text="Mình không có lệnh đó. Gõ /help để xem cách dùng.")
    else:
        try:
            req = parse(text)
        except ParseError as e:
            tg(ctx, "sendMessage", chat_id=chat_id, text=f"⚠️ {e}")
            return
        run(ctx, chat_id, req)
