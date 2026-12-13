"""Handle one Telegram update: understand it, run the forecast, reply with the chart.

Everything platform-specific (where the GPU runs, how files are persisted) comes in through Ctx,
so this module runs the same on Modal and in a local test.
"""
from __future__ import annotations

import io
import json
import os
import secrets
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import requests

from . import market, page, render
from .util import webhook_secret  # noqa: F401
from .parse import DEFAULT_STEPS, MAX_STEPS, MAX_WORK, TF_LABEL, ParseError, Req, parse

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
• Nến H4, dự báo 6 nến tới, 200 paths, model small
• Sàn: Binance → OKX → Bybit, sàn nào lấy được thì dùng

<b>Khung nến:</b> M1 M5 M15 M30 H1 H2 H4 H6 H12 D1 W1
<b>Dự báo bao xa:</b> <code>tới 3 ngày</code>, <code>tới 12 giờ</code>, <code>30 nến</code>
<b>Model:</b> <code>mini</code>, <code>small</code>, <code>base</code>
<b>File CSV:</b> gửi file kèm chú thích, ví dụ <code>H4 300</code>

/help — xem lại hướng dẫn · /diag — kiểm tra kết nối tới các sàn"""


@dataclass
class Ctx:
    token: str
    data_dir: Path
    base_url: str                                   # public URL of the web endpoint, no trailing slash
    forecast: Callable[..., dict]                   # (model, rows, ts, future_ts, n_paths) -> {"paths": [...], "device": str}
    info: Callable[[], dict] | None = None          # hardware + speed of the machine that runs Kronos (for /diag)
    max_work: int = MAX_WORK                        # largest paths x candles one request may ask for
    compute: str = "gpu"                            # "gpu" or "cpu": only changes what the bot tells the user
    commit: Callable[[], None] = lambda: None       # persist data_dir
    reload: Callable[[], None] = lambda: None       # refresh data_dir before reading
    api: str = "https://api.telegram.org"
    sent: list = field(default_factory=list)        # filled in tests


def tg(ctx: Ctx, method: str, files: dict | None = None, **params) -> dict:
    data = {k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items() if v is not None}
    try:
        r = requests.post(f"{ctx.api}/bot{ctx.token}/{method}", data=data, files=files, timeout=60)
        out = r.json()
    except Exception as e:
        print(f"[tg] {method} failed: {type(e).__name__}: {e}", flush=True)
        return {}
    if not out.get("ok"):
        print(f"[tg] {method} -> {out.get('description')}", flush=True)
    return out.get("result") or {}


# ---------------------------------------------------------------- state

def _state_path(ctx: Ctx) -> Path:
    return ctx.data_dir / "state.json"


def load_state(ctx: Ctx) -> dict:
    ctx.reload()
    try:
        return json.loads(_state_path(ctx).read_text())
    except Exception:
        return {}


def save_state(ctx: Ctx, state: dict) -> None:
    ctx.data_dir.mkdir(parents=True, exist_ok=True)
    _state_path(ctx).write_text(json.dumps(state))
    ctx.commit()


def result_path(ctx: Ctx, rid: str, ext: str) -> Path:
    if not rid.replace("-", "").replace("_", "").isalnum() or len(rid) > 40:
        raise ValueError("bad id")
    return ctx.data_dir / "results" / f"{rid}.{ext}"


def load_result(ctx: Ctx, rid: str) -> dict | None:
    ctx.reload()
    try:
        return json.loads(result_path(ctx, rid, "json").read_text())
    except Exception:
        return None


def load_speed(ctx: Ctx) -> dict:
    """Seconds per path per candle seen on recent runs, per model; used to tell the user how long a run will take."""
    try:
        return json.loads((ctx.data_dir / "speed.json").read_text())
    except Exception:
        return {}


def save_speed(ctx: Ctx, model: str, value: float) -> None:
    try:
        speeds = load_speed(ctx)
        speeds[model] = round(value if model not in speeds else 0.5 * speeds[model] + 0.5 * value, 6)
        (ctx.data_dir / "speed.json").write_text(json.dumps(speeds))
        ctx.commit()
    except Exception as e:  # an estimate is a nicety; never fail a finished forecast over it
        print(f"[speed] not saved: {e}", flush=True)


def _duration(seconds: float) -> str:
    return f"{max(1, round(seconds))} giây" if seconds < 90 else f"{seconds / 60:.0f} phút"


# ---------------------------------------------------------------- forecast

def describe(req: Req) -> str:
    what = req.symbol if req.kind == "yahoo" else "file CSV" if req.kind == "csv" else \
        f"{req.base}/{req.quote} {'perp' if req.perp else 'spot'}" + (f" · {market.NICE.get(req.exchange, req.exchange)}" if req.exchange else "")
    far = f"{req.steps} nến" if req.steps else f"tới {req.horizon}"
    return f"{what} · {TF_LABEL.get(req.interval, req.interval)} · {far} · {req.paths} paths · {req.model}"


def keyboard(rid: str, req: Req, url: str) -> dict:
    rows = [[{"text": "📈 Biểu đồ tương tác", "url": url}]]
    if req.kind != "csv":
        tfs = [t for t in ("1h", "4h", "1d", "1w") if t != req.interval]
        rows.append([{"text": "🔁 Chạy lại", "callback_data": f"re:{rid}"}] +
                    [{"text": TF_LABEL[t], "callback_data": f"tf:{rid}:{t}"} for t in tfs])
        rows.append([{"text": f"{n} paths", "callback_data": f"p:{rid}:{n}"} for n in (200, 500, 1000) if n != req.paths] +
                    [{"text": f"{n} nến", "callback_data": f"st:{rid}:{n}"} for n in (6, 12, 30) if n != req.steps])
    return {"inline_keyboard": rows}


def run(ctx: Ctx, chat_id: int, req: Req, csv_text: str | None = None) -> None:
    status = tg(ctx, "sendMessage", chat_id=chat_id, text=f"⏳ {describe(req)}\nĐang lấy dữ liệu…")
    mid = status.get("message_id")

    def say(text: str) -> None:
        if mid:
            tg(ctx, "editMessageText", chat_id=chat_id, message_id=mid, text=text)
        else:
            tg(ctx, "sendMessage", chat_id=chat_id, text=text)

    try:
        iv = market.seconds(req.interval)
        if req.kind == "csv":
            try:
                mk = market.Market(market.load_csv(io.StringIO(csv_text), LOOKBACK), "file CSV", "UTC", False, "CSV")
            except SystemExit as e:
                raise market.DataError(str(e))
            if len(mk.df) < 64:
                raise market.DataError(f"File chỉ có {len(mk.df)} nến; Kronos cần ít nhất 64.")
        elif req.kind == "yahoo":
            mk = market.load_yahoo(req.symbol, req.interval, LOOKBACK)
        else:
            mk = market.load_crypto(req.base, req.quote, req.perp, req.exchange, req.interval, LOOKBACK)

        hz = market.seconds(req.horizon) if req.horizon else None
        if hz is not None and hz < iv:
            raise ParseError(f"Khoảng dự báo ({req.horizon}) ngắn hơn một nến {TF_LABEL.get(req.interval, req.interval)}.")
        future = market.future_index(mk.df["timestamps"], iv, mk.always_open, steps=req.steps, hz=hz)
        steps = len(future)
        if steps > MAX_STEPS:
            raise ParseError(f"Như vậy là {steps} nến, vượt giới hạn {MAX_STEPS}. Hãy chọn khung nến lớn hơn hoặc dự báo ngắn hơn.")
        if steps * req.paths > ctx.max_work:
            why = " khi bot chạy bằng CPU" if ctx.compute == "cpu" else ""
            raise ParseError(f"{req.paths} paths × {steps} nến là quá nặng{why} (giới hạn {ctx.max_work:,} path-nến). "
                             f"Giảm còn khoảng {max(4, ctx.max_work // steps)} paths hoặc dự báo ít nến hơn.")

        speed = load_speed(ctx).get(req.model)
        eta = f"Ước tính khoảng {_duration(speed * req.paths * steps)} tính toán. " if speed else ""
        say(f"🧠 {mk.label} · {mk.source} · {TF_LABEL.get(req.interval, req.interval)}\n"
            f"Đang chạy Kronos-{req.model}: {req.paths} paths × {steps} nến…\n"
            f"{eta}Nếu bot vừa nghỉ, máy cần thêm khoảng nửa phút để khởi động.")
        df = mk.df
        t0 = time.time()
        out = ctx.forecast(req.model, df[["open", "high", "low", "close", "volume"]].values.tolist(),
                           [render.epoch(t) for t in df["timestamps"]], [render.epoch(t) for t in future], req.paths)
        took = time.time() - t0

        rid = secrets.token_urlsafe(9)
        r = render.summarize(rid, req.to_dict(), mk, future, out["paths"], out.get("seconds", took), out.get("device", ""))
        r["wall_seconds"] = round(took, 1)
        img = render.png(r, iv)
        result_path(ctx, rid, "json").parent.mkdir(parents=True, exist_ok=True)
        result_path(ctx, rid, "json").write_text(json.dumps(r))
        result_path(ctx, rid, "png").write_bytes(img)
        ctx.commit()

        url = f"{ctx.base_url}/c/{rid}"
        sent = tg(ctx, "sendPhoto", files={"photo": ("kronos.png", img, "image/png")}, chat_id=chat_id,
                  caption=render.caption(r, url, iv), parse_mode="HTML", reply_markup=keyboard(rid, req, url))
        ctx.sent.append(r)
        print(f"[run] {describe(req)} -> {rid}: compute {r['seconds']}s, total {took:.1f}s on {r['device']}", flush=True)
        save_speed(ctx, req.model, r["seconds"] / max(1, req.paths * steps))
        if sent and mid:
            tg(ctx, "deleteMessage", chat_id=chat_id, message_id=mid)
        elif not sent:
            say(f"Đã có kết quả nhưng không gửi được ảnh. Xem tại: {url}")
    except (ParseError, market.DataError) as e:
        say(f"⚠️ {e}")
    except Exception as e:
        traceback.print_exc()
        say(f"❌ Có lỗi khi chạy dự báo: {type(e).__name__}: {str(e)[:300]}\nBạn thử lại sau ít phút nhé.")


# ---------------------------------------------------------------- diagnostics

def diag(ctx: Ctx, chat_id: int) -> None:
    tg(ctx, "sendMessage", chat_id=chat_id, text="Đang kiểm tra, chờ khoảng một phút…")
    lines = [f"Khu vực máy chủ lấy dữ liệu: {os.environ.get('MODAL_REGION', 'không rõ')}"]
    if ctx.info:
        try:
            i = ctx.info()
            sps = i["s_per_path_step"]
            lines.append(f"Máy chạy Kronos: {i['device']}" + ("" if i.get("cuda") else f" · {i.get('cpu', '')}"))
            lines.append(f"Tốc độ: {sps * 1000:.1f} ms mỗi path-nến → 200 paths × 6 nến ≈ {_duration(sps * 1200)}, "
                         f"500 × 6 ≈ {_duration(sps * 3000)}")
            lines.append(f"torch {i.get('torch')} · {i.get('threads')} luồng / {i.get('host_cores')} lõi máy chủ · {i.get('cpu_flags') or 'không có avx512'}")
        except Exception as e:
            lines.append(f"❌ Máy chạy Kronos: {type(e).__name__}: {str(e)[:200]}")
    lines.append(f"Chế độ: {'GPU' if ctx.compute == 'gpu' else 'CPU (chưa bật GPU)'} · giới hạn {ctx.max_work:,} path-nến mỗi lần")
    try:
        ip = requests.get("https://ipinfo.io/json", timeout=10).json()
        lines.append(f"IP ra ngoài: {ip.get('country', '?')} · {ip.get('city', '?')} · {ip.get('org', '?')}")
    except Exception:
        pass
    for ex_id, sym in (("binance", "BTC/USDT:USDT"), ("binance", "BTC/USDT"), ("okx", "BTC/USDT:USDT"), ("bybit", "BTC/USDT:USDT")):
        name = f"{market.NICE[ex_id]} {'perp' if ':' in sym else 'spot'}"
        try:
            df = market.fetch(market._exchange(ex_id), sym, "4h", 70)
            lines.append(f"✅ {name}: {len(df)} nến")
        except BaseException as e:
            lines.append(f"❌ {name}: {type(e).__name__}")
    try:
        mk = market.load_yahoo("NASDAQ:AAPL", "1d", 70)
        lines.append(f"✅ Yahoo Finance: {len(mk.df)} nến")
    except BaseException as e:
        lines.append(f"❌ Yahoo Finance: {type(e).__name__}")
    tg(ctx, "sendMessage", chat_id=chat_id, text="\n".join(lines))


# ---------------------------------------------------------------- updates

def handle_update(ctx: Ctx, update: dict) -> None:
    cb = update.get("callback_query")
    msg = update.get("message") or (cb or {}).get("message") or {}
    user = (cb or update.get("message") or {}).get("from") or {}
    chat_id = (msg.get("chat") or {}).get("id")
    if not chat_id or not user.get("id") or (msg.get("chat") or {}).get("type") != "private":
        return

    state = load_state(ctx)
    text = (update.get("message") or {}).get("text", "").strip()
    if not state.get("owner_id"):
        if text.startswith("/start"):
            save_state(ctx, {**state, "owner_id": user["id"]})
            tg(ctx, "sendMessage", chat_id=chat_id, parse_mode="HTML",
               text="✅ Bot đã khóa theo tài khoản của bạn. Từ giờ chỉ bạn ra lệnh được.\n\n" + HELP)
        else:
            tg(ctx, "sendMessage", chat_id=chat_id, text="Gõ /start để bắt đầu.")
        return
    if user["id"] != state["owner_id"]:
        if text.startswith("/start"):
            tg(ctx, "sendMessage", chat_id=chat_id, text="Đây là bot riêng, không nhận lệnh từ tài khoản khác.")
        return

    if cb:
        tg(ctx, "answerCallbackQuery", callback_query_id=cb["id"])
        kind, _, rest = (cb.get("data") or "").partition(":")
        rid, _, arg = rest.partition(":")
        prev = load_result(ctx, rid) if rid else None
        if not prev:
            tg(ctx, "sendMessage", chat_id=chat_id, text="Kết quả này đã cũ, bạn gõ lại lệnh nhé.")
            return
        req = Req.from_dict(prev["req"])
        if kind == "tf":
            req.interval = arg
            if req.horizon:  # a horizon written for the old timeframe rarely fits the new one
                req.horizon, req.steps = None, DEFAULT_STEPS
        elif kind == "p":
            req.paths = int(arg)
        elif kind == "st":
            req.horizon, req.steps = None, int(arg)
        run(ctx, chat_id, req)
        return

    m = update["message"]
    doc = m.get("document")
    if doc:
        if not (doc.get("file_name") or "").lower().endswith(".csv"):
            tg(ctx, "sendMessage", chat_id=chat_id, text="Mình chỉ đọc được file .csv (cột time, open, high, low, close, volume).")
            return
        if doc.get("file_size", 0) > 5_000_000:
            tg(ctx, "sendMessage", chat_id=chat_id, text="File lớn quá (tối đa 5 MB).")
            return
        try:
            req = parse("CSVFILE " + (m.get("caption") or ""))
        except ParseError as e:
            tg(ctx, "sendMessage", chat_id=chat_id, text=f"⚠️ {e}\nGhi khung nến của file trong chú thích, ví dụ: H4 300")
            return
        req.kind = "csv"
        info = tg(ctx, "getFile", file_id=doc["file_id"])
        try:
            csv_text = requests.get(f"{ctx.api}/file/bot{ctx.token}/{info['file_path']}", timeout=60).content.decode("utf-8-sig", "replace")
        except Exception:
            tg(ctx, "sendMessage", chat_id=chat_id, text="Không tải được file từ Telegram, bạn gửi lại nhé.")
            return
        run(ctx, chat_id, req, csv_text)
        return

    if not text:
        return
    cmd = text.split()[0].split("@")[0].lower()
    if cmd in ("/start", "/help"):
        tg(ctx, "sendMessage", chat_id=chat_id, text=HELP, parse_mode="HTML")
    elif cmd == "/diag":
        diag(ctx, chat_id)
    elif cmd.startswith("/") and cmd not in ("/f", "/forecast"):
        tg(ctx, "sendMessage", chat_id=chat_id, text="Mình không có lệnh đó. Gõ /help để xem cách dùng.")
    else:
        try:
            req = parse(text)
        except ParseError as e:
            tg(ctx, "sendMessage", chat_id=chat_id, text=f"⚠️ {e}")
            return
        run(ctx, chat_id, req)
