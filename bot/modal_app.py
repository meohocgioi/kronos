"""Kronos Forecast Telegram bot on Modal.

The pieces all scale to zero (nothing runs, and nothing is billed, while the bot is idle):
  web       - receives Telegram's webhook calls and serves the shareable chart pages. Light image; answers at once.
  process   - handles one update end to end: fetches candles, samples the paths with Kronos, draws the chart, replies.
              Pinned to a region so exchanges that block US servers can be reached.
  tick      - every five minutes, a few seconds in the light image: which watches (/watch) have a candle closing now?
  watch_run - started by tick only when some are due: forecasts them and sends the results, then shuts down at once.

There is no GPU. The prefix-cached sampler (bot/fast.py) produces the reference sampler's paths in two to three seconds
on two CPU cores, so the bot needs neither a GPU nor a payment method on the Modal account.

Deploy:  modal deploy -m bot.modal_app      (done automatically by .github/workflows/deploy-bot.yml)
"""
# No "from __future__ import annotations" here: FastAPI must see the real Request type on the route functions.
import json
import os
import threading
import time
import traceback
from pathlib import Path

import modal

from bot import versions

APP_NAME = "kronos-bot"
REGION = os.environ.get("KRONOS_REGION", "ap")  # where candles are fetched from: "ap", "eu", or a narrower Modal region
CORES = 2                                       # physical CPU cores for the worker
MEMORY = 3072                                   # MiB for the worker
IDLE, WEB_IDLE = 60, 120                        # seconds a worker / the web endpoint stays up after its last request
WATCH_IDLE = 2                                  # the same for the scheduler and the watch worker: nothing follows their work
DATA = Path("/data")

app = modal.App(APP_NAME)
secret = modal.Secret.from_name("kronos-bot")  # holds TELEGRAM_TOKEN (and OWNER_ID, if the owner is forced)
vol = modal.Volume.from_name("kronos-bot-data", create_if_missing=True)
seen = modal.Dict.from_name("kronos-bot-seen-updates", create_if_missing=True)  # Telegram update ids already taken

web_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(*versions.WEB)
    .add_local_python_source("bot")
)


def _download_weights() -> None:
    import sys
    sys.path.insert(0, "/opt/Kronos")
    from model import Kronos, KronosTokenizer
    for name in ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-small", "NeoQuasar/Kronos-base"):
        Kronos.from_pretrained(name)
    for name in ("NeoQuasar/Kronos-Tokenizer-2k", "NeoQuasar/Kronos-Tokenizer-base"):
        KronosTokenizer.from_pretrained(name)


worker_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install(versions.TORCH, index_url=versions.TORCH_INDEX)
    .pip_install(*versions.NUMERICS, *versions.WORKER_EXTRAS)
    # Model code pinned to the commit bot/fast.py was verified against (see bot/versions.py)
    .run_commands(f"git clone {versions.KRONOS_REPO} /opt/Kronos && git -C /opt/Kronos checkout -q {versions.KRONOS_COMMIT}")
    .env({"HF_HOME": "/opt/hf", "KRONOS_CODE_DIR": "/opt/Kronos"})
    .run_function(_download_weights)  # weights are baked into the image, so a cold start downloads nothing
    .env({"HF_HUB_OFFLINE": "1", "KRONOS_THREADS": str(CORES)})
    .add_local_python_source("bot")
)


def _forecast(model: str, rows: list, ts: list, future_ts: list, n_paths: int, T: float = 1.0, top_p: float = 0.9,
              top_k: int = 0) -> dict:
    from bot import engine
    t0 = time.time()
    paths = engine.sample_paths(model, rows, ts, future_ts, n_paths, T=T, top_p=top_p, top_k=top_k)
    return {"paths": paths, "seconds": time.time() - t0, "device": engine.device_name(),
            "history": engine.history_used(model, len(rows), len(future_ts))}


def _warm(model: str) -> None:
    """Start loading torch and the model in the background, so it is ready by the time the candles have arrived."""
    def load() -> None:
        from bot import engine
        engine.predictor(model)
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot  # noqa: F401  (the chart is drawn right after sampling; have it imported by then)
    threading.Thread(target=load, daemon=True).start()


def _describe() -> dict:
    from bot import engine
    return engine.describe()


def _forced_owner():
    owner = os.environ.get("OWNER_ID", "").strip()
    return int(owner) if owner.isdigit() else None


def _billing() -> dict:
    """What Modal itself reports for the workspace: this month's cost and, where the plan has it, cost per day.

    {"month": {"metered", "billed", "adjustments"}, "daily": {"YYYY-MM-DD": dollars}} with "month_error" / "daily_error"
    in place of whatever the account may not read. Daily figures cover the whole workspace, as the free credit does.
    """
    from datetime import datetime, timedelta, timezone

    out: dict = {}
    try:
        billing = modal.Workspace.from_context().billing
        s = billing.summary()
        out["month"] = {"metered": float(s.metered_cost), "billed": float(s.billed_cost),
                        "adjustments": {k: float(v) for k, v in s.adjustments.items()}}
    except Exception as e:
        out["month_error"] = f"{type(e).__name__}: {str(e)[:160]}"
        return out
    try:
        today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
        daily: dict = {}
        for item in billing.report(start=today - timedelta(days=10), end=today, resolution="d"):  # whole days only: not today
            day = item.interval_start.strftime("%Y-%m-%d")
            daily[day] = daily.get(day, 0.0) + float(item.cost)
        out["daily"] = {(today - timedelta(days=i)).strftime("%Y-%m-%d"): daily.get((today - timedelta(days=i)).strftime("%Y-%m-%d"), 0.0)
                        for i in range(1, 11)}
    except Exception as e:
        out["daily_error"] = f"{type(e).__name__}: {str(e)[:160]}"
    return out


def _versions() -> list:
    from bot import upstream
    return upstream.rows()


def _heartbeat():
    return seen.get("tick")


_fresh = [True]  # the first update a container handles also paid for the container's start-up


@app.function(image=worker_image, secrets=[secret], volumes={str(DATA): vol}, region=REGION, cpu=CORES, memory=MEMORY,
              timeout=900, max_containers=3, scaledown_window=IDLE)
def process(update: dict, base_url: str, received: float = 0.0) -> None:
    """received: when the web endpoint got the update (epoch seconds); the wait since then, on a new container, is its start-up."""
    from bot import core, usage
    started = time.time()
    boot = min(120.0, max(0.0, started - received)) if received and _fresh[0] else 0.0
    _fresh[0] = False
    ctx = core.Ctx(token=os.environ["TELEGRAM_TOKEN"].strip(), data_dir=DATA, base_url=base_url.rstrip("/"), forecast=_forecast,
                   info=_describe, warm=_warm, commit=vol.commit, reload=vol.reload, owner=_forced_owner(),
                   answer_callbacks=False,  # the web endpoint answers button presses in its webhook reply
                   cost=usage.prices(CORES, MEMORY, REGION, IDLE, WEB_IDLE), started=started, boot=boot, billing=_billing,
                   versions=_versions, watch_cost=usage.prices(CORES, MEMORY, REGION, WATCH_IDLE, 0), heartbeat=_heartbeat)
    core.handle_update(ctx, update)


@app.function(image=worker_image, secrets=[secret], volumes={str(DATA): vol}, region=REGION, cpu=CORES, memory=MEMORY,
              timeout=1800, max_containers=1, scaledown_window=WATCH_IDLE)
def watch_run(ids: list, spawned: float = 0.0) -> list:
    """Forecast the watches the scheduler found due. One container takes the whole batch, so its start-up is paid once."""
    from bot import core, usage
    started = time.time()
    boot = min(120.0, max(0.0, started - spawned)) if spawned and _fresh[0] else 0.0
    _fresh[0] = False
    try:
        base_url = web.get_web_url().rstrip("/")  # only for a watch stored without its link (none should be)
    except Exception:
        base_url = ""
    ctx = core.Ctx(token=os.environ["TELEGRAM_TOKEN"].strip(), data_dir=DATA, base_url=base_url, forecast=_forecast, info=_describe,
                   warm=_warm, commit=vol.commit, reload=vol.reload, owner=_forced_owner(),
                   cost=usage.prices(CORES, MEMORY, REGION, WATCH_IDLE, 0), started=started, boot=boot)
    out = core.run_watches(ctx, ids)
    print(f"[watch] {out}", flush=True)
    return out


def _look(scheduled: bool) -> dict:
    """Which watches are due? On the schedule: start the worker for them and leave a heartbeat for /diag."""
    from bot import watch

    vol.reload()
    now = time.time()
    recs = watch.read_all(DATA)
    ids = [r["id"] for r in watch.due(recs, now)]
    if scheduled:
        try:
            seen.put("tick", {"t": now, "commit": os.environ.get("BOT_COMMIT", ""), "watches": len(recs), "due": len(ids)})
        except Exception:
            traceback.print_exc()  # the heartbeat is only information; the watches matter
        if ids:
            watch_run.spawn(ids, now)
    return {"watches": len(recs), "due": len(ids)}


@app.function(image=web_image, secrets=[secret], volumes={str(DATA): vol}, schedule=modal.Cron("*/5 * * * *"), timeout=120,
              max_containers=1, scaledown_window=WATCH_IDLE)
def tick() -> None:
    """Runs by itself every five minutes once the app is deployed (bot/watch.py's TICK says the same)."""
    _look(True)


@app.function(image=web_image, volumes={str(DATA): vol}, timeout=120)
def watch_look() -> dict:
    """What tick does, without starting anything: for the check after a deploy."""
    return _look(False)


@app.local_entrypoint()
def check_watch() -> None:
    """`modal run -m bot.modal_app::check_watch`, after a deploy: the scheduler's look works, and the deployed schedule fires.

    The second part waits for a heartbeat written by this very version (up to one interval plus a margin).
    """
    out = watch_look.remote()
    print(f"The scheduler's look at the watches works: {out['watches']} stored, {out['due']} due now.")
    want, deadline = os.environ.get("GITHUB_SHA", ""), time.time() + 450
    while True:
        beat = seen.get("tick") or {}
        if beat.get("t") and (beat.get("commit") == want if want else time.time() - beat["t"] < 330):
            print(f"The schedule fires: last look {time.time() - beat['t']:.0f}s ago, by this version.")
            return
        if time.time() > deadline:
            raise SystemExit("The scheduled look at the watches did not run within 7 minutes of the deploy. /watch would never fire.")
        time.sleep(15)


@app.function(image=worker_image, region=REGION, cpu=CORES, memory=3072, timeout=900)
def smoke() -> dict:
    """The worker checks itself in its real environment, without Telegram: sampler vs reference, exchanges, one forecast."""
    from bot import core, engine, market, render

    ctx = core.Ctx(token="", data_dir=Path("/tmp/smoke"), base_url="", forecast=_forecast, info=_describe)
    lines = core.diag_lines(ctx)
    out = {"lines": lines, "ok": any(l.startswith("✅ So với Kronos gốc") for l in lines)}
    try:  # one complete forecast, as a message would trigger it
        t0 = time.time()
        mk = market.load_crypto("BTC", "USDT", True, None, "4h", core.LOOKBACK)
        t1 = time.time()
        future = market.future_index(mk.df["timestamps"], 4 * 3600, True, steps=6)
        f = _forecast("small", mk.df[["open", "high", "low", "close", "volume"]].values.tolist(),
                      [render.epoch(t) for t in mk.df["timestamps"]], [render.epoch(t) for t in future], 500)
        r = render.summarize("smoke", {"interval": "4h", "model": "small"}, mk, future, f["paths"], f["seconds"], f["device"])
        t2 = time.time()
        img = render.png(r, 4 * 3600)
        lines.append(f"Dự báo thử BTC H4 từ {mk.source}: lấy dữ liệu {t1 - t0:.1f}s, Kronos {f['seconds']:.1f}s, vẽ ảnh {time.time() - t2:.1f}s "
                     f"({len(img) // 1024} KB) → median {(r['p50'][-1] / r['last'] - 1) * 100:+.2f}%, {r['up_pct']:.0f}% paths tăng")
    except Exception as e:
        lines.append(f"❌ Dự báo thử BTC H4: {type(e).__name__}: {str(e)[:300]}")
    lines.append(f"Models: " + ", ".join(f"{k} (ngữ cảnh {v[2]})" for k, v in engine.MODELS.items()))
    return out


@app.local_entrypoint()
def check() -> None:
    """`modal run -m bot.modal_app::check`: run the smoke test on Modal and fail if the sampler check fails."""
    out = smoke.remote()
    print("\n".join(out["lines"]))
    if not out["ok"]:
        raise SystemExit("The fast sampler does not match the Kronos reference on the worker. Not deploying.")


@app.function(image=worker_image, volumes={str(DATA): vol}, region=REGION, cpu=CORES, memory=3072, timeout=600)
def smoke_page() -> str:
    """Store one result on the volume exactly as a real forecast does (synthetic candles, no network). Returns its id."""
    import secrets

    import pandas as pd

    from bot import engine, market, render, store

    vol.reload()
    for old in (DATA / "results").glob("selfcheck-*"):  # left over from earlier deploys
        old.unlink()
    rows, ts, fut = engine._synthetic()
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])
    df["timestamps"] = pd.to_datetime(ts, unit="s")
    mk = market.Market(df, "kiểm tra tự động sau khi triển khai", "UTC", True, "Dữ liệu giả lập")
    future = market.future_index(df["timestamps"], 3600, True, steps=6)
    f = _forecast("small", rows, ts, fut(6), 100)
    rid = "selfcheck-" + secrets.token_hex(4)
    r = render.summarize(rid, {"interval": "1h", "model": "small"}, mk, future, f["paths"], f["seconds"], f["device"])
    r["history"] = f["history"]
    store.write_json(store.result_path(DATA, rid, "json"), r)
    store.write_bytes(store.result_path(DATA, rid, "png"), render.png(r, 3600))
    vol.commit()
    return rid


@app.local_entrypoint()
def check_page() -> None:
    """`modal run -m bot.modal_app::check_page`, after a deploy: the deployed web endpoint must serve a result a worker just stored."""
    import urllib.request

    url = modal.Function.from_name(APP_NAME, "web").get_web_url().rstrip("/")
    rid = smoke_page.remote()
    for path, kind in ((f"/c/{rid}", "text/html"), (f"/c/{rid}.png", "image/png")):
        with urllib.request.urlopen(url + path, timeout=120) as r:
            body, got = r.read(), r.headers.get("content-type", "")
        if kind not in got or len(body) < 1000:
            raise SystemExit(f"{path}: expected {kind}, got {got!r} with {len(body)} bytes")
    print("A result stored by a worker is served by the web endpoint (page and image).")


@app.function(image=worker_image, secrets=[secret], volumes={str(DATA): vol}, region=REGION, cpu=CORES, memory=3072, timeout=600)
def rich_selftest() -> list:
    """Send each kind of message the bot makes to the owner, silently, and delete it at once. Returns [what, refusal or ""].

    Telegram's server is the only judge of the rich message format, so this runs after every deploy.
    Nothing that identifies the owner is returned: the deploy log that prints the result is public.
    """
    import pandas as pd

    from bot import core, engine, market, render, store

    vol.reload()
    owner = _forced_owner() or store.read_state(DATA).get("owner_id")
    if not owner:
        return [["chưa có chủ bot nên chưa kiểm tra được với Telegram", "skipped"]]
    rows, ts, fut = engine._synthetic()
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"])
    df["timestamps"] = pd.to_datetime(ts, unit="s")
    mk = market.Market(df, "kiểm tra tự động", "UTC", True, "Dữ liệu giả lập")
    future = market.future_index(df["timestamps"], 3600, True, steps=6)
    f = _forecast("small", rows, ts, fut(6), 50)
    r = render.summarize("selfcheck", core.Req(base="TEST", interval="1h", steps=6, paths=50).to_dict(), mk, future,
                         f["paths"], f["seconds"], f["device"])
    r["history"] = f["history"]
    ctx = core.Ctx(token=os.environ["TELEGRAM_TOKEN"].strip(), data_dir=DATA, base_url="", forecast=_forecast, strict=True)
    return [[what, core.scrub(ctx, why).replace(str(owner), "<id>")] for what, why in core.rich_selftest(ctx, owner, r, render.png(r, 3600), 3600)]


@app.local_entrypoint()
def check_rich() -> None:
    """`modal run -m bot.modal_app::check_rich`, after a deploy: Telegram must accept every kind of rich message the bot sends."""
    out = rich_selftest.remote()
    for what, why in out:
        print(f"{'⏭' if why == 'skipped' else '❌' if why else '✅'} {what}" + (f": {why}" if why and why != "skipped" else ""))
    if any(why and why != "skipped" for _, why in out):
        raise SystemExit("Telegram refused a rich message. The bot still answers (it falls back to plain messages), but this must be fixed.")


@app.function(image=worker_image, region=REGION, timeout=120)
def billing_access() -> dict:
    """Which of Modal's billing figures a worker may read. Words only, never amounts: the deploy log is public."""
    b = _billing()
    return {"this month's total": b.get("month_error") or "available", "cost per day": b.get("daily_error") or ("available" if "daily" in b else "not tried")}


@app.local_entrypoint()
def check_billing() -> None:
    """`modal run -m bot.modal_app::check_billing`: say what /status can show from Modal itself (the rest is estimated)."""
    here = _billing()
    there = billing_access.remote()
    print("With the deploy token: this month's total " + (here.get("month_error") or "available")
          + "; cost per day " + (here.get("daily_error") or ("available" if "daily" in here else "not tried")))
    print("Inside a worker: " + "; ".join(f"{k} {v}" for k, v in there.items()))


@app.function(image=web_image, secrets=[secret], volumes={str(DATA): vol}, timeout=120)
def owner_admin(reset: bool = False) -> str:
    """Whether the bot has an owner; with reset=True, forget the stored owner so the next /start claims the bot.

    Returns a word, never the owner's id: the deploy log that prints it is public.
    """
    from bot import store

    vol.reload()
    path = DATA / "state.json"
    if reset and path.exists():
        try:
            state = store.read_state(DATA)
            state.pop("owner_id", None)
            store.write_json(path, state)
        except Exception:  # a damaged file: nothing in it to keep
            path.unlink()
        vol.commit()
    if _forced_owner():
        return "fixed"
    return "claimed" if store.read_state(DATA).get("owner_id") else "unclaimed"


OWNER_WORDS = {"fixed": "The owner is fixed by KRONOS_OWNER_ID.",
               "claimed": "The bot has an owner (the first account that sent /start).",
               "unclaimed": "Nobody owns the bot yet: the first account to send it /start becomes the owner."}


@app.local_entrypoint()
def owner_status() -> None:
    """`modal run -m bot.modal_app::owner_status`: say whether anybody has claimed the bot (not who)."""
    print(OWNER_WORDS[owner_admin.remote()])


@app.local_entrypoint()
def reset_owner() -> None:
    """`modal run -m bot.modal_app::reset_owner`: forget the stored owner. A fixed KRONOS_OWNER_ID still applies."""
    print("Stored owner removed. " + OWNER_WORDS[owner_admin.remote(reset=True)])


def web_app():
    """The web endpoint as a FastAPI app. A plain function, apart from Modal's wrapper below, so that tests can build it."""
    from fastapi import FastAPI, HTTPException, Request, Response
    from fastapi.concurrency import run_in_threadpool
    from fastapi.responses import HTMLResponse, PlainTextResponse

    from bot import rich, store
    from bot.util import webhook_secret

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    expected = webhook_secret(os.environ["TELEGRAM_TOKEN"].strip())
    lock = threading.Lock()  # Volume.reload() must not run while another request has a file open
    known = {"owner": _forced_owner(), "read": 0.0}

    def owner():
        """The owner's Telegram id, or None while nobody has claimed the bot.

        A stored owner is trusted for 30 seconds, then read again: it can be reset while this container is running.
        """
        stale = _forced_owner() is None and time.monotonic() - known["read"] > 30
        if known["owner"] is None or stale:
            with lock:
                try:
                    vol.reload()
                    known["owner"] = store.read_state(DATA).get("owner_id")
                except Exception:
                    if known["owner"] is None:
                        raise  # nothing is known and the file cannot be read: Telegram retries later
                    traceback.print_exc()  # keep the owner already known rather than refuse them
                known["read"] = time.monotonic()
        return known["owner"]

    def reply(chat_id, text: str) -> dict:
        # Telegram runs a Bot API method found in the webhook's answer, so this costs no worker and no extra request.
        return {"method": "sendRichMessage", "chat_id": chat_id, "rich_message": {"html": rich.p(text)}}

    def base(request: Request) -> str:
        return f"https://{request.headers.get('host', request.url.netloc)}"

    def read(rid: str, ext: str) -> bytes:
        try:
            path = store.result_path(DATA, rid, ext)
        except ValueError:
            raise HTTPException(404)
        with lock:
            if not path.exists():  # results never change once written, so only look again when one is missing
                vol.reload()
            if not path.exists():
                raise HTTPException(404, "Không tìm thấy kết quả này.")
            return path.read_bytes()

    @api.post("/tg")
    async def telegram(request: Request):
        if request.headers.get("x-telegram-bot-api-secret-token") != expected:
            raise HTTPException(403)
        update = await request.json()
        cb = update.get("callback_query") or {}
        message = update.get("message") or {}
        chat = (message or cb.get("message") or {}).get("chat") or {}
        sender = ((cb or message).get("from") or {}).get("id")
        if not sender or chat.get("type") != "private":
            return {"ok": True}  # groups, channels and anything unexpected: ignored
        # Only the owner's messages may start the worker; everyone else is answered (or ignored) right here for free.
        text = message.get("text") or ""
        who = await run_in_threadpool(owner)
        if who is None:
            if not text.startswith("/start"):
                return reply(chat["id"], "Gõ /start để bắt đầu.")
        elif sender != who:
            if text.startswith("/start"):
                return reply(chat["id"], f"Đây là bot riêng, không nhận lệnh từ tài khoản khác.\n(ID Telegram của bạn: {sender})")
            if cb:  # a button on a result the owner forwarded: say why nothing happens instead of spinning
                return {"method": "answerCallbackQuery", "callback_query_id": cb.get("id"), "text": "Đây là bot riêng của người gửi."}
            return {"ok": True}
        # Telegram re-sends an update when it doesn't get an answer in time; take each update id only once.
        key = f"u{update.get('update_id')}"
        try:
            fresh = await seen.put.aio(key, 1, skip_if_exists=True)
        except Exception as e:
            print(f"[web] update de-duplication unavailable: {type(e).__name__}: {e}", flush=True)
            fresh = True  # de-duplication is best effort; a working bot matters more
        if not fresh:
            return {"ok": True}
        try:
            await process.spawn.aio(update, base(request), time.time())  # answer Telegram at once; the work continues in the background
        except Exception:
            try:
                await seen.pop.aio(key)  # let Telegram's retry through
            except Exception:
                pass
            raise
        if cb:  # stops the button's spinner at once instead of after the worker has started
            return {"method": "answerCallbackQuery", "callback_query_id": cb.get("id")}
        # "typing…" appears in the chat straight away, before the worker has started and can say anything itself
        return {"method": "sendChatAction", "chat_id": chat["id"], "action": "typing"}

    @api.get("/c/{rid}.png")
    def image(rid: str):
        return Response(read(rid, "png"), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    @api.get("/c/{rid}", response_class=HTMLResponse)
    def chart(rid: str, request: Request):
        from bot import market, page  # imported on first use: Telegram's webhook calls shouldn't wait for pandas to load

        r = json.loads(read(rid, "json"))
        return page.build(r, base(request), market.seconds(r["interval"]))

    @api.get("/", response_class=PlainTextResponse)
    def home():
        return "Kronos Forecast bot is running."

    return api


@app.function(image=web_image, secrets=[secret], volumes={str(DATA): vol}, scaledown_window=WEB_IDLE, max_containers=2)
@modal.concurrent(max_inputs=30)
@modal.asgi_app()
def web():
    return web_app()
