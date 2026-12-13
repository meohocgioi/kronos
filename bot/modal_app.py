"""Kronos Forecast Telegram bot on Modal.

Two pieces, both scale-to-zero (nothing runs, and nothing is billed, while the bot is idle):
  web     - receives Telegram's webhook calls and serves the shareable chart pages. Light image; answers at once.
  process - handles one update end to end: fetches candles, samples the paths with Kronos, draws the chart, replies.
            Pinned to a region so exchanges that block US servers can be reached.

There is no GPU. The prefix-cached sampler (bot/fast.py) produces the reference sampler's paths in about a second
on two CPU cores, so the bot needs neither a GPU nor a payment method on the Modal account.

Deploy:  modal deploy -m bot.modal_app      (done automatically by .github/workflows/deploy-bot.yml)
"""
# No "from __future__ import annotations" here: FastAPI must see the real Request type on the route functions.
import json
import os
import threading
import time
from pathlib import Path

import modal

from bot import versions

APP_NAME = "kronos-bot"
REGION = os.environ.get("KRONOS_REGION", "ap")  # where candles are fetched from: "ap", "eu", or a narrower Modal region
CORES = 2                                       # physical CPU cores for the worker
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


def _forecast(model: str, rows: list, ts: list, future_ts: list, n_paths: int) -> dict:
    from bot import engine
    t0 = time.time()
    paths = engine.sample_paths(model, rows, ts, future_ts, n_paths)
    return {"paths": paths, "seconds": time.time() - t0, "device": engine.device_name(),
            "history": engine.history_used(model, len(rows), len(future_ts))}


def _warm(model: str) -> None:
    """Start loading torch and the model in the background, so it is ready by the time the candles have arrived."""
    def load() -> None:
        from bot import engine
        engine.predictor(model)
    threading.Thread(target=load, daemon=True).start()


def _describe() -> dict:
    from bot import engine
    return engine.describe()


@app.function(image=worker_image, secrets=[secret], volumes={str(DATA): vol}, region=REGION, cpu=CORES, memory=3072,
              timeout=900, max_containers=3, scaledown_window=60)
def process(update: dict, base_url: str) -> None:
    from bot import core
    owner = os.environ.get("OWNER_ID", "").strip()
    ctx = core.Ctx(token=os.environ["TELEGRAM_TOKEN"], data_dir=DATA, base_url=base_url.rstrip("/"), forecast=_forecast,
                   info=_describe, warm=_warm, commit=vol.commit, reload=vol.reload, owner=int(owner) if owner.isdigit() else None)
    core.handle_update(ctx, update)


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


@app.function(image=web_image, secrets=[secret], volumes={str(DATA): vol}, scaledown_window=120, max_containers=2)
@modal.concurrent(max_inputs=30)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, HTTPException, Request, Response
    from fastapi.responses import HTMLResponse, PlainTextResponse

    from bot import market, page, store
    from bot.util import webhook_secret

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    expected = webhook_secret(os.environ["TELEGRAM_TOKEN"])
    lock = threading.Lock()  # Volume.reload() must not run while another request has a file open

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
        # Telegram re-sends an update when it doesn't get an answer in time; take each update id only once.
        key = f"u{update.get('update_id')}"
        try:
            fresh = await seen.put.aio(key, 1, skip_if_exists=True)
        except Exception:
            fresh = True  # de-duplication is best effort; a working bot matters more
        if not fresh:
            return {"ok": True}
        try:
            await process.spawn.aio(update, base(request))  # answer Telegram at once; the work continues in the background
        except Exception:
            try:
                await seen.pop.aio(key)  # let Telegram's retry through
            except Exception:
                pass
            raise
        return {"ok": True}

    @api.get("/c/{rid}.png")
    def image(rid: str):
        return Response(read(rid, "png"), media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})

    @api.get("/c/{rid}", response_class=HTMLResponse)
    def chart(rid: str, request: Request):
        r = json.loads(read(rid, "json"))
        return page.build(r, base(request), market.seconds(r["interval"]))

    @api.get("/", response_class=PlainTextResponse)
    def home():
        return "Kronos Forecast bot is running."

    return api
