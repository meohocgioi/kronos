"""Kronos Forecast Telegram bot on Modal.

Three pieces, all scale-to-zero:
  web       - receives Telegram's webhook calls and serves the shareable chart pages
  process   - handles one update: fetches candles, calls the Forecaster, renders, replies (CPU, pinned to a
              region so exchanges that block US IPs can be reached)
  Forecaster- runs Kronos; only alive while forecasts are running. On a GPU by default. Modal only allows GPUs
              once the account has a payment method, so KRONOS_COMPUTE=cpu deploys a CPU-only variant instead
              (slower, same results).

Deploy:  modal deploy -m bot.modal_app      (done automatically by .github/workflows/deploy-bot.yml)
"""
# No "from __future__ import annotations" here: FastAPI must see the real Request type on the route functions.
import os
import time
from pathlib import Path

import modal

APP_NAME = "kronos-bot"
REGION = os.environ.get("KRONOS_REGION", "ap")  # where candles are fetched from: "ap", "eu", or a narrower Modal region
# "gpu" or "cpu". Read from the environment at deploy time and baked into the images, so containers see the same value.
COMPUTE = "cpu" if os.environ.get("KRONOS_COMPUTE", "gpu").strip().lower() == "cpu" else "gpu"
USE_GPU = COMPUTE == "gpu"
CPU_CORES = 8                            # physical cores for the CPU variant
MAX_WORK = 30000 if USE_GPU else 6000    # largest forecast (paths x candles): keeps one request to a few minutes of compute
DATA = Path("/data")

app = modal.App(APP_NAME)
secret = modal.Secret.from_name("kronos-bot")  # holds TELEGRAM_TOKEN
vol = modal.Volume.from_name("kronos-bot-data", create_if_missing=True)

base_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("ccxt>=4.4,<5", "yfinance>=0.2.50,<2", "pandas>=2.2,<4", "numpy<3", "matplotlib>=3.8,<4",
                 "requests>=2.31,<3", "fastapi[standard]>=0.115,<1")
    .env({"KRONOS_COMPUTE": COMPUTE})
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


model_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .pip_install("torch==2.6.0", index_url="https://download.pytorch.org/whl/" + ("cu124" if USE_GPU else "cpu"))
    .pip_install("pandas>=2.2,<4", "numpy<3", "einops>=0.7,<1", "huggingface-hub>=0.20,<3", "safetensors>=0.4,<1", "tqdm<5")
    .run_commands("git clone --depth 1 https://github.com/shiyu-coder/Kronos /opt/Kronos")
    .env({"HF_HOME": "/opt/hf", "KRONOS_CODE_DIR": "/opt/Kronos"})
    .run_function(_download_weights)  # weights are baked into the image, so a cold start downloads nothing
    .env({"HF_HUB_OFFLINE": "1", "KRONOS_COMPUTE": COMPUTE, "KRONOS_THREADS": str(CPU_CORES)})
    .add_local_python_source("bot")
)
# What the Forecaster runs on. The GPU list is a preference order; Modal picks the first type it can start.
MODEL_RESOURCES = {"gpu": ["L4", "A10G", "T4"]} if USE_GPU else {"cpu": CPU_CORES, "memory": 4096}


@app.cls(image=model_image, scaledown_window=20, timeout=900, max_containers=1, **MODEL_RESOURCES)
class Forecaster:
    @modal.enter()
    def load(self) -> None:
        from bot import engine
        self.engine = engine
        engine.predictor("small")

    @modal.method()
    def forecast(self, model: str, rows: list, ts: list, future_ts: list, n_paths: int) -> dict:
        t0 = time.time()
        paths = self.engine.sample_paths(model, rows, ts, future_ts, n_paths)
        return {"paths": paths, "seconds": time.time() - t0, "device": self.engine.device_name()}

    @modal.method()
    def info(self) -> dict:
        """What this container runs on and how fast it samples; shown by the bot's /diag command."""
        return self.engine.describe()


def _ctx(base_url: str):
    from bot import core
    return core.Ctx(token=os.environ["TELEGRAM_TOKEN"], data_dir=DATA, base_url=base_url.rstrip("/"),
                    forecast=lambda *a: Forecaster().forecast.remote(*a), info=lambda: Forecaster().info.remote(),
                    commit=vol.commit, reload=vol.reload, max_work=MAX_WORK, compute=COMPUTE)


@app.function(image=base_image, secrets=[secret], volumes={str(DATA): vol}, region=REGION, timeout=1200, max_containers=3)
def process(update: dict, base_url: str) -> None:
    from bot import core
    core.handle_update(_ctx(base_url), update)


@app.function(image=base_image, secrets=[secret], volumes={str(DATA): vol}, scaledown_window=60, max_containers=2)
@modal.concurrent(max_inputs=30)
@modal.asgi_app()
def web():
    from fastapi import FastAPI, HTTPException, Request, Response
    from fastapi.responses import HTMLResponse, PlainTextResponse

    from bot import core, market, page
    from bot.util import webhook_secret

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    expected = webhook_secret(os.environ["TELEGRAM_TOKEN"])

    def base(request: Request) -> str:
        return f"https://{request.headers.get('host', request.url.netloc)}"

    @api.post("/tg")
    async def telegram(request: Request):
        if request.headers.get("x-telegram-bot-api-secret-token") != expected:
            raise HTTPException(403)
        update = await request.json()
        await process.spawn.aio(update, base(request))  # answer Telegram at once; the work continues in the background
        return {"ok": True}

    @api.get("/c/{rid}.png")
    def image(rid: str):
        ctx = _ctx("")
        try:
            vol.reload()
            return Response(core.result_path(ctx, rid, "png").read_bytes(), media_type="image/png",
                            headers={"Cache-Control": "public, max-age=86400"})
        except Exception:
            raise HTTPException(404)

    @api.get("/c/{rid}", response_class=HTMLResponse)
    def chart(rid: str, request: Request):
        try:
            r = core.load_result(_ctx(""), rid)
        except Exception:
            r = None
        if not r:
            raise HTTPException(404, "Không tìm thấy kết quả này.")
        return page.build(r, base(request), market.seconds(r["interval"]))

    @api.get("/", response_class=PlainTextResponse)
    def home():
        return "Kronos Forecast bot is running."

    return api
