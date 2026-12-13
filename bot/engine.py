"""Kronos sampling. Imported only where torch is installed (the bot's worker container, or a local test)."""
from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.environ.get("KRONOS_CODE_DIR", "/opt/Kronos"))
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

from . import fast  # noqa: E402  (needs the Kronos code on sys.path)

MODELS = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}
LOOKBACK = 512
_predictors: dict = {}
_load_lock = threading.Lock()

# In a container torch would otherwise start one thread per HOST core, far more than the container may use.
if not torch.cuda.is_available() and os.environ.get("KRONOS_THREADS", "").isdigit():
    torch.set_num_threads(max(1, int(os.environ["KRONOS_THREADS"])))


def device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def device_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({torch.get_num_threads()} luồng)"


def predictor(name: str) -> KronosPredictor:
    with _load_lock:  # the worker warms a model up in a background thread while the request thread fetches candles
        if name not in _predictors:
            model_id, tok_id, ctx = MODELS[name]
            _predictors[name] = KronosPredictor(Kronos.from_pretrained(model_id), KronosTokenizer.from_pretrained(tok_id),
                                                device=device(), max_context=ctx)
    return _predictors[name]


def history_used(model: str, n_rows: int, steps: int) -> int:
    return fast.history_length(n_rows, MODELS[model][2], steps)


def sample_paths(model: str, rows: list, ts: list, future_ts: list, n_paths: int, seed: int = 0) -> list:
    """rows: [[open, high, low, close, volume], ...]; ts / future_ts: epoch seconds. Returns n_paths x steps closes.

    Uses the prefix-cached sampler (bot/fast.py): the reference sampler's computation, with the model's window
    fixed to the most recent `context - steps` history tokens, at a small fraction of the cost.
    """
    pred = predictor(model)  # before seeding: building a model draws random numbers (layer initialisation)
    torch.manual_seed(seed)
    return fast.sample(pred, rows, ts, future_ts, n_paths).tolist()


def _reference_batches(pred: KronosPredictor, rows: list, ts: list, future_ts: list, batches: list) -> list:
    """Consecutive KronosPredictor.predict_batch calls of the given sizes, continuing the current random stream."""
    x = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], dtype="float64")
    x_ts = pd.Series(pd.to_datetime(ts, unit="s"))
    y_ts = pd.Series(pd.to_datetime(future_ts, unit="s"))
    out = []
    for k in batches:
        res = pred.predict_batch([x] * k, [x_ts] * k, [y_ts] * k, pred_len=len(future_ts), T=1.0, top_p=0.9, sample_count=1, verbose=False)
        out += [r["close"].to_numpy() for r in res]
    return np.array(out, dtype="float64").tolist()


def sample_paths_reference(model: str, rows: list, ts: list, future_ts: list, n_paths: int, seed: int = 0) -> list:
    """The unmodified Kronos sampler on the full history (sliding window), as the PC app calls it. Slow; kept for checking."""
    chunk = 128 if device() != "cpu" else 8
    pred = predictor(model)  # before seeding, as in sample_paths
    torch.manual_seed(seed)
    return _reference_batches(pred, rows, ts, future_ts, [min(chunk, n_paths - i) for i in range(0, n_paths, chunk)])



def _synthetic(n: int = LOOKBACK):
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    rows = [[c * (1 + o), c * 1.004, c * 0.996, c, 1000.0 + 50 * v] for c, o, v in zip(close, rng.normal(0, 0.001, n), rng.random(n))]
    ts = [1_700_000_000 + 3600 * i for i in range(n)]
    return rows, ts, lambda steps: [ts[-1] + 3600 * (i + 1) for i in range(steps)]


def self_check(model: str = "small", steps: int = 3, n_paths: int = 4, n_rows: int = LOOKBACK) -> dict:
    """Fast sampler vs the reference from the same random state: do they produce the same paths?

    With a full history the reference's inference loop is run on the same window; with a history short enough
    that nothing is dropped, the public KronosPredictor.predict_batch is compared too.
    """
    rows, ts, fut = _synthetic(n_rows)
    return fast.verify(predictor(model), rows, ts, fut(steps), n_paths=n_paths)


def describe() -> dict:
    """Hardware in use, a speed measurement, and a live check of the fast sampler against the reference."""
    rows, ts, fut = _synthetic()
    sample_paths("small", rows, ts, fut(2), 4)  # warm-up
    t0 = time.time()
    sample_paths("small", rows, ts, fut(6), 500)
    t_500x6 = time.time() - t0
    cpu, flags = "CPU", ""
    try:
        info = open("/proc/cpuinfo").read()
        cpu = next((l.split(":", 1)[1].strip() for l in info.splitlines() if l.startswith("model name")), "CPU")
        flags = " ".join(f for f in ("avx2", "avx512f", "avx512_bf16", "amx_bf16") if f" {f}" in info)
    except OSError:
        pass
    return {"device": device_name(), "cuda": torch.cuda.is_available(), "cpu": cpu, "threads": torch.get_num_threads(),
            "host_cores": os.cpu_count(), "torch": torch.__version__, "cpu_flags": flags, "seconds_500x6": t_500x6,
            "check": _combined_check()}


def _combined_check() -> dict:
    full, short = self_check(), self_check(n_rows=256)  # same window as the reference's loop; and the public API
    return {"paths": full["paths"] + short["paths"],
            "identical_paths": full["identical_paths"] + min(short["identical_paths"], short["identical_to_public_api"]),
            "max_rel_diff": max(full["max_rel_diff"], short["max_rel_diff"])}
