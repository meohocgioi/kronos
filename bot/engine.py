"""Kronos sampling. Imported only where torch is installed (the GPU container, or a local test)."""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.environ.get("KRONOS_CODE_DIR", "/opt/Kronos"))
from model import Kronos, KronosPredictor, KronosTokenizer  # noqa: E402

MODELS = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
    "base": ("NeoQuasar/Kronos-base", "NeoQuasar/Kronos-Tokenizer-base", 512),
}
LOOKBACK = 512
_predictors: dict = {}


def device() -> str:
    return "cuda:0" if torch.cuda.is_available() else "cpu"


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "CPU"


def device_name() -> str:
    return torch.cuda.get_device_name(0) if torch.cuda.is_available() else f"CPU ({torch.get_num_threads()} luồng)"


# On a CPU container torch would otherwise start one thread per HOST core, far more than the container may use.
if not torch.cuda.is_available() and os.environ.get("KRONOS_THREADS", "").isdigit():
    torch.set_num_threads(max(1, int(os.environ["KRONOS_THREADS"])))


def predictor(name: str) -> KronosPredictor:
    if name not in _predictors:
        model_id, tok_id, ctx = MODELS[name]
        _predictors[name] = KronosPredictor(Kronos.from_pretrained(model_id), KronosTokenizer.from_pretrained(tok_id),
                                            device=device(), max_context=ctx)
    return _predictors[name]


def sample_paths(model: str, rows: list, ts: list, future_ts: list, n_paths: int, seed: int = 0) -> list:
    """rows: [[open, high, low, close, volume], ...]; ts / future_ts: epoch seconds. Returns n_paths x steps closes."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    pred = predictor(model)
    x = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], dtype="float64")
    x_ts = pd.Series(pd.to_datetime(ts, unit="s"))
    y_ts = pd.Series(pd.to_datetime(future_ts, unit="s"))
    steps = len(future_ts)
    torch.manual_seed(seed)
    out, chunk = [], 128 if device() != "cpu" else 8
    for i in range(0, n_paths, chunk):
        k = min(chunk, n_paths - i)
        res = pred.predict_batch([x] * k, [x_ts] * k, [y_ts] * k, pred_len=steps, T=1.0, top_p=0.9, sample_count=1, verbose=False)
        out += [r["close"].to_numpy() for r in res]
    return np.round(np.array(out, dtype="float64"), 10).tolist()


def describe() -> dict:
    """Hardware in use and a quick speed measurement (seconds per path per candle, Kronos-small, 512-candle context)."""
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, LOOKBACK)))
    rows = [[c, c * 1.004, c * 0.996, c, 1000.0] for c in close]
    ts = [1_700_000_000 + 3600 * i for i in range(LOOKBACK)]
    fut = [ts[-1] + 3600 * (i + 1) for i in range(2)]
    n = 64 if torch.cuda.is_available() else 8
    sample_paths("small", rows, ts, fut[:1], 2)  # warm-up
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.time()
    sample_paths("small", rows, ts, fut, n)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    flags = ""
    try:
        cpuinfo = open("/proc/cpuinfo").read()
        flags = " ".join(f for f in ("avx2", "avx512f", "avx512_bf16", "amx_bf16") if f" {f}" in cpuinfo)
    except OSError:
        pass
    return {"device": device_name(), "cuda": torch.cuda.is_available(), "cpu": _cpu_model(), "threads": torch.get_num_threads(),
            "host_cores": os.cpu_count(), "torch": torch.__version__, "cpu_flags": flags,
            "s_per_path_step": (time.time() - t0) / (n * 2)}
