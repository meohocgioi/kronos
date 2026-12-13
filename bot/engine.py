"""Kronos sampling. Imported only where torch is installed (the GPU container, or a local test)."""
from __future__ import annotations

import os
import sys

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
