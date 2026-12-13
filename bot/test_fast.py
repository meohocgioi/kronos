"""The fast sampler must reproduce the unmodified Kronos sampler, path for path.

Needs torch and the Kronos code (set KRONOS_CODE_DIR to a checkout at bot.versions.KRONOS_COMMIT); skipped otherwise.
Downloads the model weights from Hugging Face on first use. Run with: python -m pytest bot/test_fast.py
"""
import os

import pytest

pytest.importorskip("torch")
if not os.path.isdir(os.path.join(os.environ.get("KRONOS_CODE_DIR", "/opt/Kronos"), "model")):
    pytest.skip("Kronos code not found (set KRONOS_CODE_DIR)", allow_module_level=True)

from bot import engine  # noqa: E402


@pytest.mark.parametrize("model, steps, paths", [("small", 1, 4), ("small", 6, 8), ("small", 30, 2), ("mini", 6, 4)])
def test_same_paths_as_reference(model, steps, paths):
    r = engine.self_check(model, steps, paths)
    assert r["identical_paths"] == r["paths"], r
    assert r["max_rel_diff"] < 1e-5, r


def test_history_is_trimmed_to_fit_the_context_window():
    assert engine.history_used("small", 512, 6) == 506      # 512-candle window: history + forecast must fit
    assert engine.history_used("small", 512, 200) == 312
    assert engine.history_used("small", 300, 6) == 300      # short histories are used whole
    assert engine.history_used("mini", 512, 200) == 512     # 2048-candle window: nothing to trim


def test_shapes_and_determinism():
    rows, ts, fut = engine._synthetic()
    engine._predictors.clear()  # start cold: loading a model must not disturb the seeded random stream
    a = engine.sample_paths("small", rows, ts, fut(5), 12, seed=7)
    b = engine.sample_paths("small", rows, ts, fut(5), 12, seed=7)
    c = engine.sample_paths("small", rows, ts, fut(5), 12, seed=8)
    assert len(a) == 12 and all(len(p) == 5 for p in a)
    assert a == b and a != c
    assert all(v > 0 for p in a for v in p)


def test_chunks_continue_the_random_stream_like_consecutive_reference_batches():
    import numpy as np
    import torch

    from bot import fast
    rows, ts, fut = engine._synthetic()
    pred, steps = engine.predictor("small"), 4
    hist = fast.history_length(len(rows), pred.max_context, steps)
    rows, ts = rows[-hist:], ts[-hist:]
    torch.manual_seed(3)
    ref = np.array(engine._reference_batches(pred, rows, ts, fut(steps), [3, 3]))
    torch.manual_seed(3)
    got = fast.sample(pred, rows, ts, fut(steps), 6, chunk=3)
    assert np.allclose(got, ref, rtol=1e-5)


def test_memory_budget_only_changes_how_work_is_split(monkeypatch):
    import numpy as np
    import torch

    from bot import fast
    rows, ts, fut = engine._synthetic()
    pred = engine.predictor("small")
    torch.manual_seed(5)
    whole = fast.sample(pred, rows, ts, fut(5), 6, chunk=6)
    monkeypatch.setattr(fast, "CACHE_BUDGET", 5e3)  # forces the decoder to work on one path at a time
    torch.manual_seed(5)
    split = fast.sample(pred, rows, ts, fut(5), 6, chunk=6)
    assert np.allclose(whole, split, rtol=1e-6)
    monkeypatch.setattr(fast, "CACHE_BUDGET", 5e3)
    assert fast.sample(pred, rows, ts, fut(5), 7).shape == (7, 5)  # automatic chunking with a tiny budget still returns every path


def test_a_tiny_priced_coin_is_forecast_like_the_same_market_in_ordinary_units():
    """Without bot.core.unit_scale, Kronos's own normalisation flattens a 0.00000001-priced series into noise."""
    import numpy as np

    from bot import core
    rows, ts, fut = engine._synthetic()
    normal = np.array(engine.sample_paths("small", rows, ts, fut(6), 64, seed=11))[:, -1] / rows[-1][3] - 1
    tiny = np.array(rows) * np.array([1e-10] * 4 + [1.0])                 # the same market, quoted per ten-billionth
    kp, kv = core.unit_scale(tiny)
    assert kp > 1 and kv == 1
    scaled = (tiny * np.array([kp] * 4 + [kv])).tolist()
    fixed = np.array(engine.sample_paths("small", scaled, ts, fut(6), 64, seed=11))[:, -1] / kp / tiny[-1, 3] - 1
    raw = np.array(engine.sample_paths("small", tiny.tolist(), ts, fut(6), 64, seed=11))[:, -1] / tiny[-1, 3] - 1
    spread = np.percentile(normal, 90) - np.percentile(normal, 10)
    assert abs(np.median(fixed) - np.median(normal)) < 0.25 * spread      # the same forecast, in returns
    assert 0.6 < (np.percentile(fixed, 90) - np.percentile(fixed, 10)) / spread < 1.6
    assert np.abs(raw).max() > 10 * np.abs(normal).max()                   # what the fix prevents: returns of another order
