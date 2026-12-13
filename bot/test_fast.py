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


@pytest.mark.parametrize("model, rows, steps, paths", [("small", 512, 1, 4), ("small", 512, 6, 8), ("small", 512, 30, 2)])
def test_same_paths_as_the_reference_loop_on_the_same_window(model, rows, steps, paths):
    """Full history: the model works on the most recent (context - steps) tokens, as does the reference's loop here."""
    r = engine.self_check(model, steps, paths, n_rows=rows)
    assert r["dropped"] == steps and r["identical_paths"] == r["paths"], r
    assert r["max_rel_diff"] < 1e-5, r


@pytest.mark.parametrize("model, rows, steps, paths", [("small", 300, 6, 4), ("small", 482, 30, 2), ("mini", 512, 6, 4)])
def test_same_paths_as_the_public_api_when_nothing_is_dropped(model, rows, steps, paths):
    """History + forecast fit in the context window: identical to KronosPredictor.predict_batch, untouched."""
    r = engine.self_check(model, steps, paths, n_rows=rows)
    assert r["dropped"] == 0 and r["identical_paths"] == r["paths"] and r["identical_to_public_api"] == r["paths"], r
    assert r["max_rel_diff"] < 1e-5, r


def test_window_leaves_room_for_the_forecast():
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
