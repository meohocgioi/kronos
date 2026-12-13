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
    a = engine.sample_paths("small", rows, ts, fut(5), 12, seed=7)
    b = engine.sample_paths("small", rows, ts, fut(5), 12, seed=7)
    c = engine.sample_paths("small", rows, ts, fut(5), 12, seed=8)
    assert len(a) == 12 and all(len(p) == 5 for p in a)
    assert a == b and a != c
    assert all(v > 0 for p in a for v in p)
