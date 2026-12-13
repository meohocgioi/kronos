"""Prefix-cached Kronos sampling: the same numbers as the reference sampler, hundreds of times less work.

The reference (KronosPredictor.predict_batch -> auto_regressive_inference) pushes the whole context through
the transformer again for every path at every step. But every path shares the same history, and both the
model and the tokenizer's decoder are causal: what they compute for a history candle never depends on what
comes after it. So the history's attention keys/values are computed ONCE here and reused; each new candle
then costs one position of work instead of the whole window.

That reuse is exact (up to floating-point rounding) as long as the window never slides, i.e. history + forecast
fit inside the model's context. So `sample` normalises and tokenises every candle it is given exactly as the
reference does, and then lets the model work on the most recent `max_context - steps` history tokens. That is the
window the reference itself ends up with at its last step; at earlier steps the reference still sees up to
`steps` older candles that this sampler has already dropped. When the history is short enough that nothing needs
dropping, the two are the same computation.

`reference_tail` runs the reference's own inference loop on that same token window, and `verify` requires
identical paths from the same random state (plus identity with the public predict_batch API whenever nothing is
dropped).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from model.kronos import auto_regressive_inference, calc_time_stamps, sample_from_logits

MIN_HISTORY = 64
CACHE_BUDGET = 100e6  # floats (400 MB); bounds the per-chunk memory of generated-candle caches and attention scores


def history_length(n_rows: int, max_context: int, steps: int) -> int:
    """How many of the most recent history tokens the model works on: all of them if they leave room for the forecast."""
    return min(n_rows, max_context - steps)


def _rope(inv_freq: torch.Tensor, n: int):
    # Same table as RotaryPositionalEmbedding._update_cos_sin_cache, one row per position
    t = torch.arange(n, device=inv_freq.device).type_as(inv_freq)
    emb = torch.einsum("i,j->ij", t, inv_freq)
    emb = torch.cat((emb, emb), dim=-1)
    return emb.cos(), emb.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return (x * cos) + (torch.cat((-x2, x1), dim=-1) * sin)


def _split(proj, h: torch.Tensor, heads: int, head_dim: int) -> torch.Tensor:
    b, n, _ = h.shape
    return proj(h).view(b, n, heads, head_dim).transpose(1, 2)  # [B, heads, n, head_dim]


def _prefix_block(block, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """One TransformerBlock over the shared history (batch of 1). Returns the output and the keys/values to reuse."""
    att = block.self_attn
    n = x.shape[1]
    h = block.norm1(x)
    q, k, v = (_split(p, h, att.n_heads, att.head_dim) for p in (att.q_proj, att.k_proj, att.v_proj))
    q, k = _rotate(q, cos[:n], sin[:n]), _rotate(k, cos[:n], sin[:n])
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    x = x + att.out_proj(a.transpose(1, 2).contiguous().view(1, n, att.d_model))
    x = x + block.ffn(block.norm2(x))
    return x, k[0], v[0]  # keys (already rotated) and values: [heads, n, head_dim]


def _shared(q: torch.Tensor, kp: torch.Tensor) -> torch.Tensor:
    """q [B, H, n, hd] against shared keys kp [H, L, hd] -> [B, H, n, L], without copying kp per path."""
    b, hh, n, hd = q.shape
    return torch.matmul(q.transpose(0, 1).reshape(hh, b * n, hd), kp.transpose(1, 2)).view(hh, b, n, -1).transpose(0, 1)


def _attend(q, kp, vp, kg, vg, causal_from: int | None) -> torch.Tensor:
    """Attention of q over [shared history ; this path's generated positions]. Returns [B, H, n, hd].

    causal_from=g: the n queries are themselves the generated positions g..g+n-1, so query i may only see
    generated keys up to g+i. None: every query sees every key.
    """
    b, hh, n, hd = q.shape
    hist = kp.shape[1]
    sg = torch.matmul(q, kg.transpose(-1, -2))  # [B, H, n, G]
    if causal_from is not None and n > 1:
        hide = torch.ones(n, kg.shape[2], dtype=torch.bool, device=q.device).triu(diagonal=causal_from + 1)
        sg = sg.masked_fill(hide, float("-inf"))
    w = torch.softmax(torch.cat([_shared(q, kp), sg], dim=-1) * (1.0 / math.sqrt(hd)), dim=-1)
    wp, wg = w[..., :hist], w[..., hist:]
    out = torch.matmul(wp.transpose(0, 1).reshape(hh, b * n, hist), vp).view(hh, b, n, hd).transpose(0, 1)
    return out + torch.matmul(wg, vg)


def _suffix_block(block, x, kp, vp, kg, vg, g: int, cos, sin, pos: int) -> torch.Tensor:
    """One TransformerBlock over n new positions per path (absolute positions pos..pos+n-1).

    kp/vp: shared history [H, L, hd]. kg/vg: this chunk's cache [B, H, G, hd] with g positions already filled;
    the new keys/values are written at g..g+n-1.
    """
    att = block.self_attn
    b, n, _ = x.shape
    h = block.norm1(x)
    q, k, v = (_split(p, h, att.n_heads, att.head_dim) for p in (att.q_proj, att.k_proj, att.v_proj))
    q, k = _rotate(q, cos[pos:pos + n], sin[pos:pos + n]), _rotate(k, cos[pos:pos + n], sin[pos:pos + n])
    kg[:, :, g:g + n] = k
    vg[:, :, g:g + n] = v
    a = _attend(q, kp, vp, kg[:, :, :g + n], vg[:, :, :g + n], causal_from=g)
    x = x + att.out_proj(a.transpose(1, 2).contiguous().view(b, n, att.d_model))
    return x + block.ffn(block.norm2(x))


def prepare(rows, ts, future_ts, clip: float):
    """Normalise exactly like KronosPredictor.predict_batch: mean and standard deviation over all the candles given."""
    # Built through pandas on purpose, with the reference's own expressions: the float32 mean/std depend on the
    # array's memory layout (summation order), and on low-volatility series that last digit is visible in the logits.
    df = pd.DataFrame(np.asarray(rows, dtype=np.float64), columns=["open", "high", "low", "close", "volume"], dtype="float64")
    df["amount"] = df["volume"] * df[["open", "high", "low", "close"]].mean(axis=1)
    x = df[["open", "high", "low", "close", "volume", "amount"]].values.astype(np.float32)
    if np.isnan(x).any():
        raise ValueError("Input contains NaN values in price or volume columns.")
    mean, std = np.mean(x, axis=0), np.std(x, axis=0)
    x = np.ascontiguousarray(np.clip((x - mean) / (std + 1e-5), -clip, clip))
    stamp = lambda t: calc_time_stamps(pd.Series(pd.to_datetime(list(t), unit="s"))).values.astype(np.float32)
    return x, stamp(ts), stamp(future_ts), mean, std


def _window(predictor, rows, ts, future_ts):
    """Tensors for the history window the model works on: (tokens pre, tokens post, stamps, future stamps, x, mean, std)."""
    tok, dev, steps = predictor.tokenizer, predictor.device, len(future_ts)
    x, x_stamp, y_stamp, mean, std = prepare(rows, ts, future_ts, predictor.clip)
    hist = history_length(x.shape[0], predictor.max_context, steps)
    if hist < MIN_HISTORY:
        raise ValueError(f"{steps} candles ahead leaves only {hist} candles of history in a {predictor.max_context}-candle window")
    xt = torch.clip(torch.from_numpy(x[None]).to(dev), -predictor.clip, predictor.clip)
    # Tokens for every candle given, as the reference computes them; the model then gets the most recent `hist`.
    pre, post = tok.encode(xt, half=True)
    xs, ys = torch.from_numpy(x_stamp[None, -hist:]).to(dev), torch.from_numpy(y_stamp[None]).to(dev)
    return pre[:, -hist:].contiguous(), post[:, -hist:].contiguous(), xs, ys, xt[:, -hist:], mean, std


@torch.no_grad()
def sample(predictor, rows, ts, future_ts, n_paths: int, T: float = 1.0, top_k: int = 0, top_p: float = 0.9,
           chunk: int | None = None) -> np.ndarray:
    """rows: [[open, high, low, close, volume], ...]; ts / future_ts: epoch seconds. Returns closes [n_paths, steps]."""
    model, tok = predictor.model, predictor.tokenizer
    steps = len(future_ts)
    pre, post, xs, ys, _, mean, std = _window(predictor, rows, ts, future_ts)  # history tokens, [1, hist] each
    hist = pre.shape[1]

    # History through the main transformer, once.
    cos_m, sin_m = _rope(model.transformer[0].self_attn.rotary.inv_freq, hist + steps)
    h = model.embedding([pre, post]) + model.time_emb(xs)
    main_kv = []
    for blk in model.transformer:
        h, k, v = _prefix_block(blk, h, cos_m, sin_m)
        main_kv.append((k, v))
    ctx = model.norm(h)  # [1, hist, d]
    dep = model.dep_layer.cross_attn
    # The dependency layer's query is a single position, for which its rotary embedding is the identity,
    # so its keys are used unrotated (see MultiHeadCrossAttentionWithRoPE.forward).
    dep_k = dep.k_proj(ctx).view(hist, dep.n_heads, dep.head_dim).transpose(0, 1)  # [H, hist, hd]
    dep_v = dep.v_proj(ctx).view(hist, dep.n_heads, dep.head_dim).transpose(0, 1)
    first_logits, first_ctx = model.head(ctx[:, -1]), ctx[:, -1]

    # History through the tokenizer's decoder, once.
    cos_t, sin_t = _rope(tok.decoder[0].self_attn.rotary.inv_freq, hist + steps)
    z = tok.post_quant_embed(tok.indices_to_bits([pre, post], half=True))
    dec_kv = []
    for blk in tok.decoder:
        z, k, v = _prefix_block(blk, z, cos_t, sin_t)
        dec_kv.append((k, v))

    if chunk is None:  # as many paths at once as the memory budget allows
        d, layers = model.d_model, len(model.transformer)
        per_path = max(steps * d * 2 * (layers + 1), model.transformer[0].self_attn.n_heads * (hist + steps))
        chunk = int(max(1, min(n_paths, CACHE_BUDGET // per_path)))

    closes = []
    for start in range(0, n_paths, chunk):
        b = min(chunk, n_paths - start)
        fed = max(steps - 1, 1)  # generated candles that are fed back in (the last one never is)
        caches = [(k.new_zeros(b, k.shape[0], fed, k.shape[2]), k.new_zeros(b, k.shape[0], fed, k.shape[2])) for k, _ in main_kv]
        dep_kg = dep_k.new_zeros(b, dep.n_heads, fed, dep.head_dim)
        dep_vg = dep_k.new_zeros(b, dep.n_heads, fed, dep.head_dim)
        logits, last_ctx = first_logits.repeat(b, 1), first_ctx.expand(b, -1)
        gen_pre = pre.new_empty(b, steps)
        gen_post = post.new_empty(b, steps)
        for i in range(steps):
            s1 = sample_from_logits(logits, temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)  # [b, 1]
            # s2 | s1: the sampled s1 embedding attends over the whole context (decode_s2 / DependencyAwareLayer)
            q = _split(dep.q_proj, model.embedding.emb_s1(s1), dep.n_heads, dep.head_dim)
            a = _attend(q, dep_k, dep_v, dep_kg[:, :, :i], dep_vg[:, :, :i], causal_from=None)
            a = dep.out_proj(a.transpose(1, 2).contiguous().view(b, 1, dep.d_model))[:, 0]
            s2 = sample_from_logits(model.head.cond_forward(model.dep_layer.norm(last_ctx + a)),
                                    temperature=T, top_k=top_k, top_p=top_p, sample_logits=True)
            gen_pre[:, i], gen_post[:, i] = s1.squeeze(-1), s2.squeeze(-1)
            if i == steps - 1:
                break
            # Feed the new candle (position hist + i) through the transformer: one position per path.
            h = model.embedding([s1, s2]) + model.time_emb(ys[:, i:i + 1].expand(b, -1, -1))
            for blk, (kp, vp), (kg, vg) in zip(model.transformer, main_kv, caches):
                h = _suffix_block(blk, h, kp, vp, kg, vg, i, cos_m, sin_m, hist + i)
            c = model.norm(h)  # [b, 1, d]
            logits, last_ctx = model.head(c[:, 0]), c[:, 0]
            dep_kg[:, :, i] = dep.k_proj(c).view(b, dep.n_heads, dep.head_dim)
            dep_vg[:, :, i] = dep.v_proj(c).view(b, dep.n_heads, dep.head_dim)
        del caches, dep_kg, dep_vg

        # Tokens -> candles: only the generated positions go through the decoder, on top of the cached history.
        heads_t = tok.decoder[0].self_attn.n_heads
        sub = int(max(1, min(b, CACHE_BUDGET // (heads_t * steps * (hist + steps)))))
        for s in range(0, b, sub):
            z = tok.post_quant_embed(tok.indices_to_bits([gen_pre[s:s + sub], gen_post[s:s + sub]], half=True))
            for blk, (kp, vp) in zip(tok.decoder, dec_kv):
                kg = kp.new_zeros(z.shape[0], kp.shape[0], steps, kp.shape[2])
                z = _suffix_block(blk, z, kp, vp, kg, torch.zeros_like(kg), 0, cos_t, sin_t, hist)
            closes.append(tok.head(z)[:, :, 3].float().cpu().numpy())
    return np.concatenate(closes).astype(np.float64) * (float(std[3]) + 1e-5) + float(mean[3])


class _SameWindow:
    """The reference tokenizer, except that encode() hands back the history tokens chosen by `_window`."""

    def __init__(self, tok, pre, post):
        self.tok, self.pre, self.post = tok, pre, post

    def encode(self, x, half=False):
        return [self.pre.repeat(x.size(0), 1), self.post.repeat(x.size(0), 1)]

    def decode(self, x, half=False):
        return self.tok.decode(x, half)


@torch.no_grad()
def reference_tail(predictor, rows, ts, future_ts, n_paths: int, T: float = 1.0, top_k: int = 0, top_p: float = 0.9) -> np.ndarray:
    """What `sample` must reproduce: the reference's own loop (auto_regressive_inference) on the same token window. Slow."""
    steps = len(future_ts)
    pre, post, xs, ys, x_tail, mean, std = _window(predictor, rows, ts, future_ts)
    rep = lambda t: t.repeat(n_paths, 1, 1)
    preds = auto_regressive_inference(_SameWindow(predictor.tokenizer, pre, post), predictor.model, rep(x_tail), rep(xs), rep(ys),
                                      predictor.max_context, steps, predictor.clip, T, top_k, top_p, sample_count=1, verbose=False)
    return preds[:, -steps:, 3].astype(np.float64) * (float(std[3]) + 1e-5) + float(mean[3])


def _compare(a: np.ndarray, b: np.ndarray) -> tuple[int, float]:
    rel = np.abs(a - b) / np.maximum(np.abs(b), 1e-12)
    return int(np.all(rel < 1e-4, axis=1).sum()), float(rel.max())


@torch.no_grad()
def verify(predictor, rows, ts, future_ts, n_paths: int = 8, seed: int = 0) -> dict:
    """Run the reference's loop and this sampler from the same random state on the same window; compare the paths.

    When no history has to be dropped, the public API (KronosPredictor.predict_batch) is compared as well.
    """
    steps = len(future_ts)
    hist = history_length(len(rows), predictor.max_context, steps)
    torch.manual_seed(seed)
    ref = reference_tail(predictor, rows, ts, future_ts, n_paths)
    torch.manual_seed(seed)
    fast = sample(predictor, rows, ts, future_ts, n_paths, chunk=n_paths)
    same, worst = _compare(fast, ref)
    out = {"paths": n_paths, "steps": steps, "history": hist, "dropped": len(rows) - hist, "identical_paths": same, "max_rel_diff": worst}
    if hist == len(rows):
        df = pd.DataFrame(np.asarray(rows, dtype=np.float64), columns=["open", "high", "low", "close", "volume"], dtype="float64")
        x_ts, y_ts = pd.Series(pd.to_datetime(list(ts), unit="s")), pd.Series(pd.to_datetime(list(future_ts), unit="s"))
        torch.manual_seed(seed)
        api = predictor.predict_batch([df] * n_paths, [x_ts] * n_paths, [y_ts] * n_paths, pred_len=steps, T=1.0, top_p=0.9,
                                      sample_count=1, verbose=False)
        out["identical_to_public_api"], _ = _compare(fast, np.array([r["close"].to_numpy() for r in api], dtype="float64"))
    return out
