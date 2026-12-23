"""Experimental CUDA split-KV attention directly over a draft ring.

No materialized chronological K/V, GQA expansion, or packed K/V. Each
split produces an FP32 max/sum/weighted value; a second kernel merges them.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _partials(Q, K, V, KC, VC, Ends, Slots, Partial, Stats,
              QS0: tl.constexpr, QS1: tl.constexpr, QS2: tl.constexpr,
              KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
              VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
              CS0: tl.constexpr, CS1: tl.constexpr, CS2: tl.constexpr,
              VS_C0: tl.constexpr, VS_C1: tl.constexpr, VS_C2: tl.constexpr,
              ROWS: tl.constexpr, HEADS: tl.constexpr, KVH: tl.constexpr,
              DIM: tl.constexpr, CAP: tl.constexpr, WIDTH: tl.constexpr,
              WINDOW: tl.constexpr, CAUSAL: tl.constexpr, SCALE: tl.constexpr,
              SPLITS: tl.constexpr, BLOCK: tl.constexpr, BD: tl.constexpr):
    qi = tl.program_id(0)
    split = tl.program_id(1)
    b = qi // (ROWS * HEADS)
    row = qi // HEADS % ROWS
    head = qi % HEADS
    kh = head // (HEADS // KVH)
    end = tl.load(Ends + b)
    slot = tl.load(Slots + b)
    length = tl.minimum(end, WIDTH)
    start = end - length
    t = split * BLOCK + tl.arange(0, BLOCK)
    d = tl.arange(0, BD)
    prefix = t < length
    query = (t >= length) & (t < length + ROWS)
    delta = length + row - t
    valid = prefix | query
    if CAUSAL:
        valid = valid & (delta >= 0)
    if WINDOW:
        valid = valid & (delta < WINDOW)
        if not CAUSAL:
            valid = valid & (-delta < WINDOW)
    physical = (start + t) % CAP
    qrow = t - length
    cache_off = slot * CS0 + physical[:, None] * CS1 + kh * CS2 + d[None, :]
    value_off = slot * VS_C0 + physical[:, None] * VS_C1 + kh * VS_C2 + d[None, :]
    k_off = b * KS0 + qrow[:, None] * KS1 + kh * KS2 + d[None, :]
    v_off = b * VS0 + qrow[:, None] * VS1 + kh * VS2 + d[None, :]
    dm = d[None, :] < DIM
    kp = tl.load(KC + cache_off, mask=(prefix & valid)[:, None] & dm, other=0)
    vp = tl.load(VC + value_off, mask=(prefix & valid)[:, None] & dm, other=0)
    kq = tl.load(K + k_off, mask=(query & valid)[:, None] & dm, other=0)
    vq = tl.load(V + v_off, mask=(query & valid)[:, None] & dm, other=0)
    keys = tl.where(prefix[:, None], kp, kq).to(tl.float32)
    vals = tl.where(prefix[:, None], vp, vq).to(tl.float32)
    q = tl.load(Q + b * QS0 + row * QS1 + head * QS2 + d, mask=d < DIM, other=0).to(tl.float32)
    logits = tl.sum(keys * q[None, :], 1) * SCALE
    logits = tl.where(valid, logits, -float("inf"))
    maximum = tl.max(logits, 0)
    # Empty splits have zero weight and zero output; avoid -inf - -inf.
    safe_max = tl.where(maximum == -float("inf"), 0., maximum)
    prob = tl.where(valid, tl.exp(logits - safe_max), 0.)
    den = tl.sum(prob, 0)
    weighted = tl.sum(vals * prob[:, None], 0)
    index = qi * SPLITS + split
    tl.store(Stats + index * 2, maximum)
    tl.store(Stats + index * 2 + 1, den)
    tl.store(Partial + index * DIM + d, weighted, mask=d < DIM)


@triton.jit
def _merge(Partial, Stats, Out, DIM: tl.constexpr, SPLITS: tl.constexpr,
           BSPLIT: tl.constexpr, BD: tl.constexpr):
    qi = tl.program_id(0)
    s = tl.arange(0, BSPLIT)
    d = tl.arange(0, BD)
    index = qi * SPLITS + s
    m = tl.load(Stats + index * 2, mask=s < SPLITS, other=-float("inf"))
    den = tl.load(Stats + index * 2 + 1, mask=s < SPLITS, other=0.)
    maximum = tl.max(m, 0)
    weights = tl.where(den > 0., tl.exp(m - maximum), 0.)
    p = tl.load(Partial + index[:, None] * DIM + d[None, :],
                mask=(s < SPLITS)[:, None] & (d < DIM)[None, :], other=0.)
    total = tl.sum(weights * den, 0)
    result = tl.sum(p * weights[:, None], 0) / tl.maximum(total, 1.e-20)
    tl.store(Out + qi * DIM + d, result, mask=d < DIM)


def attention(query, key, value, ctx_key, ctx_value, lengths, scale,
              causal=False, window=None, ring_slots=None, ring_width=None):
    batch, rows, heads, dim = query.shape
    kvh = key.shape[2]
    width = min(int(ring_width), ctx_key.shape[1], int(window) if window else int(ring_width))
    cap = ctx_key.shape[1]
    assert heads % kvh == 0 and dim <= 256
    assert all(x.stride(-1) == 1 for x in (query, key, value, ctx_key, ctx_value))
    block = 64
    splits = triton.cdiv(width + rows, block)
    nq = batch * rows * heads
    partial = torch.empty((nq, splits, dim), device=query.device, dtype=torch.float32)
    stats = torch.empty((nq, splits, 2), device=query.device, dtype=torch.float32)
    out = torch.empty((batch * rows, heads, dim), device=query.device, dtype=query.dtype)
    bd = triton.next_power_of_2(dim)
    _partials[(nq, splits)](query, key, value, ctx_key, ctx_value, lengths, ring_slots,
                            partial, stats, *query.stride()[:3], *key.stride()[:3],
                            *value.stride()[:3], *ctx_key.stride()[:3], *ctx_value.stride()[:3],
                            rows, heads, kvh, dim, cap, width, int(window or 0),
                            causal, scale, splits, block, bd, num_warps=4)
    _merge[(nq,)](partial, stats, out, dim, splits,
                   triton.next_power_of_2(splits), bd, num_warps=4)
    return out
