"""Paged grouped-query split-KV target verify, experimental on CoreX.

No historical KV packing or per-query page expansion. One program handles
one KV head and all its query rows for a sequence partition. FP32 online
softmax statistics are merged in a second kernel. Full causal history.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _partial(Q, K, V, T, L, P, S,
             Q0: tl.constexpr, Q1: tl.constexpr,
             K0: tl.constexpr, KT: tl.constexpr, KH: tl.constexpr,
             V0: tl.constexpr, VT: tl.constexpr, VH: tl.constexpr,
             T0: tl.constexpr, T1: tl.constexpr,
             R: tl.constexpr, H: tl.constexpr, G: tl.constexpr,
             D: tl.constexpr, PAGE: tl.constexpr, SCALE: tl.constexpr,
             SPLITS: tl.constexpr, TILE: tl.constexpr, M: tl.constexpr,
             BD: tl.constexpr, PART: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    part = tl.program_id(2)
    length = tl.load(L + b)
    m = tl.arange(0, M)
    d = tl.arange(0, BD)
    row = m // G
    head = h * G + m % G
    q = tl.load(Q + (b * R + row[:, None]) * Q0 +
                head[:, None] * Q1 + d[None, :],
                (row[:, None] < R) & (d[None, :] < D), 0)
    maximum = tl.full((M,), -float("inf"), tl.float32)
    den = tl.full((M,), 0., tl.float32)
    acc = tl.full((M, BD), 0., tl.float32)
    for off in range(0, PART, TILE):
        t = part * PART + off + tl.arange(0, TILE)
        valid = t < length
        page = tl.load(T + b * T0 + (t // PAGE) * T1, valid, other=0)
        valid = valid & (page >= 0)
        key = tl.load(K + page[:, None] * K0 + (t % PAGE)[:, None] * KT +
                      h * KH + d[None, :], valid[:, None] & (d[None, :] < D), 0)
        val = tl.load(V + page[:, None] * V0 + (t % PAGE)[:, None] * VT +
                      h * VH + d[None, :], valid[:, None] & (d[None, :] < D), 0)
        visible = valid[None, :] & (row[:, None] < R) & (
            t[None, :] <= length - R + row[:, None])
        scores = tl.dot(q, tl.trans(key)) * SCALE
        scores = tl.where(visible, scores, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(scores, 1))
        safe = tl.where(new_max == -float("inf"), 0., new_max)
        alpha = tl.exp(maximum - safe)
        probs = tl.where(visible, tl.exp(scores - safe[:, None]), 0.)
        acc = acc * alpha[:, None] + tl.dot(probs.to(val.dtype), val)
        den = den * alpha + tl.sum(probs, 1)
        maximum = new_max
    qi = (b * R + row) * H + head
    idx = qi * SPLITS + part
    tl.store(S + idx * 2, maximum, row < R)
    tl.store(S + idx * 2 + 1, den, row < R)
    tl.store(P + idx[:, None] * D + d[None, :], acc,
             (row[:, None] < R) & (d[None, :] < D))


@triton.jit
def _combine(P, S, O, D: tl.constexpr, SPLITS: tl.constexpr,
             BS: tl.constexpr, BD: tl.constexpr):
    q = tl.program_id(0)
    split = tl.arange(0, BS)
    d = tl.arange(0, BD)
    idx = q * SPLITS + split
    m = tl.load(S + idx * 2, split < SPLITS, other=-float("inf"))
    den = tl.load(S + idx * 2 + 1, split < SPLITS, other=0.)
    mx = tl.max(m, 0)
    safe = tl.where(mx == -float("inf"), 0., mx)
    weights = tl.where(den > 0, tl.exp(m - safe), 0.)
    values = tl.load(P + idx[:, None] * D + d[None, :],
                     (split[:, None] < SPLITS) & (d[None, :] < D), other=0.)
    total = tl.sum(weights * den, 0)
    out = tl.sum(weights[:, None] * values, 0) / tl.maximum(total, 1.e-20)
    tl.store(O + q * D + d, out, d < D)


def attention(q, k, v, context, scale, *, hnd):
    rows = context.spec_verify_rows
    b = context.context_lens.numel()
    _, heads, dim = q.shape
    page = k.shape[2 if hnd else 1]
    kvh = k.shape[1 if hnd else 2]
    if (q.shape[0] != b * rows or heads % kvh or dim > 256
            or dim % 16 or q.dtype not in (torch.float16, torch.bfloat16)
            or any(x.stride(-1) != 1 for x in (q,k,v))):
        raise ValueError("Unsupported grouped paged verify geometry")
    width = context.max_seqlen_k
    if width > context.block_tables.shape[1] * page:
        raise ValueError("Verify graph exceeds the page table")
    group = heads // kvh
    # Bound temporary storage by using 512-token partitions or larger.
    part = max(512, triton.cdiv(width, 128 * 64) * 64)
    splits = triton.cdiv(width, part)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    partial = torch.empty((b * rows * heads, splits, dim), device=q.device, dtype=torch.float32)
    stats = torch.empty((b * rows * heads, splits, 2), device=q.device, dtype=torch.float32)
    kt, kh = (2, 1) if hnd else (1, 2)
    bd = triton.next_power_of_2(dim)
    _partial[(b,kvh,splits)](
        q,k,v,context.block_tables,context.context_lens,partial,stats,
        q.stride(0),q.stride(1),k.stride(0),k.stride(kt),k.stride(kh),
        v.stride(0),v.stride(kt),v.stride(kh),*context.block_tables.stride(),
        rows,heads,group,dim,page,scale,splits,64,
        max(16,triton.next_power_of_2(rows*group)),bd,part,num_warps=4)
    _combine[(b*rows*heads,)](partial,stats,out,dim,splits,
                             triton.next_power_of_2(splits),bd,num_warps=4)
    return out
