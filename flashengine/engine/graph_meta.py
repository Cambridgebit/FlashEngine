"""Graph metadata layout, blob storage and padding reset helpers."""

from __future__ import annotations

import torch

from flashengine.utils.pinned import PIN_MEMORY as _PIN_MEMORY


def bucket_for(table, n):
    return next((x for x in table if x >= n), None)


def graph_buckets_for(max_bs):
    buckets = [x for x in ([1, 2, 4, 8] + list(range(16, max_bs + 1, 16))) if x <= max_bs]
    if not buckets or buckets[-1] != max_bs:
        buckets.append(max_bs)
        print(
            f"[FlashEngine] Added graph bucket {max_bs} because max_num_seqs={max_bs} "
            "is not covered by the standard bucket set.",
            flush=True,
        )
    return buckets


def refill_ids(t2d, m_idx, rows: int, k: int, ar_f=None, shift_idx=None):
    bonus = t2d.gather(1, m_idx[:, None])
    if shift_idx is None:
        t_ext = torch.cat([t2d[:, 1:], t2d[:, k:k + 1]], dim=1)
    else:
        t_ext = t2d.gather(1, shift_idx.expand(t2d.size(0), rows))
    if ar_f is None:
        ar = torch.arange(rows, device=t2d.device)
        return torch.where(ar[None, :] == m_idx[:, None], bonus, t_ext).reshape(-1)
    m_f = m_idx.to(torch.float32)[:, None]
    return torch.where(ar_f[None, :] == m_f, bonus, t_ext).reshape(-1)


class MetaBlob:

    @staticmethod
    def _zeros(shape, dtype):
        """锁页 CPU 缓冲；不可用时退回普通 CPU 内存。

        310P 上 torch_npu ≥ 2.9 的 LazyInitAclops 会在首次 HCF（host-mapped）
        分配时把 ACL_ALLOW_HF32 下发给驱动，而本机驱动/固件组合对该
        compileopt 返回 500001，直接抛 RuntimeError。锁页只是 H2D 的加速手段，
        退化后语义不变（拷贝照常同步完成）。
        """
        try:
            return torch.zeros(shape, dtype=dtype, device='cpu', pin_memory=_PIN_MEMORY)
        except RuntimeError as exc:
            print(
                f"[FlashEngine] 锁页内存不可用，改用普通 CPU 缓冲：{str(exc)[:120]}",
                flush=True,
            )
            return torch.zeros(shape, dtype=dtype, device='cpu')

    def __init__(self, i64_segments, f32_segments, device):
        self.device = device
        self._i64_off, self._i64_size = {}, {}
        pos = 0
        for name, size in i64_segments:
            self._i64_off[name], self._i64_size[name] = pos, size
            pos += size
        self.i64 = self._zeros(pos, torch.int64)
        self._f32_off, self._f32_size = {}, {}
        pos = 0
        for name, size in f32_segments:
            self._f32_off[name], self._f32_size[name] = pos, size
            pos += size
        self.f32 = self._zeros(pos, torch.float32)
        self._views = {}
        self._dev = {}

    def offset(self, name):
        return self._i64_off.get(name, self._f32_off.get(name))

    def has(self, name):
        return name in self._i64_off or name in self._f32_off

    def size(self, name):
        return self._i64_size.get(name, self._f32_size.get(name))

    def _slice(self, plane, name):
        if plane == 'i64':
            return self._i64_off[name], self._i64_size[name]
        return self._f32_off[name], self._f32_size[name]

    def _view(self, plane, name, shape=None, device=False):
        key = ("d" if device else "") + plane, name, shape
        v = self._views.get(key)
        if v is None:
            off, size = self._slice(plane, name)
            source = self._device(plane) if device else getattr(self, plane)
            v = source[off:off + size]
            if shape is not None:
                v = v.view(*shape)
            self._views[key] = v
        return v

    def view_i64(self, name, shape=None):
        return self._view('i64', name, shape)

    def view_f32(self, name, shape=None):
        return self._view('f32', name, shape)

    def _device(self, plane):
        if self._dev.get(plane) is None:
            source = getattr(self, plane)
            self._dev[plane] = torch.zeros(source.numel(), dtype=source.dtype, device=self.device)
        return self._dev[plane]

    def device_i64(self):
        return self._device('i64')

    def device_f32(self):
        return self._device('f32')

    def device_view_i64(self, name, shape=None):
        return self._view('i64', name, shape, True)

    def device_view_f32(self, name, shape=None):
        return self._view('f32', name, shape, True)

    def h2d(self, non_blocking=True):
        self.device_i64().copy_(self.i64, non_blocking=non_blocking)
        self.device_f32().copy_(self.f32, non_blocking=non_blocking)


def decode_blob_layout(max_bs: int, max_blocks: int):
    return (
        [('ids', max_bs), ('pos', max_bs), ('slots', max_bs), ('ctx', max_bs),
         ('ctx_cu', max_bs + 1), ('bt', max_bs * max_blocks), ('topks', max_bs)],
        [('temperatures', max_bs), ('top_ps', max_bs)],
    )


def spec_blob_layout(max_bs: int, max_blocks: int, k: int, *,
                     block_draft: bool, host_expanded_tables: bool):
    rows = k + 1
    M, W = max_bs, max_blocks
    chain = ([] if block_draft else
             [('chain_pos', k * M), ('chain_ctxlen', k * M), ('chain_slots', k * M)])
    df = ([('df_l1', M), ('df_c', M), ('df_ctxslot', M),
           ('df_ctx_pos', rows * M), ('df_ctx_phys_slots', rows * M),
           ('df_total_lens', M), ('df_query_slots', rows * M)]
          if block_draft else [])
    i64 = ([('chain_tokens', M)] + chain
           + [('v_pos', rows * M), ('v_slots', rows * M),
              ('v_cu_k', M + 1), ('ctopks', M), ('v_topks', rows * M), ('btables', M * W),
              ('v_ctx_lens', rows * M),
              ('v_btables_exp', rows * M * W if host_expanded_tables else 0)]
           + df
           + ([] if block_draft else [('chain_cu_k', k * (M + 1))]))
    f32 = [('ctemps', M), ('ctopps', M), ('v_temps', rows * M), ('v_topps', rows * M)]
    return i64, f32


@torch.inference_mode()
def pad_decode_meta(blob: MetaBlob, n: int, bucket: int, *,
                    pad_block: int, pad_slot: int, pad_ctx: int) -> None:
    M = blob.size('ids')
    W = blob.size('bt') // M
    ids_v = blob.view_i64('ids')
    pos_v = blob.view_i64('pos')
    ctx_v = blob.view_i64('ctx')
    ctx_cu_v = blob.view_i64('ctx_cu')
    slots_v = blob.view_i64('slots')
    bt = blob.view_i64('bt', (M, W))
    if n < bucket:
        slots_v[n:bucket].fill_(pad_slot)
        ctx_v[n:bucket].fill_(pad_ctx)
        ids_v[n:bucket].zero_()
        pos_v[n:bucket].zero_()
        bt[n:, :].fill_(pad_block)
        ctx_cu_v[n + 1:bucket + 1].fill_(ctx_cu_v[n])
    else:
        ctx_cu_v[bucket + 1:].zero_()


@torch.inference_mode()
def reset_spec_padding(
    blob: MetaBlob, n: int, bucket: int, *, spec_num_tokens: int, block_draft: bool,
    block_size: int, pad_block: int, pad_slot: int, pad_ctx: int,
    pad_cumulative: bool, host_expanded_tables: bool, dflash_paged: bool,
    has_ring: bool, ring_capacity: int, df_pad_ctx_slot: int, df_query_rows: int,
) -> None:
    if n >= bucket:
        return
    rows = spec_num_tokens + 1
    k = spec_num_tokens
    M = blob.size('chain_tokens')
    W = blob.size('btables') // M
    slots = blob.view_i64('v_slots', (M, rows))
    contexts = blob.view_i64('v_ctx_lens', (M, rows))
    if block_draft:
        pad_slots = (torch.arange(pad_block * block_size,
                                  pad_block * block_size + rows,
                                  dtype=torch.int64, device="cpu")
                     if pad_block >= 0 else
                     torch.full((rows,), -1, dtype=torch.int64, device="cpu"))
        positions = torch.arange(rows, dtype=torch.int64, device="cpu")
        slots[n:] = pad_slots
        contexts[n:] = positions + 1
        blob.view_i64('v_pos', (M, rows))[n:] = positions
        blob.view_i64('df_ctx_pos', (M, rows))[n:] = positions
        if dflash_paged:
            draft_pad_slots = pad_slots
            if has_ring:
                draft_pad_slots = positions + df_pad_ctx_slot * ring_capacity
                blob.view_i64('df_query_slots', (M, rows))[n:] = draft_pad_slots
            blob.view_i64('df_ctx_phys_slots', (M, rows))[n:] = draft_pad_slots
        else:
            blob.view_i64('df_ctx_phys_slots', (M, rows))[n:].fill_(df_pad_ctx_slot)
        blob.view_i64('df_l1')[n:].zero_()
        blob.view_i64('df_c')[n:].zero_()
        blob.view_i64('df_ctxslot')[n:].fill_(df_pad_ctx_slot)
        blob.view_i64('df_total_lens')[n:].fill_(df_query_rows)
    else:
        slots[n:].fill_(pad_slot)
        contexts[n:].fill_(pad_ctx)
        if blob.has('chain_slots'):
            blob.view_i64('chain_pos', (k, M))[:, n:].fill_(-1)
            blob.view_i64('chain_ctxlen', (k, M))[:, n:].fill_(pad_ctx)
            blob.view_i64('chain_slots', (k, M))[:, n:].fill_(pad_slot)
    cu_k = blob.view_i64('v_cu_k')
    if block_draft and pad_cumulative:
        cu_k[n + 1:] = cu_k[n] + torch.arange(
            1, M - n + 1, dtype=torch.int64, device="cpu") * rows
    else:
        cu_k[n + 1:] = cu_k[n]
    blob.view_i64('btables', (M, W))[n:].fill_(pad_block)
    if host_expanded_tables:
        blob.view_i64('v_btables_exp', (M, rows, W))[n:].fill_(pad_block)
