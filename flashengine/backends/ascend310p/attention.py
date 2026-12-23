"""Ascend 310P 注意力算子实现：FlashAttention、PA、SplitFuse 与 DFlash。

方法通过 Mixin 组成后端实例，共享后端初始化好的能力位和缓冲；不改变算子顺序。
"""

import os

import torch

from flashengine.backends.base import VerifyAttentionPolicy
from flashengine.utils.pinned import PIN_MEMORY as _PIN_MEMORY
from flashengine.backends.ascend310p.common import (
    _COMPRESSED_MASK_SEQ_LEN, _DFLASH_MASK_CACHE_BYTES, _MASK_CACHE_BYTES,
    _MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION,
    _MASK_TYPE_NORM_COMPRESS_SELF_ATTENTION,
    _PAGED_ATTENTION_COMPRESSED_MASK_VALUE, _acl_format_nz, _bucket_mask_len,
    _is_capturing, _lru_get, _lru_put, _torch_npu,
)


class Ascend310PAttentionMixin:

    def _dflash_noncausal_mask(self, query_tokens: int, max_seq_len: int, device):
        cache = self._dflash_mask
        key = (query_tokens, max_seq_len, str(device), self._splitfuse_v2 is not None)
        if _is_capturing() or self._graph_context():
            self._dflash_mask_pinned.add(key)
        mask = _lru_get(cache, key)
        if mask is not None:
            return mask
        if self._splitfuse_v2 is not None:
            mask = torch.zeros(
                (_COMPRESSED_MASK_SEQ_LEN, _COMPRESSED_MASK_SEQ_LEN),
                dtype=torch.float16,
                device=device,
            )
        else:
            mask_nd = torch.zeros(
                (query_tokens, max_seq_len), dtype=torch.float16, device=device
            )
            mask = self._nd_to_nz_spec(mask_nd)
        _lru_put(cache, key, mask, _DFLASH_MASK_CACHE_BYTES,
                 pinned=self._dflash_mask_pinned)
        return mask
    def dflash_legacy_page_limit(self, page_size, causal, window):
        if not causal and window is None and self._splitfuse_v2 is not None:
            return None
        # Conservative bound for the legacy 310P kernel. The validated window
        # is independent of the model's positional limit and the size of its KV pool.
        return min(4096, 65536 // page_size)
    def prepare_dflash_paged_window(
        self, block_tables, lengths, rows, page_size, pad_block, causal, window,
        device, buffers=None, *, graph_pages=None,
    ):
        # Keep the first partial page and mask its expired keys per query row.
        # The query's RoPE positions still refer to the original logical sequence.
        limit = self.dflash_legacy_page_limit(page_size, causal, window)
        starts = (torch.zeros_like(lengths) if window is None else
                  (lengths - rows - window + 1).clamp_min(0) // page_size)
        rel_lengths = lengths - starts * page_size
        needed = (int(rel_lengths.max()) + page_size - 1) // page_size
        width_pages = needed if graph_pages is None else min(graph_pages, block_tables.size(1))
        if graph_pages is not None and window is not None:
            width_pages = min(width_pages, (window + rows + 2 * page_size - 3) // page_size)
        if (not 0 < needed <= width_pages <= limit
                or bool((lengths < rows).any())
                or bool((lengths > block_tables.size(1) * page_size).any())):
            raise ValueError(
                f"Invalid legacy DFlash metadata: need {needed} pages, "
                f"table width {width_pages}, limit {limit}, query rows {rows}"
            )
        cols = torch.arange(width_pages, device="cpu") + starts[:, None]
        valid_pages = (cols < block_tables.size(1)) & (
            (cols - starts[:, None]) * page_size < rel_lengths[:, None])
        table = block_tables.gather(1, cols.clamp_max(block_tables.size(1) - 1))
        table = table.masked_fill(~valid_pages, pad_block).to(torch.int32)
        width = width_pages * page_size
        static_mask = not causal and window is None
        mask_cache = getattr(self, "_draft_window_mask_keys", None)
        if mask_cache is None:
            mask_cache = self._draft_window_mask_keys = {}
        if static_mask:
            mask = (buffers[2] if buffers is not None else
                    self._dflash_noncausal_mask(lengths.numel() * rows, width, device))
        else:
            # 滑窗/因果 draft mask 只取决于相对长度；稳态上下文下相对长度仅按
            # page 周期重复。缓存已 cast 到设备 NZ 的模板，免去每轮 CPU 重建 +
            # H2D + npu_format_cast（310P 实测占 round host 元数据大头）。
            mask_key = (causal, window, width, rows, tuple(rel_lengths.tolist()))
            cached = mask_cache.get(id(buffers[2])) if buffers is not None else None
            same_mask = cached is not None and cached[0]() is buffers[2] and cached[1] == mask_key
            if same_mask:
                mask = buffers[2]
            else:
                templates = getattr(self, "_dflash_legacy_mask_templates", None)
                if templates is None:
                    templates = self._dflash_legacy_mask_templates = {}
                mask = templates.get(mask_key)
                if mask is None:
                    from flashengine.speculative.draft_ring import legacy_window_mask_nz
                    mask = self._cast_legacy_mask(
                        legacy_window_mask_nz(rel_lengths, rows, width, causal, window), device)
                    if len(templates) >= 64:
                        templates.clear()
                    templates[mask_key] = mask
        rel_lengths = rel_lengths.to(torch.int32)
        if buffers is None:
            return table.to(device), rel_lengths.to(device), (
                mask if static_mask else mask.clone())
        tables_npu, lengths_npu, mask_npu = buffers
        tables_npu.copy_(table)
        lengths_npu.copy_(rel_lengths)
        if not static_mask and not same_mask:
            mask_npu.copy_(mask)
        if not static_mask:
            import weakref
            # Drop dead graph buffers rather than retaining a growing id map.
            for key in [key for key, (ref, _) in mask_cache.items() if ref() is None]:
                mask_cache.pop(key, None)
            mask_cache[id(mask_npu)] = (weakref.ref(mask_npu), mask_key)
        return buffers
    def dflash_paged_attention(
        self,
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        rows: int,
        scale: float,
        max_seq_len: int,
        mask=None,
    ):
        if not self.supports_dflash_paged:
            raise RuntimeError("310P DFlash paged attention requires SplitFuse")
        num_reqs = context_lens.numel()
        qlens = getattr(self, "_dflash_qlens", None)
        if qlens is None:
            self._dflash_qlens = {}
            qlens = self._dflash_qlens
        qkey = (num_reqs, rows)
        qlens_cpu = qlens.get(qkey)
        if qlens_cpu is None:
            qlens_cpu = torch.full(
                (num_reqs,), rows, dtype=torch.int32, device="cpu", pin_memory=_PIN_MEMORY
            )
            qlens[qkey] = qlens_cpu
        if block_tables.dtype != torch.int32 or context_lens.dtype != torch.int32:
            raise TypeError(
                "310P DFlash graph metadata must be preallocated as int32 "
                f"(block_tables={block_tables.dtype}, context_lens={context_lens.dtype})"
            )
        if not block_tables.is_contiguous() or not context_lens.is_contiguous():
            raise ValueError("310P DFlash graph metadata must be contiguous")
        use_v2 = mask is None and self._splitfuse_v2 is not None
        if mask is None:
            mask = self._dflash_noncausal_mask(q.shape[0], max_seq_len, q.device)
        return self._splitfuse_attention(q, k_cache, v_cache, block_tables,
                                         context_lens, qlens_cpu, scale, mask, use_v2)
    def _splitfuse_attention(self, q, k_cache, v_cache, tables, lengths, qlens,
                             scale, mask, compressed):
        tokens, heads, dim = q.shape
        out = self._get_decode_out(tokens, heads, dim, q.dtype, q.device)
        args = dict(query=q, key_cache=k_cache, value_cache=v_cache, mask=mask,
                    block_table=tables, seq_len=qlens, context_lens=lengths,
                    num_kv_heads=k_cache.shape[1] * 16 // dim, num_heads=heads,
                    scale_value=scale, out=out)
        if compressed:
            self._splitfuse_v2(**args, mask_type=_MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION)
        else:
            self._splitfuse_legacy(**args)
        return out

    def dense_noncausal_attention(self, q, k, v, mask, scale: float):
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v)
    def prefill_attention(self, q, k, v, context, scale):
        seq_lens = context.host_seq_lens_q
        if seq_lens is None:
            seq_lens = (context.cu_seqlens_q[1:] - context.cu_seqlens_q[:-1]).to(
                device="cpu", dtype=torch.int32
            )
        seq_lens = seq_lens.to(device="cpu", dtype=torch.int32).contiguous()
        real_tokens = q.shape[0]
        num_heads, head_dim = q.shape[-2], q.shape[-1]
        num_kv_heads = k.shape[-2]
        aligned = (real_tokens + 15) // 16 * 16
        if aligned != real_tokens:
            pad = aligned - real_tokens
            q_a = torch.zeros((aligned, num_heads, head_dim), dtype=q.dtype, device=q.device)
            k_a = torch.zeros((aligned, num_kv_heads, head_dim), dtype=k.dtype, device=k.device)
            v_a = torch.zeros((aligned, num_kv_heads, head_dim), dtype=v.dtype, device=v.device)
            q_a[:real_tokens].copy_(q)
            k_a[:real_tokens].copy_(k)
            v_a[:real_tokens].copy_(v)
            q, k, v = q_a, k_a, v_a
            seq_lens = seq_lens.clone()
            seq_lens[-1] += pad

        flash_op = os.getenv("FLASHENGINE_310P_FLASH_OP", "auto").lower()
        if flash_op not in {"auto", "v3", "legacy"}:
            raise ValueError(
                "FLASHENGINE_310P_FLASH_OP must be auto/v3/legacy, got " + flash_op)
        out = torch.empty((q.shape[0], num_heads, head_dim), dtype=q.dtype, device=q.device)
        if flash_op == "v3" or (flash_op == "auto" and self._compressed_mask_supported):
            self._flash_v3(q, k, v, seq_lens, scale, num_heads, num_kv_heads, out)
        else:
            self._flash_legacy(q, k, v, seq_lens, context, scale, num_heads, num_kv_heads, out)
        return out[:real_tokens]
    def _forward_meta(self, context, kind, build):
        scratch = context.attn_scratch
        if scratch is None:
            scratch = context.attn_scratch = {}
        item = scratch.get(kind)
        if item is None:
            item = scratch[kind] = build()
        return item
    def verify_policy(self, config):
        from flashengine.speculative.graph_policy import ascend_graph_page_budget
        block = config.spec_is_block_draft
        # Auto 优先使用多 query SplitFuse-v2 验证（TP>1 同样适用：TP 只切 KV
        # head，各 rank 共享 request 级 block table/context lens，避免 per-query
        # PA 在长上下文下把 KV 重复读 16 份）。运行时没有 SplitFuse-v2、或显式
        # 指定 FLASHENGINE_310P_VERIFY_ATTENTION=pa 时，才回退逐 query PA。
        multi = block and self.supports_spec_multiquery_verify
        pages = (ascend_graph_page_budget(
            config.max_model_len, config.kvcache_block_size, legacy=not multi,
            override=os.getenv("FLASHENGINE_310P_SPEC_GRAPH_MAX_CONTEXT"))
            if block else None)
        return VerifyAttentionPolicy(
            kernel="splitfuse" if multi else "pa",
            per_query=not multi, device_expand=block and not multi,
            graph_pages=pages, compact_eager_tables=True,
            pad_cumulative=block,
        )
    def verify_attention(self, q, k_cache, v_cache, context, scale):
        if context.spec_verify_kernel == "splitfuse":
            return self._spec_verify_splitfuse(q, k_cache, v_cache, context, scale)
        # Legacy PA consumes one full-history causal length and page table
        # per query. Expansion is prepared once per round by the runner.
        return self._run_paged_attention(
            q, k_cache, v_cache, context.block_tables,
            context.context_lens.contiguous(), scale)
    def _spec_verify_splitfuse(self, q, k_cache, v_cache, context, scale):
        # Target Verify is causal and uses full history, never the draft ring.
        # CPU qlengths are fixed per graph bucket; dynamic KV lengths and
        # block tables are device tensors with stable graph addresses.
        rows = context.spec_verify_rows
        lengths = context.context_lens
        tables = context.block_tables
        batch = lengths.numel()
        if (rows <= 0 or batch * rows != q.shape[0] or tables.shape[0] != batch
                or lengths.dtype != torch.int32 or tables.dtype != torch.int32
                or not lengths.is_contiguous() or not tables.is_contiguous()):
            raise ValueError("Invalid fixed-width 310P target verify metadata")
        cache = getattr(self, "_spec_verify_qlens", None)
        if cache is None:
            cache = self._spec_verify_qlens = {}
        key = (batch, rows)
        if key not in cache:
            cache[key] = torch.full((batch,), rows, dtype=torch.int32, device="cpu")
        return self._splitfuse_attention(
            q, k_cache, v_cache, tables, lengths, cache[key], scale,
            self._compressed_splitfuse_mask(q.device), True)
    def paged_context_attention(self, q, k_cache, v_cache, context, scale):
        cl = context.context_lens
        bt = context.block_tables
        if (cl is not None and bt is not None
                and cl.shape[0] == q.shape[0] and bt.shape[0] == q.shape[0]):
            if cl.dtype != torch.int32:
                cl = cl.to(dtype=torch.int32)
            return self._run_paged_attention(q, k_cache, v_cache, bt, cl.contiguous(), scale)
        if self.supports_splitfuse:
            context.splitfuse_used = True
            return self._run_splitfuse(q, k_cache, v_cache, context, scale)
        block_table, context_lens = self._forward_meta(
            context, "expanded_pa_meta",
            lambda: self._build_expanded_pa_meta(context, q))
        return self._run_paged_attention(q, k_cache, v_cache, block_table, context_lens, scale)
    def _build_expanded_pa_meta(self, context, q):
        bt = context.block_tables
        n = bt.shape[0]
        qlens = context.cu_seqlens_q[1:] - context.cu_seqlens_q[:-1]
        if q.shape[0] % n or not bool(torch.all(qlens == qlens[0]).item()):
            raise RuntimeError(
                "310P variable-length paged prefill requires "
                "_npu_paged_attention_splitfuse(_v2)"
            )
        rows = int(qlens[0].item())
        seq_ids, j = self._paged_expand_ids(n, rows, q.device)
        kv_lens = (context.cu_seqlens_k[1:] - context.cu_seqlens_k[:-1]).to(dtype=torch.int32)
        context_lens = (kv_lens[seq_ids] - rows + j + 1).to(torch.int32).clamp_min_(1).contiguous()
        return bt.index_select(0, seq_ids).contiguous(), context_lens
    def _run_splitfuse(self, q, k_cache, v_cache, context, scale):
        qlens, lengths, tables = self._forward_meta(
            context, "splitfuse_meta",
            lambda: self._build_splitfuse_meta(context, q.device))
        compressed = self._splitfuse_v2 is not None
        mask = (self._compressed_splitfuse_mask(q.device) if compressed else
                self._forward_meta(context, "splitfuse_legacy_mask",
                    lambda: self._build_splitfuse_legacy_mask(qlens, lengths)))
        return self._splitfuse_attention(q, k_cache, v_cache, tables, lengths,
                                         qlens, scale, mask, compressed)
    def _build_splitfuse_meta(self, context, device):
        qlens = (context.cu_seqlens_q[1:] - context.cu_seqlens_q[:-1]).to(
            device="cpu", dtype=torch.int32
        ).contiguous()
        context_lens = (context.cu_seqlens_k[1:] - context.cu_seqlens_k[:-1]).to(
            device=device, dtype=torch.int32, non_blocking=True
        ).contiguous()
        tables = context.block_tables
        if self._splitfuse_v2 is None:
            # The scheduler reserves the entire prompt, but only the pages up
            # to this prefill chunk's end are addressable by the legacy kernel.
            width = (context.max_seqlen_k + context.block_size - 1) // context.block_size
            tables = tables[:, :width]
        return qlens, context_lens, tables.to(dtype=torch.int32).contiguous()
    def _build_splitfuse_legacy_mask(self, qlens, context_lens):
        qlens_list = qlens.tolist()
        context_lens_list = context_lens.to(device="cpu").tolist()
        positions = torch.tensor([
            pos
            for qlen, context_len in zip(qlens_list, context_lens_list)
            for pos in range(context_len - qlen, context_len)
        ], dtype=torch.int32, device="cpu")
        width = _bucket_mask_len(max(context_lens_list))
        from flashengine.speculative.draft_ring import legacy_mask_nz
        return self._cast_legacy_mask(legacy_mask_nz(positions, width), context_lens.device)
    def _cast_legacy_mask(self, mask, device):
        if torch.device(device).type == "cpu":
            return mask.to(device)
        return _torch_npu().npu_format_cast(mask.to(device), _acl_format_nz())
    def _paged_expand_ids(self, n, rows, device):
        cache = getattr(self, '_pa_expand', None)
        if cache is None:
            self._pa_expand = {}
            cache = self._pa_expand
        key = (n, rows, str(device))
        hit = cache.get(key)
        if hit is None:
            seq_ids = torch.arange(n, device=device, dtype=torch.int64).repeat_interleave(rows)
            j = torch.arange(rows, device=device, dtype=torch.int32).repeat(n)
            hit = (seq_ids, j)
            cache[key] = hit
        return hit
    def decode_attention(self, q, k_cache, v_cache, context, scale):
        out = self._run_paged_attention(
            q, k_cache, v_cache, context.block_tables, context.context_lens, scale,
        )
        return out.unsqueeze(1)
    def _run_paged_attention(self, q, k_cache, v_cache, block_table, context_lens, scale):
        tn = _torch_npu()
        bs, num_heads, head_dim = q.shape
        hidden = k_cache.shape[1] * 16
        num_kv_heads = hidden // head_dim
        out = self._get_decode_out(bs, num_heads, head_dim, q.dtype, q.device)
        from flashengine.backends.ascend310p.aclgraph_attn import (
            capture_paged_attention,
            is_attn_capturing,
            supports_pa_graph_update,
        )
        if is_attn_capturing() and supports_pa_graph_update():
            capture_paged_attention(
                query=q,
                key_cache=k_cache,
                value_cache=v_cache,
                num_kv_heads=num_kv_heads,
                num_heads=num_heads,
                scale=scale,
                block_table=block_table,
                context_lens=context_lens,
                out=out,
            )
            return out
        tn._npu_paged_attention(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            num_kv_heads=num_kv_heads,
            num_heads=num_heads,
            scale_value=scale,
            block_table=block_table,
            context_lens=context_lens,
            out=out,
        )
        return out
    def _get_decode_out(self, bs, num_heads, head_dim, dtype, device):
        from flashengine.utils.context import get_context
        context = get_context()
        if context.is_prefill:
            # prefill 不参与 decode 图捕获：所有层共用一张最大预算缓冲。
            # 输出被 o_proj 消费后才进入下一层，流顺序保证不会提前覆盖。
            key = (num_heads, head_dim, dtype, str(device))
            rows = max(int(bs), self._prefill_out_rows)
            buf = self._prefill_out.get(key)
            if buf is None or buf.shape[0] < rows:
                old = buf
                buf = torch.empty((rows, num_heads, head_dim),
                                  dtype=dtype, device=device)
                self._prefill_out[key] = buf
                if old is not None:
                    # 极端情况下扩容：旧缓冲可能仍在 in-flight，保活到同步点。
                    self._prefill_out_retired.append(old)
            return buf[:bs]

        # decode：每个图桶/并发数一张固定缓冲，地址会被 NPUGraph 捕获，
        # 因此只增不减，绝不淘汰。桶数由 max_num_seqs 决定，天然有界。
        key = (bs, num_heads, head_dim, dtype, str(device))
        buf = self._decode_out.get(key)
        if buf is None:
            buf = torch.empty((bs, num_heads, head_dim), dtype=dtype, device=device)
            self._decode_out[key] = buf
        return buf
    def _causal_mask_nz(self, max_seq_len, device):
        seq_len = _bucket_mask_len(max_seq_len)
        if _is_capturing() or self._graph_context():
            self._nz_mask_pinned.add(seq_len)
        cached = _lru_get(self._nz_mask, seq_len)
        if cached is not None:
            return cached
        tn = _torch_npu()
        aligned = (seq_len + 15) // 16 * 16
        mask_nd = torch.zeros((aligned, aligned), dtype=torch.float16, device=device)
        upper = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )
        mask_nd[:seq_len, :seq_len].masked_fill_(upper, float("-inf"))
        mask = mask_nd.reshape(1, aligned, aligned // 16, 16).permute(0, 2, 1, 3).contiguous()
        mask = tn.npu_format_cast(mask, _acl_format_nz())
        _lru_put(self._nz_mask, seq_len, mask, _MASK_CACHE_BYTES,
                 pinned=self._nz_mask_pinned)
        return mask
    def _graph_context(self) -> bool:
        from flashengine.utils.context import get_context
        return bool(get_context().use_cuda_graph)
    def _causal_mask_nd(self, max_seq_len, device):
        seq_len = _bucket_mask_len(max_seq_len)
        if _is_capturing() or self._graph_context():
            self._nd_mask_pinned.add(seq_len)
        cached = _lru_get(self._nd_mask, seq_len)
        if cached is not None:
            return cached
        mask = torch.zeros((seq_len, seq_len), dtype=torch.float16, device=device)
        upper = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )
        mask.masked_fill_(upper, float("-inf"))
        _lru_put(self._nd_mask, seq_len, mask, _MASK_CACHE_BYTES,
                 pinned=self._nd_mask_pinned)
        return mask
    def _compressed_splitfuse_mask(self, device):
        key = str(device)
        cached = self._splitfuse_mask.get(key)
        if cached is None:
            cached = torch.triu(
                torch.ones(
                    (_COMPRESSED_MASK_SEQ_LEN, _COMPRESSED_MASK_SEQ_LEN),
                    dtype=torch.float16,
                    device=device,
                ),
                diagonal=1,
            ).mul_(_PAGED_ATTENTION_COMPRESSED_MASK_VALUE)
            self._splitfuse_mask[key] = cached
        return cached
    @staticmethod
    def _nd_to_nz_spec(mask):
        rows, cols = mask.shape
        rows_aligned = (rows + 15) // 16 * 16
        cols_aligned = (cols + 15) // 16 * 16
        padded = torch.zeros(
            (1, rows_aligned, cols_aligned), dtype=mask.dtype, device=mask.device
        )
        padded[0, :rows, :cols].copy_(mask)
        nz = padded.reshape(1, rows_aligned, cols_aligned // 16, 16)
        nz = nz.permute(0, 2, 1, 3).contiguous()
        return _torch_npu().npu_format_cast(nz, _acl_format_nz())
    def _flash_legacy(self, q, k, v, seq_lens, context, scale, num_heads, num_kv_heads, out):
        tn = _torch_npu()
        max_seq_len = max(
            int(context.max_context_len or 0),
            int(context.max_seqlen_k or 0),
            int(seq_lens.max().item()),
        )
        tn._npu_flash_attention(
            query=q,
            key=k,
            value=v,
            mask=self._causal_mask_nz(max_seq_len, q.device),
            seq_len=seq_lens,
            scale_value=scale,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            out=out,
        )
    def _flash_v3(self, q, k, v, seq_lens, scale, num_heads, num_kv_heads, out):
        if not self._compressed_mask_supported:
            raise RuntimeError(
                "FLASHENGINE_310P_FLASH_OP=v3 requires "
                "_npu_flash_attention_v3 and _npu_paged_attention_splitfuse_v2"
            )
        _torch_npu()._npu_flash_attention_v3(
            query=q,
            key=k,
            value=v,
            mask=self._causal_mask_nz(_COMPRESSED_MASK_SEQ_LEN, q.device),
            seq_len=seq_lens,
            scale_value=scale,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            mask_type=_MASK_TYPE_NORM_COMPRESS_SELF_ATTENTION,
            out=out,
        )
