"""投机 prefill/轮次执行与主机提交逻辑。"""

import time
from itertools import accumulate

import torch

from flashengine.engine.graph_meta import bucket_for
from flashengine.engine.sequence import Sequence
from flashengine.lora.context import clear_active_mask
from flashengine.utils.context import get_context, reset_context, set_context
from flashengine.utils.pinned import PIN_MEMORY as _PIN_MEMORY


class SpecDraftMixin:

    @torch.inference_mode()
    def _run_prefill_eagle(self, seqs: list[Sequence]) -> list[int]:
        assert self.rank == 0
        input_ids, positions = self.prepare_prefill(seqs)
        hidden, aux = self.model(input_ids, positions)
        logits = self.model.compute_logits(hidden)
        token_ids = self._sample_logits(logits, seqs, True)
        offsets = list(accumulate([0] + [seq.num_scheduled_tokens for seq in seqs]))
        seed = self.draft_model.project_aux(aux)
        shifted = []
        for i, seq in enumerate(seqs):
            off0, off1 = offsets[i], offsets[i + 1]
            prompt_end = seq.num_cached_tokens + seq.num_scheduled_tokens
            tail_token = (
                seq.token_ids[prompt_end]
                if prompt_end < seq.num_tokens
                else token_ids[i]
            )
            shifted.append(torch.cat([input_ids[off0 + 1:off1],
                                      input_ids.new_tensor(tail_token).view(1)]))
        self.draft_model.forward_prefill(positions, seed, torch.cat(shifted))
        self._record_prefill_cache_state(seqs)
        reset_context()
        for i, seq in enumerate(seqs):
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                self.spec_hidden[seq.seq_id] = aux[offsets[i + 1] - 1:offsets[i + 1]].clone()
                seq.spec_cold = True
        return token_ids

    def _record_spec_acceptance(self, result):
        stats = self.spec_accept_stats
        for tokens in result:
            accepted = len(tokens) - 1
            stats["rounds"] += 1
            stats["committed"] += len(tokens)
            stats["accepted"] += accepted
            for position in range(accepted):
                stats["positions"][position] += 1

    def _bucket_for_spec(self, batch_size):
        return bucket_for(self.spec_graph_bs, batch_size)

    @torch.inference_mode()
    def context_limited_spec_round(self, seqs):
        # 固定宽度 verify 不应越过窗口；剩余不足一整轮时只消费当前 anchor。
        try:
            self._set_lora_indices(seqs, False, len(seqs))
            ids, positions = self.prepare_decode(seqs)
            if self.state_runtime:
                get_context().gdn_host_slots = tuple(
                    self.state_runtime.get_slot(seq) for seq in seqs)
            hidden, _ = self.model(ids, positions)
            logits = self.model.compute_logits(hidden)
            tokens = self._sample_logits(logits, seqs)
        finally:
            reset_context()
            clear_active_mask()
        result = [[token] for token in tokens]
        within_draft_limit = [tokens for seq, tokens in zip(seqs, result)
                              if not getattr(seq, "draft_page_limit_reached", False)]
        self._record_spec_acceptance(within_draft_limit)
        self.spec_graph_stats["eager_rounds"] += 1
        self.spec_graph_stats["context_limited_rounds"] += bool(within_draft_limit)
        self.spec_graph_stats["draft_page_limit_rounds"] += len(result) - len(within_draft_limit)
        return result

    def _fill_spec_meta(self, seqs):
        # The host blob is CPU/pinned memory. NumPy views avoid a tiny torch
        # dispatch per scalar while preserving the same backing addresses.
        blob = self._sblob
        rows, M, W = self.config.spec_num_tokens + 1, self._pin_M, self._pin_W
        n = len(seqs)
        def iv(name, shape=None):
            return blob.view_i64(name, shape).numpy()
        def fv(name, shape=None):
            return blob.view_f32(name, shape).numpy()
        tokens, topks = iv("chain_tokens"), iv("ctopks")
        temps, topps = fv("ctemps"), fv("ctopps")
        pos, slots = iv("v_pos", (M, rows)), iv("v_slots", (M, rows))
        vtemps, vtopps = fv("v_temps", (M, rows)), fv("v_topps", (M, rows))
        vtopks = iv("v_topks", (M, rows))
        cu, ctx = iv("v_cu_k"), iv("v_ctx_lens", (M, rows))
        tables = iv("btables", (M, W))
        expanded = iv("v_btables_exp", (M, rows, W)) if self._host_expanded_verify_tables() else None
        vocab, dvocab = self.config.model_config.vocab_size, self.draft_config.draft_vocab_size
        pad = self._graph_pad_block()
        chain = None
        if not self.config.spec_is_block_draft:
            k = rows - 1
            chain = [iv(name, (k, M)) for name in
                     ("chain_pos", "chain_ctxlen", "chain_slots")]
        total = 0
        cu[0] = 0
        for i, seq in enumerate(seqs):
            length = len(seq)
            tokens[i] = seq.last_token
            topks[i] = seq.top_k if 0 < seq.top_k < dvocab else dvocab
            temps[i] = seq.temperature
            topps[i] = seq.top_p
            positions = range(length - 1, length - 1 + rows)
            pos[i] = list(positions)
            slots[i] = [self._slot_of(seq, p) for p in positions]
            vtemps[i].fill(seq.temperature)
            vtopps[i].fill(seq.top_p)
            vtopks[i].fill(seq.top_k if seq.top_k > 0 else vocab)
            ctx[i] = list(range(length, length + rows))
            if chain is not None:
                cp, cc, cs = chain
                for step in range(1, rows - 1):
                    p = length + step - 2
                    cp[step, i], cc[step, i] = p, p + 1
                    cs[step, i] = self._slot_of(seq, p)
            total += length + rows - 1
            cu[i + 1] = total
            table = seq.block_table
            tables[i, :len(table)] = table
            tables[i, len(table):].fill(pad)
            if expanded is not None:
                expanded[i] = tables[i]
        if self.word_filter is not None:
            self._sg['cstate'][:n].copy_(torch.tensor(
                [getattr(seq, "constraint_state", 0) for seq in seqs],
                dtype=torch.int64, device=self.device))
        return n

    def _load_spec_carry(self, seqs: list[Sequence], n: int):
        g = self._sg
        g['carry_seed'][:n] = torch.cat([self.spec_carry[seq.seq_id][0] for seq in seqs], dim=0)
        g['drafted_ids'][0][:n] = torch.tensor(
            [self.spec_carry[seq.seq_id][1] for seq in seqs], dtype=torch.int64)

    def _push_spec_meta(self):
        # 链式 decode 的累计长度在 host 展开，图内仅复制固定形状元数据。
        blob = self._sblob
        k, M = self.config.spec_num_tokens, self._pin_M
        if not self.config.spec_is_block_draft:
            lengths = blob.view_i64('chain_ctxlen', (k, M))
            cumulative = blob.view_i64('chain_cu_k', (k, M + 1))
            cumulative[:, 0] = 0
            torch.cumsum(lengths, dim=1, out=cumulative[:, 1:])
        self._sblob.h2d()

    def _readback_tokens(self, tokens):
        """Overlap immutable host preparation with the already enqueued round.

        Never allow a new graph replay or KV mutation before this readback
        completes. The event and pinned buffer are shared only by the runner
        thread, and only reused after the previous event has completed.
        """
        profile = self._host_profile_enabled
        if self._overlap_pending is None or not self._overlap_pending():
            if not profile:
                return tokens.tolist()
            t0 = time.perf_counter()
            self.backend.synchronize()
            t1 = time.perf_counter()
            out = tokens.tolist()
            t2 = time.perf_counter()
            self._profile_add(self._readback_profile_stats, "device_wait", (t1 - t0) * 1000)
            self._profile_add(self._readback_profile_stats, "tolist", (t2 - t1) * 1000)
            return out
        if not _PIN_MEMORY:
            if not profile:
                self._overlap_host()
                return tokens.tolist()
            t0 = time.perf_counter()
            self._overlap_host()
            t1 = time.perf_counter()
            self.backend.synchronize()
            t2 = time.perf_counter()
            out = tokens.tolist()
            t3 = time.perf_counter()
            self._profile_add(self._readback_profile_stats, "overlap_host", (t1 - t0) * 1000)
            self._profile_add(self._readback_profile_stats, "device_wait", (t2 - t1) * 1000)
            self._profile_add(self._readback_profile_stats, "tolist", (t3 - t2) * 1000)
            return out
        key = (tuple(tokens.shape), tokens.dtype)
        host = self._readback_host.get(key)
        if host is None:
            host = torch.empty(tokens.shape, dtype=tokens.dtype,
                               device="cpu", pin_memory=True)
            self._readback_host[key] = host
        if self._readback_event is None:
            self._readback_event = self.backend.new_readback_event()
        if not profile:
            host.copy_(tokens, non_blocking=True)
            self._readback_event.record()
            try:
                self._overlap_host()
            finally:
                self._readback_event.synchronize()
            return host.tolist()
        t0 = time.perf_counter()
        host.copy_(tokens, non_blocking=True)
        self._readback_event.record()
        t1 = time.perf_counter()
        self._overlap_host()
        t2 = time.perf_counter()
        self._readback_event.synchronize()
        t3 = time.perf_counter()
        out = host.tolist()
        t4 = time.perf_counter()
        self._profile_add(self._readback_profile_stats, "queue_copy", (t1 - t0) * 1000)
        self._profile_add(self._readback_profile_stats, "overlap_host", (t2 - t1) * 1000)
        self._profile_add(self._readback_profile_stats, "device_wait", (t3 - t2) * 1000)
        self._profile_add(self._readback_profile_stats, "tolist", (t4 - t3) * 1000)
        return out

    def _readback_spec_commit(self, seqs: list[Sequence]) -> list[list[int]]:
        g = self._sg
        rows = self.config.spec_num_tokens + 1
        block_draft = self.config.spec_is_block_draft
        results = []
        profile = self._host_profile_enabled
        t_start = time.perf_counter() if profile else 0.0
        # Stable per-request staging is queued before the token readback,
        # so host commit never launches a fresh variable-size device clone.
        if block_draft:
            for i, seq in enumerate(seqs):
                source = g['v_aux'][i * rows:(i + 1) * rows]
                buf = self.block_draft_state.pending_buffer(seq.seq_id, source)
                buf.copy_(source)
        if profile:
            t_stage = time.perf_counter()
            self._profile_add(self._readback_profile_stats, "stage_copy",
                              (t_stage - t_start) * 1000)
        row_list = self._readback_tokens(g['commit_buf'][:len(seqs)])
        if profile:
            t_read1 = time.perf_counter()
        for i, (seq, row) in enumerate(zip(seqs, row_list)):
            count = row[rows]
            seq._verified_end = len(seq) - 1 + count
            seq._verified_row = i
            results.append(row[:count])
            base = i * rows
            if block_draft:
                self.block_draft_state.publish_pending(seq.seq_id, count)
            else:
                self.spec_carry[seq.seq_id] = (g['carry_seed'][i:i + 1].clone(), row[rows + 1])
                self.spec_hidden[seq.seq_id] = g['v_aux'][base + count - 1:base + count].clone()
            seq.num_scheduled_tokens = 0
        if block_draft and self.state_runtime and not self.state_runtime.device_commit:
            self.state_runtime.commit_verify(seqs, [len(tokens) for tokens in results])
        if profile:
            self._profile_add(self._readback_profile_stats, "commit_host",
                              (time.perf_counter() - t_read1) * 1000)
        return results

    @torch.inference_mode()
    def _spec_round_eager(self, seqs: list[Sequence]) -> list[list[int]]:
        assert self.rank == 0
        n = len(seqs)
        if n == 0:
            return []
        self.spec_graph_stats["eager_rounds"] += 1
        lens = [len(seq) for seq in seqs]

        draft_vocab = self.draft_config.draft_vocab_size
        temperatures = torch.tensor(
            [seq.temperature for seq in seqs],
            dtype=torch.float32,
            device="cpu",
            pin_memory=_PIN_MEMORY,
        ).to(self.device, non_blocking=True)
        top_ps = torch.tensor(
            [seq.top_p for seq in seqs],
            dtype=torch.float32,
            device="cpu",
            pin_memory=_PIN_MEMORY,
        ).to(self.device, non_blocking=True)
        top_ks_draft = torch.tensor(
            [seq.top_k if 0 < seq.top_k < draft_vocab else draft_vocab for seq in seqs],
            dtype=torch.int64, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        h_seed = torch.cat([self.spec_hidden[seq.seq_id] for seq in seqs], dim=0)
        seed = self.draft_model.project_aux(h_seed)
        slot_dtype = self.backend.graph_slot_mapping_dtype()
        p = torch.tensor(
            [l - 2 for l in lens], dtype=torch.int64, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        ctx = torch.tensor(
            [l - 1 for l in lens], dtype=torch.int32, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        # 1D slot_indices（Ascend ATB 硬性要求；[n,1] 会 ReshapeAndCache setup failed）
        slots = torch.tensor(
            [self._slot_of(seq, l - 2) for seq, l in zip(seqs, lens)],
            dtype=slot_dtype,
            device="cpu",
            pin_memory=_PIN_MEMORY,
        ).to(self.device, non_blocking=True)
        tokens = torch.tensor(
            [seq.last_token for seq in seqs],
            dtype=torch.int64,
            device="cpu",
            pin_memory=_PIN_MEMORY,
        ).to(self.device, non_blocking=True)
        set_context(False, slot_mapping=slots, context_lens=ctx,
                    block_tables=self.prepare_block_tables(seqs),
                    max_context_len=self._ctx_bound(),
                    block_size=self.block_size)
        row_m_hidden, draft_logits = self.draft_model.forward_decode(p, seed, tokens)
        row_m_hidden = row_m_hidden.clone()
        draft_ids = self.sampler.forward_native(draft_logits, temperatures, top_ps, top_ks_draft)
        draft1 = self.draft_model.map_to_target_ids(draft_ids)

        g = self._sg
        g['carry_seed'][:n] = seed
        g['drafted_ids'][0][:n] = draft1

        self._fill_spec_meta(seqs)
        self._push_spec_meta()
        self._sg_round(n, use_cuda_graph=False, seqs=seqs)
        results = self._readback_spec_commit(seqs)
        for i, seq in enumerate(seqs):
            self.spec_carry[seq.seq_id] = (row_m_hidden[i:i + 1], draft1[i].item())
        reset_context()
        for seq in seqs:
            seq.spec_cold = False
        return results

    @torch.inference_mode()
    def _run_prefill_spec_block_draft(self, seqs: list[Sequence]) -> list[int]:
        assert self.rank == 0 or (self.world_size > 1 and self.config.spec_method == "dflash")
        profile = self._host_profile_enabled
        mark_t = time.perf_counter() if profile else 0.0
        input_ids, positions = self.prepare_prefill(seqs)
        if profile:
            mark_t = self._prefill_profile_mark("prepare_prefill", mark_t)
        hidden, aux = self.model(input_ids, positions)
        if profile:
            mark_t = self._prefill_profile_mark("target_forward", mark_t)
        if self.state_runtime:
            self.state_runtime.finish_prefill()
        if profile:
            mark_t = self._prefill_profile_mark("finish_prefill", mark_t)
        logits = self.model.compute_logits(hidden)
        token_ids = self._sample_logits(logits, seqs, True)
        if profile:
            mark_t = self._prefill_profile_mark("logits_sample", mark_t)
        self._record_prefill_cache_state(seqs)
        reset_context()
        if profile:
            mark_t = self._prefill_profile_mark("prefill_meta", mark_t)
        offsets = list(accumulate([0] + [seq.num_scheduled_tokens for seq in seqs]))
        if self._df_ring is not None:
            # Restore all admitted prefixes before inserting any new snapshots.
            # Otherwise a large prefill for the first request can evict a
            # snapshot already promised to another request in this batch.
            for seq in seqs:
                if self.draft_prefix_cache.was_restored(seq.seq_id):
                    continue
                if self.dflash_paged and not seq.block_table:
                    continue
                slot = self.block_draft_state.slot_for(seq.seq_id)
                self.draft_prefix_cache.restore(seq, slot)
                self.draft_prefix_cache.mark_restored(seq.seq_id)
        for i, seq in enumerate(seqs):
            if (self.dflash_paged
                    and (not seq.block_table
                         or not self.draft_model.layers[0].self_attn.k_cache.numel())):
                self.block_draft_state.set_pending(seq.seq_id, None)
                continue
            slot = self.block_draft_state.slot_for(seq.seq_id)
            if not self.draft_prefix_cache.was_restored(seq.seq_id):
                self.draft_prefix_cache.restore(seq, slot)
                self.draft_prefix_cache.mark_restored(seq.seq_id)
            p0, p1 = offsets[i], offsets[i + 1]
            if self._df_ring is not None:
                start = seq.num_cached_tokens
                end = start + p1 - p0
                self.draft_prefix_cache.save_ring_aux(seq, aux[p0:p1])
                # Project only the tail that can still be observed after this
                # chunk. No duplicate modulo destinations even for long prefill.
                trim = max(0, self._df_ring.prefix_start(end) - start)
                self.draft_prefix_cache.project_ring_context(
                    aux[p0 + trim:p1], positions[p0 + trim:p1],
                    slot, start + trim)
                if end == seq.num_tokens:
                    self.block_draft_state.set_pending(seq.seq_id, None)
                continue
            if self.dflash_paged:
                start = seq.num_cached_tokens
                context_slots = torch.tensor(
                    [self._slot_of(seq, p) for p in range(start, start + (p1 - p0))],
                    dtype=self.backend.graph_slot_mapping_dtype(),
                    device="cpu",
                    pin_memory=_PIN_MEMORY,
                ).to(self.device, non_blocking=True)
            else:
                context_slots = torch.full(
                    (p1 - p0,), slot, dtype=torch.int64, device=self.device
                )
            self.draft_model.project_context_kv(
                aux[p0:p1], positions[p0:p1],
                context_slots)
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                self.block_draft_state.set_pending(seq.seq_id, None)
        if profile:
            self._prefill_profile_mark("draft_project", mark_t)
        return token_ids

    @torch.inference_mode()
    def _df_round_eager(self, seqs: list[Sequence]) -> list[list[int]]:
        if not seqs:
            return []
        # 图外轮同样按上下文分桶：稠密草稿缓冲只需覆盖本批最长序列 + 本轮 k+1 行。
        need = max(len(seq) for seq in seqs) + self.config.spec_num_tokens
        self._df_ctx_active = need
        self._df_ctx_width = int(self._df_ctx_active or 0)
        self.spec_graph_stats['eager_rounds'] += 1
        profile = self._df_profile_enabled
        start = time.perf_counter() if profile else 0.
        size = self._fill_spec_meta(seqs)
        self._fill_df_meta(seqs)
        self._prepare_df_paged_windows(size, self._graph_pad_block(), graph=False)
        self._df_load_ctx_aux(seqs, size)
        self._push_spec_meta()
        metadata_ms = (time.perf_counter() - start) * 1000 if profile else 0.
        events = self._df_new_events()
        self._df_profile_events = events
        exec_t0 = time.perf_counter() if profile else 0.0
        try:
            self._sg_round(size, use_cuda_graph=False, seqs=seqs)
        finally:
            self._df_profile_events = None
        exec_ms = (time.perf_counter() - exec_t0) * 1000 if profile else 0.0
        start = time.perf_counter() if profile else 0.
        result = self._readback_spec_commit(seqs)
        self._df_profile_collect("eager", events, metadata_ms,
                                 (time.perf_counter() - start) * 1000 if profile else 0.,
                                 exec_host_ms=exec_ms)
        return result
