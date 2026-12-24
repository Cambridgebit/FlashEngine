"""投机图捕获/回放与共享验证执行逻辑。"""
import os
import time
import traceback
import torch
from flashengine.engine.graph_meta import (
    graph_buckets_for, refill_ids, reset_spec_padding,
)
from flashengine.engine.sequence import Sequence
from flashengine.lora.context import set_active_mask
from flashengine.utils.context import get_context, reset_context, set_context


class SpecGraphMixin:

    def _df_sample_from_anchor(self) -> bool:
        return self.draft_model.sample_from_anchor

    def _df_query_rows(self) -> int:
        return self.draft_model.query_rows(self.config.spec_num_tokens)

    def _spec_uniform_buffer(self, kind: str, bs: int, rows: int | None = None):
        """Fixed device uniform buffer captured by graph sampling.

        Returns (host, device) views; host is refreshed before every replay.
        """
        cache = self.__dict__.setdefault("_spec_uniform_buffers", {})
        key = (kind, bs)
        item = cache.get(key)
        if item is None:
            if rows is None:
                rows = bs * (self.config.spec_num_tokens if kind == "draft"
                             else self.config.spec_num_tokens + 1)
            host = torch.empty((rows, 1), dtype=torch.float32, device="cpu")
            host.fill_(0.5)
            dev = host.to(self.device)
            item = (host, dev)
            cache[key] = item
        return item

    def _refresh_spec_uniforms(self, bucket: int) -> None:
        cache = getattr(self, "_spec_uniform_buffers", None)
        if not cache:
            return
        for (_, bs), (host, dev) in cache.items():
            if bs == bucket:
                host.uniform_()
                dev.copy_(host, non_blocking=True)

    def _df_new_events(self, graph=False):
        if not self._df_profile_enabled or not self.backend.supports_graph_timing:
            return None
        try:
            events = tuple(torch.cuda.Event(enable_timing=True, external=True)
                           if graph else torch.cuda.Event(enable_timing=True)
                           for _ in range(9))
        except TypeError:
            if graph:
                return None
            raise
        if graph:
            # Event handles must be materialized before entering capture.
            for event in events:
                event.record()
            self.backend.synchronize()
        return events

    def _df_phase_mark(self, index):
        if self._df_profile_events is not None:
            self._df_profile_events[index].record()

    def _df_profile_collect(self, path, events, metadata_ms, readback_ms,
                            replay_host_ms=0.0, exec_host_ms=0.0):
        if not self._df_profile_enabled:
            return
        row = self._df_profile_stats.setdefault(path, {
            "rounds": 0, "metadata_host": 0., "scatter": 0.,
            "context_kv": 0., "draft": 0., "verify": 0.,
            "accept_commit": 0., "readback_host": 0.,
            "replay_host": 0., "exec_host": 0.})
        row["rounds"] += 1
        row["metadata_host"] += metadata_ms
        row["readback_host"] += readback_ms
        row["replay_host"] += replay_host_ms
        row["exec_host"] += exec_host_ms
        if events is None:
            return
        events[5].synchronize()
        for i, name in enumerate(("scatter", "context_kv", "draft", "verify", "accept_commit")):
            row[name] += events[i].elapsed_time(events[i + 1])
        if len(events) == 9:
            for name, a, b in (("verify_model", 6, 7), ("verify_lm_head", 7, 8),
                               ("verify_sampling", 8, 4)):
                row[name] = row.get(name, 0.) + events[a].elapsed_time(events[b])

    def _capture_spec_body(self, graph, body, bs, pool):
        events = self._df_new_events(graph=True)
        self._df_profile_events = events
        try:
            with self.backend.graph_ctx(graph, pool=pool):
                body(bs)
        finally:
            self._df_profile_events = None
        if events is not None:
            self._df_graph_events[id(graph)] = events

    def _expanded_verify_tables(self):
        return not getattr(self, "_spec_multiquery_verify", not self.paged_context_attn)

    def _host_expanded_verify_tables(self):
        return self._expanded_verify_tables() and not getattr(self, "_spec_device_expand_verify", False)

    def _verify_block_tables(self, g, bs: int, rows: int):
        if self._host_expanded_verify_tables():
            return g['v_btables_exp'][:bs * rows]
        return g['v_btables'][:bs]

    def _prepare_spec_verify_tables(self, g, bs, rows, use_graph, seqs):
        tables = self._verify_block_tables(g, bs, rows)
        if getattr(self, "_spec_device_expand_verify", False):
            if use_graph:
                result = g['v_btables_graph'][:bs * rows]
                width = result.shape[1]
                result.view(bs, rows, width).copy_(
                    tables[:, None, :width].expand(bs, rows, width))
                return result
            width = ((max(map(len, seqs)) + rows - 1 + self.block_size - 1)
                     // self.block_size) if seqs else tables.shape[1]
            return tables[:, None, :width].expand(bs, rows, width).contiguous().view(bs * rows, width)
        if use_graph and 'v_btables_graph' in g:
            result = g['v_btables_graph'][:tables.shape[0]]
            result.copy_(tables[:, :result.shape[1]])
            return result
        if not use_graph and seqs and self._verify_policy.compact_eager_tables:
            width = (max(map(len, seqs)) + rows - 1 + self.block_size - 1) // self.block_size
            return tables[:, :width].contiguous()
        return tables

    def _alloc_df_graph_vars(self, max_bs: int, rows: int) -> dict:
        aux_width = self.config.model_config.hidden_size * len(self.config.spec_aux_layers)
        slot_dtype = self.backend.graph_slot_mapping_dtype()
        return dict(
            df_ctx_aux=torch.zeros(max_bs * rows, aux_width, dtype=self.dtype),
            df_ctx_positions=torch.zeros(max_bs * rows, dtype=torch.int64),
            df_ctx_slots=torch.full(
                (max_bs * rows,), self._graph_pad_slot(), dtype=slot_dtype),
            df_total_lens=torch.full(
                (max_bs,), self._graph_pad_ctx(), dtype=torch.int32),
        )

    def _fill_df_meta(self, seqs: list[Sequence]):
        if self.state_runtime:
            self.state_runtime.prepare_verify(seqs)
        blob = self._sblob
        l1 = blob.view_i64('df_l1').numpy()
        c = blob.view_i64('df_c').numpy()
        cs = blob.view_i64('df_ctxslot').numpy()
        rows = self.config.spec_num_tokens + 1
        query_rows = self._df_query_rows()
        M = self._pin_M
        ctx_pos = blob.view_i64('df_ctx_pos', (M, rows)).numpy()
        ctx_phys = blob.view_i64('df_ctx_phys_slots', (M, rows)).numpy()
        total_lens = blob.view_i64('df_total_lens').numpy()
        query_slots = blob.view_i64('df_query_slots', (M, rows)).numpy()
        for i, seq in enumerate(seqs):
            l1_value = len(seq) - 1
            l1[i] = l1_value
            p = self.block_draft_state.pending(seq.seq_id)
            pending_count = 0 if p is None else p.size(0)
            c[i] = pending_count
            cs[i] = self.block_draft_state.slots[seq.seq_id]
            start = l1_value - pending_count
            total_lens[i] = l1_value + query_rows
            for j in range(rows):
                pos = start + j
                ctx_pos[i, j] = pos
                if self.dflash_paged and self._df_ring is not None:
                    ctx_phys[i, j] = self._df_ring.physical_slot(int(cs[i]), pos)
                    query_slots[i, j] = self._df_ring.physical_slot(int(cs[i]), l1_value + j)
                else:
                    ctx_phys[i, j] = (
                        self._slot_of(seq, pos) if self.dflash_paged else int(cs[i])
                    )

    def _df_exceeds_page_limit(self, seq, *, graph=False):
        rows = self._df_query_rows()
        total = len(seq) - 1 + rows
        if graph and 'v_btables_graph' in self._sg:
            verify_total = len(seq) + self.config.spec_num_tokens
            if verify_total > self._df_target_graph_pages * self.block_size:
                return True
        for (_, window), limit in self._df_legacy_limits.items():
            if self._df_ring is not None:
                from flashengine.speculative.draft_ring import window_page_count
                if window_page_count(len(seq) - 1, rows, self.block_size, window) > limit:
                    return True
                continue
            start = 0 if window is None else max(0, total - rows - window + 1) // self.block_size
            needed = (total + self.block_size - 1) // self.block_size - start
            if needed > (min(limit, self._df_legacy_graph_pages) if graph else limit):
                return True
        return False

    def needs_target_only_spec_round(self, seq):
        if getattr(seq, 'draft_page_limit_reached', False):
            return True
        # 改用主模型单 token 解码（本序列一经触发保持，避免长短抖动）。
        limit = int(getattr(self.config, 'dflash_max_spec_context', 0) or 0)
        if limit and self.config.spec_method in ('dflash', 'dspark') and len(seq) >= limit:
            return True
        if self._df_legacy_limits and self._df_exceeds_page_limit(seq):
            seq.draft_page_limit_reached = True
            return True
        return False

    def _prepare_df_paged_windows(self, bs: int, pad_block: int, *, graph: bool):
        if not self._df_legacy_limits:
            return
        blob = self._sblob
        tables = blob.view_i64('btables', (self._pin_M, self._pin_W))[:bs]
        lengths = blob.view_i64('df_total_lens')[:bs]
        if self._df_ring is not None:
            ring = self._df_ring
            pad_block = self.block_draft_state.pad_ctx_slot * ring.pages
            buffers = self._df_ring_host_buffers.get(bs)
            if buffers is None:
                buffers = (torch.empty((bs, ring.pages), dtype=torch.int64, device="cpu"),
                           torch.empty(bs, dtype=torch.int64, device="cpu"))
                self._df_ring_host_buffers[bs] = buffers
            tables, lengths = buffers
            tables.fill_(pad_block)
            ends = blob.view_i64('df_l1')[:bs]
            slots = blob.view_i64('df_ctxslot')[:bs]
            for i, (end, slot) in enumerate(zip(ends.tolist(), slots.tolist())):
                table, relative = ring.page_table(slot, end, self._df_query_rows())
                tables[i, :len(table)] = torch.tensor(table, dtype=torch.int64, device="cpu")
                lengths[i] = relative
        windows = self._df_paged_graph_buffers.setdefault(bs, {}) if graph else {}
        for (causal, window), limit in self._df_legacy_limits.items():
            key = causal, window
            windows[key] = self.backend.prepare_dflash_paged_window(
                tables, lengths, self._df_query_rows(), self.block_size, pad_block,
                causal, window, self.device, buffers=windows.get(key),
                graph_pages=(min(limit, self._df_ring.pages) if self._df_ring is not None
                             else min(limit, self._df_legacy_graph_pages, tables.size(1)))
                            if graph else None,
            )
        if not graph:
            self._df_paged_windows = windows

    def _df_load_ctx_aux(self, seqs: list[Sequence], bs: int):
        g = self._sg
        rows = self.config.spec_num_tokens + 1
        buf = g['df_ctx_aux']
        buf[:bs * rows].zero_()
        for i, seq in enumerate(seqs):
            p = self.block_draft_state.take_pending(seq.seq_id)
            if p is not None:
                buf[i * rows:i * rows + p.size(0)].copy_(p)

    def _df_scatter(self, bs: int):
        g = self._sg
        blob = self._sblob
        rows = self.config.spec_num_tokens + 1
        M = self._pin_M
        g['df_ctx_positions'][:bs * rows].copy_(
            blob.device_view_i64('df_ctx_pos', (M, rows))[:bs].reshape(-1))
        g['df_ctx_slots'][:bs * rows].copy_(
            blob.device_view_i64('df_ctx_phys_slots', (M, rows))[:bs].reshape(-1))
        g['df_total_lens'][:bs].copy_(
            blob.device_view_i64('df_total_lens')[:bs])

    def _df_append_context_graph(self, bs: int):
        g = self._sg
        rows = self.config.spec_num_tokens + 1
        aux = g['df_ctx_aux'][:bs * rows]
        pos = g['df_ctx_positions'][:bs * rows]
        slots = g['df_ctx_slots'][:bs * rows]
        self.draft_model.project_context_kv(aux, pos, slots)

    def _df_draft_block_graph(self, bs: int, use_cuda_graph: bool, seqs=None):
        g = self._sg
        blob = self._sblob
        k = self.config.spec_num_tokens
        rows = k + 1
        query_rows = self._df_query_rows()
        l1 = blob.device_view_i64('df_l1')[:bs]
        block_pos = g['v_positions'][:bs * rows].view(bs, rows)[:, :query_rows]
        query_slots = None
        if self.dflash_paged:
            if self._df_ring is not None:
                slots = blob.device_view_i64('df_query_slots', (self._pin_M, rows))[:bs]
                query_slots = slots[:, :query_rows].contiguous().reshape(-1).to(g['v_slots'].dtype)
            else:
                query_slots = (g['v_slots'][:bs * rows].view(bs, rows)[:, :query_rows]
                               .contiguous().reshape(-1))
        logits = self.draft_model.forward_block(
            g['chain_tokens'][:bs], block_pos,
            blob.device_view_i64('df_ctxslot')[:bs], l1,
            self._draft_ctx_bound(), query_rows,
            query_slots=query_slots,
            block_tables=(g['v_btables'][:bs]
                          if self.dflash_paged and self._df_ring is None else None),
            total_lens=(g['df_total_lens'][:bs]
                        if self.dflash_paged and self._df_ring is None else None),
            sample_from_anchor=self._df_sample_from_anchor(),
            paged_windows=(self._df_paged_graph_buffers.get(bs) if use_cuda_graph
                           else self._df_paged_windows))
        no_filter = self._spec_no_filter_arg(seqs)
        greedy_draft = (self.backend.spec_graph_sampling_no_filter
                        and os.getenv("FLASHENGINE_DFLASH_SAMPLE_DRAFT", "0") != "1")
        if greedy_draft:
            # Deterministic draft proposals + target-sample match is exact
            # speculative sampling for q = delta_argmax and avoids the draft
            # CDF pass entirely (also keeps its acceptance at non-greedy T).
            ids = logits.argmax(dim=-1).view(g['chain_tokens'][:bs].numel(), k)
        else:
            prev_uniform = self.sampler.uniform_override
            if (self._capturing_spec_graph and self.graph_sample
                    and not self._spec_capture_greedy):
                self.sampler.uniform_override = self._spec_uniform_buffer(
                    "draft", bs, rows=logits.shape[0])[1]
            try:
                ids = self.draft_model.sample_proposals(
                    logits,
                    g['chain_tokens'][:bs],
                    k,
                    g['chain_temps'][:bs],
                    g['chain_topps'][:bs],
                    g['chain_topks'][:bs],
                    lambda values, temps, topps, topks: self._sg_sample(
                        values, temps, topps, topks, use_cuda_graph, no_filter=no_filter
                    ),
                )
            finally:
                self.sampler.uniform_override = prev_uniform
        if self.draft_model.reduced_vocab:
            ids = self.draft_model.map_to_target_ids(ids)
        g['drafted_ids'][:k, :bs] = ids.t()

    def _spec_no_filter_arg(self, seqs):
        if not self.backend.spec_graph_sampling_no_filter:
            return None
        if self._capturing_spec_graph:
            return True
        if seqs is None:
            return None
        vocab = self.config.model_config.vocab_size
        return all(seq.top_p >= 1.0 and (seq.top_k <= 0 or seq.top_k >= vocab)
                   for seq in seqs)

    def _prepare_spec_lora(self, bs: int):
        """把该桶的静态路由掩码绑定成当前 LoRA 上下文（捕获与回放共用）。"""
        if self.lora is None:
            return None
        rows = int(self.config.spec_num_tokens) + 1
        buf = self._spec_lora_mask.get(bs)
        if buf is None:
            buf = torch.zeros(bs * rows, self.lora.cols,
                              dtype=self.lora.dtype, device=self.device)
            self._spec_lora_mask[bs] = buf
        set_active_mask(buf)
        return buf

    def _spec_lora_host(self, rows: int):
        host = self._spec_lora_host_buf.get(rows)
        if host is None:
            host = self.lora.host_mask(rows)
            self._spec_lora_host_buf[rows] = host
        return host

    def _fill_spec_lora(self, seqs: list[Sequence], bucket: int) -> None:
        if self.lora is None:
            return
        rows = int(self.config.spec_num_tokens) + 1
        buf = self._spec_lora_mask.get(bucket)
        if buf is None:
            buf = self._prepare_spec_lora(bucket)
        ids = []
        for seq in seqs:
            ids.extend([getattr(seq, "lora_id", 0)] * rows)
        ids.extend([0] * (bucket * rows - len(ids)))
        host = self._spec_lora_host(bucket * rows)
        self.lora.mask_into(host, ids)
        buf.copy_(host, non_blocking=True)

    def _capture_spec_graphs(self, prepare, body, label):
        from flashengine.parallel.graph import select_spec_capture_buckets
        self.spec_graph_bs = select_spec_capture_buckets(
            self.backend.parallel_policy, self._graph_max_bs,
            self.config.spec_num_tokens, self.world_size, graph_buckets_for)
        self.spec_graphs = {}
        self.spec_greedy_graphs = {}
        self.spec_path_graphs = {}
        if self.lora is not None:
            # 图内不能出现 torch.nonzero / 动态形状：LoRA 增量必须走掩码定长路径。
            self.lora.set_static(True)
        self._capturing_spec_graph = True
        try:
            prepare()
            self._push_spec_meta()
            # Target graph coverage is independent of draft ring capacity.
            capture_full = self._df_capture_full
            for bs in reversed(self.spec_graph_bs) if capture_full else ():
                self._prepare_spec_lora(bs)
                self._sg['v_cu_k'][:bs + 1] = self._sg['v_cu_q'][:bs + 1]
                for _ in range(self.backend.graph_warmup_iters()):
                    body(bs)
                    reset_context()
                    self.backend.synchronize()
                graph = self.backend.new_graph()
                self._capture_spec_body(graph, body, bs, self.spec_graph_pool)
                if self.backend.share_spec_graph_pool and self.spec_graph_pool is None:
                    self.spec_graph_pool = self.backend.graph_pool(graph)
                self.spec_graphs[bs] = graph
                reset_context()
                self._push_spec_meta()
                graph.replay()
                self.backend.synchronize()
                self.spec_graph_stats["capture_success"] += 1
            # 上下文分桶：每个窄桶各捕一套整轮图（每桶独立 graph pool），回放按本批长度选桶。
            for width in self._df_ctx_buckets[:-1]:
                self._df_ctx_active = width
                for bs in reversed(self.spec_graph_bs):
                    self._prepare_spec_lora(bs)
                    self._sg['v_cu_k'][:bs + 1] = self._sg['v_cu_q'][:bs + 1]
                    for _ in range(self.backend.graph_warmup_iters()):
                        body(bs)
                        reset_context()
                        self.backend.synchronize()
                    graph = self.backend.new_graph()
                    pool = self._df_ctx_pools.get((width, bs))
                    self._capture_spec_body(graph, body, bs, pool)
                    if pool is None:
                        self._df_ctx_pools[(width, bs)] = self.backend.graph_pool(graph)
                    self.spec_graphs[(bs, width)] = graph
                    reset_context()
                    self._push_spec_meta()
                    graph.replay()
                    self.backend.synchronize()
                    self.spec_graph_stats['capture_success'] += 1
            self._df_ctx_active = None
            # 保留原随机采样图；另捕获纯 argmax 图，不在 replay 中读取设备标量。
            if (self.graph_sample and self.backend.supports_greedy_graph_variants
                    and os.getenv("FLASHENGINE_SPEC_GREEDY_GRAPH", "1") != "0"):
                # Match the sampling graph's context bound and batch bucket.
                for key in self.spec_graphs:
                    bs, width = key if isinstance(key, tuple) else (key, 0)
                    if width and not self._verify_policy.greedy_buckets:
                        continue
                    self._df_ctx_active = width or None
                    pool = (self._df_ctx_pools.get((width, bs)) if width
                            else self.spec_graph_pool)
                    try:
                        self._spec_capture_greedy = True
                        self._prepare_spec_lora(bs)
                        for _ in range(self.backend.graph_warmup_iters()):
                            body(bs)
                            reset_context()
                            self.backend.synchronize()
                        graph = self.backend.new_graph()
                        self._capture_spec_body(graph, body, bs, pool)
                        reset_context()
                        graph.replay()
                        self.backend.synchronize()
                        self.spec_greedy_graphs[key] = graph
                        self.spec_graph_stats["greedy_capture_success"] += 1
                    except Exception as exc:
                        print(f"[FlashEngine] Greedy spec graph bucket {key} unavailable; "
                              f"using sampling graph: {type(exc).__name__}: {exc}", flush=True)
                        reset_context()
                    finally:
                        self._spec_capture_greedy = False
                        self._df_ctx_active = None
            if self.path_constraints_enabled:
                try:
                    for key in self.spec_graphs:
                        bs, width = key if isinstance(key, tuple) else (key, 0)
                        self._df_ctx_active = width or None
                        self._prepare_spec_lora(bs)
                        forward = lambda n: self._sg_round(n, forward_only=True)
                        for _ in range(self.backend.graph_warmup_iters()):
                            forward(bs)
                            reset_context()
                            self.backend.synchronize()
                        graph = self.backend.new_graph()
                        with self.backend.graph_ctx(graph, pool=None):
                            forward(bs)
                        reset_context()
                        graph.replay()
                        self.backend.synchronize()
                        self.spec_path_graphs[key] = graph
                    self._df_ctx_active = None
                except Exception as exc:
                    reset_context()
                    self.backend.synchronize()
                    self.spec_path_graphs.clear()
                    print(f"[FlashEngine] Structured forward graph unavailable: {exc}", flush=True)
                finally:
                    self._df_ctx_active = None
        except Exception as e:
            self.spec_graph_stats["capture_failure"] += 1
            reset_context()
            if self.world_size > 1:
                # Never silently run different graph/eager collective sequences
                raise RuntimeError("TP speculative graph capture failed; use explicit --eager for diagnosis") from e
            try:
                self.backend.synchronize()
            except Exception as sync_error:
                if self._df_legacy_limits:
                    raise e from sync_error
            if self._df_legacy_limits and "507015" in str(e):
                raise
            print(f"[FlashEngine] {label} graph capture failed; falling back to "
                  f"eager speculative rounds: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            self.spec_graphs = None
            self.spec_greedy_graphs.clear()
            self.spec_path_graphs.clear()
            self._df_graph_events.clear()
            self.spec_graph_pool = None
            self._df_ctx_active = None
            self._df_ctx_width = 0
            try:
                self.backend.empty_cache()
            except Exception:
                pass
        finally:
            self._capturing_spec_graph = False

    @torch.inference_mode()
    def capture_df_spec_cudagraph(self):
        def prepare():
            M, W = self._pin_M, self._pin_W
            rows = self.config.spec_num_tokens + 1
            blob = self._sblob
            pad_block = self.backend.graph_capture_block(self.config.num_kvcache_blocks)
            pad_base = pad_block * self.block_size
            pad_slots = torch.arange(
                pad_base, pad_base + rows, dtype=torch.int64, device="cpu")
            pad_positions = torch.arange(rows, dtype=torch.int64, device="cpu")
            pad_context_lens = torch.arange(
                1, rows + 1, dtype=torch.int64, device="cpu")
            blob.view_i64('btables', (M, W)).fill_(pad_block)
            blob.view_i64('v_slots', (M, rows))[:] = pad_slots
            blob.view_i64('v_pos', (M, rows))[:] = pad_positions
            blob.view_i64('v_ctx_lens', (M, rows))[:] = pad_context_lens
            blob.view_i64('v_cu_k')[:] = torch.arange(M + 1, dtype=torch.int64, device="cpu") * rows
            if self._host_expanded_verify_tables():
                blob.view_i64('v_btables_exp', (M, rows, W)).fill_(pad_block)
            blob.view_i64('df_ctx_pos', (M, rows))[:] = pad_positions
            if self._df_ring is not None:
                blob.view_i64('df_l1').zero_()
                blob.view_i64('df_ctxslot').fill_(self.block_draft_state.pad_ctx_slot)
            if self.dflash_paged:
                draft_pad_slots = pad_slots
                if self._df_ring is not None:
                    draft_pad_slots = pad_positions + self.block_draft_state.pad_ctx_slot * self._df_ring.capacity
                    blob.view_i64('df_query_slots', (M, rows))[:] = draft_pad_slots
                blob.view_i64('df_ctx_phys_slots', (M, rows))[:] = draft_pad_slots
            else:
                blob.view_i64('df_ctx_phys_slots', (M, rows)).fill_(
                    self.block_draft_state.pad_ctx_slot)
            blob.view_i64('df_total_lens').fill_(self._df_query_rows())
            for bs in self.spec_graph_bs:
                self._prepare_df_paged_windows(bs, pad_block, graph=True)
        self._capture_spec_graphs(prepare, self._sg_round,
                                  "Block-draft speculative")

    def _reset_spec_padding(self, n: int, bucket: int, block_draft: bool):
        reset_spec_padding(
            self._sblob, n, bucket,
            spec_num_tokens=self.config.spec_num_tokens,
            block_draft=block_draft,
            block_size=self.block_size,
            pad_block=self._graph_pad_block(),
            pad_slot=self._graph_pad_slot(),
            pad_ctx=self._graph_pad_ctx(),
            pad_cumulative=bool(block_draft and self._verify_policy.pad_cumulative),
            host_expanded_tables=self._host_expanded_verify_tables(),
            dflash_paged=bool(block_draft and self.dflash_paged),
            has_ring=bool(block_draft and self._df_ring is not None),
            ring_capacity=self._df_ring.capacity if self._df_ring is not None else 0,
            df_pad_ctx_slot=self.block_draft_state.pad_ctx_slot if block_draft else 0,
            df_query_rows=self._df_query_rows() if block_draft else 0,
        )

    def _ctx_bound(self) -> int:
        """本批生效的上下文上界：优先用上下文桶宽度，否则整卡 max_model_len。"""
        return self._df_ctx_active or int(self.config.max_model_len)

    def _draft_ctx_bound(self) -> int:
        if self._df_ring is not None:
            return self._df_ring.capacity if self.dflash_paged else self._df_ring.window
        return self._ctx_bound()

    def _replay_path_graph(self, seqs, bucket, key):
        self._push_spec_meta()
        graph = self.spec_path_graphs[key]
        graph.replay()
        g = self._sg
        n = len(seqs)
        k = self.config.spec_num_tokens
        rows = k + 1
        drafts = g['drafted_ids'][:k, :n].t().contiguous().tolist()
        logits = self._apply_spec_path_masks(g['path_logits'][:n * rows], seqs, drafts)
        g['v_token_ids'][:n * rows] = self._sg_sample(
            logits, g['v_temps'][:n * rows], g['v_topps'][:n * rows],
            g['v_topks'][:n * rows], False)
        self._sg_finish_round(n, False)
        stats = self.spec_graph_stats
        stats["replay"] += 1
        stats["constrained_graph_replays"] += 1
        stats["bucket_hits"][bucket] = stats["bucket_hits"].get(bucket, 0) + 1
        return self._readback_spec_commit(seqs)

    def _replay_spec_graph(self, bucket: int):
        self._spec_graph_active = bucket
        width = int(self._df_ctx_width or 0)
        narrow = width > 0 and (bucket, width) in self.spec_graphs
        key = (bucket, width) if narrow else bucket
        greedy = self._spec_batch_greedy and key in self.spec_greedy_graphs
        if not greedy:
            self._refresh_spec_uniforms(bucket)
        self._push_spec_meta()
        graphs = self.spec_greedy_graphs if greedy else self.spec_graphs
        graph = graphs[key]
        graph.replay()
        if greedy:
            self.spec_graph_stats["greedy_replays"] += 1
        self.spec_graph_stats["replay"] += 1
        hits = self.spec_graph_stats["bucket_hits"]
        hits[bucket] = hits.get(bucket, 0) + 1
        return graph

    @torch.inference_mode()
    def _df_round_graph(self, seqs: list[Sequence], bucket: int, constrained=False) -> list[list[int]]:
        if (self._df_legacy_limits or 'v_btables_graph' in self._sg) and any(
                self._df_exceeds_page_limit(seq, graph=True) for seq in seqs):
            self.spec_graph_stats['ctx_fallbacks'] = self.spec_graph_stats.get('ctx_fallbacks', 0) + 1
            for seq in seqs:
                seq.draft_graph_limit_fallback = True
            return self._df_round_eager(seqs)
        need = max(len(seq) for seq in seqs) + self.config.spec_num_tokens
        from flashengine.speculative.graph_policy import select_captured_context
        selected = select_captured_context(
            self.spec_path_graphs if constrained else self.spec_graphs,
            bucket, need, int(self.config.max_model_len))
        if selected is None:
            # 本批上下文超出已捕获的桶：走 eager 轮（实测比整宽整轮图快 2-3 倍）。
            self._df_ctx_active = None
            self._df_ctx_width = 0
            self.spec_graph_stats["ctx_fallbacks"] = (
                self.spec_graph_stats.get("ctx_fallbacks", 0) + 1)
            return self._df_round_eager(seqs)
        self._df_ctx_active = selected or None
        self._df_ctx_width = selected
        profile = self._df_profile_enabled
        host_start = time.perf_counter() if profile else 0.
        n = self._fill_spec_meta(seqs)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "fill_spec_meta", (t_m - host_start) * 1000)
            t0 = t_m
        self._fill_df_meta(seqs)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "fill_df_meta", (t_m - t0) * 1000)
            t0 = t_m
        self._reset_spec_padding(n, bucket, True)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "reset_padding", (t_m - t0) * 1000)
            t0 = t_m
        self._prepare_df_paged_windows(bucket, self._graph_pad_block(), graph=True)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "paged_windows", (t_m - t0) * 1000)
            t0 = t_m
        self._df_load_ctx_aux(seqs, bucket)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "load_ctx_aux", (t_m - t0) * 1000)
            t0 = t_m
        self._fill_spec_lora(seqs, bucket)
        metadata_ms = (time.perf_counter() - host_start) * 1000 if profile else 0.
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "fill_lora", (t_m - t0) * 1000)
        if constrained:
            key = (bucket, selected) if selected else bucket
            return self._replay_path_graph(seqs, bucket, key)
        replay_t0 = time.perf_counter() if profile else 0.0
        graph = self._replay_spec_graph(bucket)
        replay_ms = (time.perf_counter() - replay_t0) * 1000 if profile else 0.0
        host_start = time.perf_counter() if profile else 0.
        out = self._readback_spec_commit(seqs)
        self._df_profile_collect("graph", self._df_graph_events.get(id(graph)), metadata_ms,
                                 (time.perf_counter() - host_start) * 1000 if profile else 0.,
                                 replay_host_ms=replay_ms)
        return out

    def _alloc_spec_graph_vars(self, max_bs: int, rows: int, k: int) -> dict:
        tc = self.config.model_config
        vocab = tc.vocab_size
        draft_vocab = self.draft_config.draft_vocab_size
        max_num_blocks = self._pin_W
        slot_dtype = self.backend.graph_slot_mapping_dtype()
        pad_block = self._graph_pad_block()
        pad_slot = self._graph_pad_slot()
        buffers = dict(
            chain_tokens=torch.zeros(max_bs, dtype=torch.int64),
            drafted_ids=torch.zeros(k, max_bs, dtype=torch.int64),
            chain_temps=torch.ones(max_bs, dtype=torch.float32),
            chain_topps=torch.ones(max_bs, dtype=torch.float32),
            chain_topks=torch.full((max_bs,), draft_vocab, dtype=torch.int64),
            v_input_ids=torch.zeros(max_bs * rows, dtype=torch.int64),
            v_positions=torch.zeros(max_bs * rows, dtype=torch.int64),
            v_cu_q=(torch.arange(max_bs + 1, dtype=torch.int32) * rows),
            v_cu_k=torch.zeros(max_bs + 1, dtype=torch.int32),
            v_slots=torch.full((max_bs * rows,), pad_slot, dtype=slot_dtype),
            v_btables=torch.full((max_bs, max_num_blocks), pad_block, dtype=torch.int32),
            v_ctx_lens=torch.full((max_bs * rows,), self._graph_pad_ctx(), dtype=torch.int32),
            v_btables_exp=torch.full((max_bs * rows, max_num_blocks if self._host_expanded_verify_tables() else 0), pad_block, dtype=torch.int32),
            v_temps=torch.ones(max_bs * rows, dtype=torch.float32),
            v_topps=torch.ones(max_bs * rows, dtype=torch.float32),
            v_topks=torch.full((max_bs * rows,), vocab, dtype=torch.int64),
            v_aux=torch.zeros(max_bs * rows, tc.hidden_size * len(self.config.spec_aux_layers), dtype=self.dtype),
            v_token_ids=torch.zeros(max_bs * rows, dtype=torch.int64),
            commit_buf=torch.full((max_bs, rows + 2), -1, dtype=torch.int64),
            v_ar_f=torch.arange(rows, dtype=torch.float32),
            v_ar_clamp=torch.arange(rows, dtype=torch.int64).clamp(max=k),
            d_pad=torch.zeros(max_bs, rows, dtype=torch.int64),
            neg1_tok=torch.full((max_bs, rows), -1, dtype=torch.int64),
            accept_m=torch.zeros(max_bs, dtype=torch.int64),
            # 禁词约束：每序列当前状态、verify 每行状态（掩码用 bias 表 gather）。
            cstate=torch.zeros(max_bs, dtype=torch.int64),
            row_state=torch.zeros(max_bs * rows, dtype=torch.int64),
        )
        if self.path_constraints_enabled and not self.config.enforce_eager:
            buffers['path_logits'] = torch.empty((max_bs * rows, vocab), dtype=self.dtype)
        if not self.config.spec_is_block_draft:
            buffers.update(
                carry_seed=torch.zeros(max_bs, tc.hidden_size, dtype=self.dtype),
                chain_pos=torch.zeros(k, max_bs, dtype=torch.int64),
                chain_slots=torch.full((k, max_bs), pad_slot, dtype=slot_dtype),
                chain_ctxlen=torch.full((k, max_bs), self._graph_pad_ctx(), dtype=torch.int32),
                chain_cu_q=torch.arange(max_bs + 1, dtype=torch.int32),
                chain_cu_k=torch.zeros(k, max_bs + 1, dtype=torch.int32),
                v_shift_idx=torch.cat([
                    torch.arange(1, k + 1, dtype=torch.int64),
                    torch.tensor([k], dtype=torch.int64)]),
            )
        if (self._verify_policy.graph_pages is not None
                and (self._df_target_graph_pages < max_num_blocks
                     or self._spec_device_expand_verify)):
            table_rows = max_bs * rows if self._expanded_verify_tables() else max_bs
            buffers['v_btables_graph'] = torch.full(
                (table_rows, self._df_target_graph_pages), pad_block, dtype=torch.int32)
        return buffers

    def _sg_sample(self, logits, temps, topps, topks, use_cuda_graph: bool, no_filter=None):
        # 图内分支保留主项目的 greedy 图变体标记（_spec_capture_greedy）；
        # 图外分支用整批 greedy 判定（与 _spec_batch_greedy 同值）。
        if ((use_cuda_graph and (self._spec_capture_greedy or not self.graph_sample))
                or (not use_cuda_graph and self._spec_batch_greedy)):
            return logits.argmax(dim=-1)
        if (no_filter is None and self.backend.spec_graph_sampling_no_filter
                and self._capturing_spec_graph):
            no_filter = True
        return self.sampler.forward_native(logits, temps, topps, topks, no_filter=no_filter)

    def _sg_scatter(self, bs: int):
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        blob = self._sblob
        M, W = self._pin_M, self._pin_W
        g['chain_tokens'][:bs].copy_(blob.device_view_i64('chain_tokens')[:bs])
        if not self.config.spec_is_block_draft:
            cp = blob.device_view_i64('chain_pos', (k, M))
            cc = blob.device_view_i64('chain_ctxlen', (k, M))
            cs = blob.device_view_i64('chain_slots', (k, M))
            for i in range(k):
                g['chain_pos'][i][:bs].copy_(cp[i, :bs])
                g['chain_ctxlen'][i][:bs].copy_(cc[i, :bs])
                g['chain_slots'][i][:bs].copy_(cs[i, :bs])
                g['chain_cu_k'][i, :bs + 1].copy_(
                    blob.device_view_i64('chain_cu_k', (k, M + 1))[i, :bs + 1])
        g['v_positions'][:bs * rows].copy_(blob.device_view_i64('v_pos')[:bs * rows])
        g['v_slots'][:bs * rows].copy_(blob.device_view_i64('v_slots')[:bs * rows])
        g['v_cu_k'][:bs + 1].copy_(blob.device_view_i64('v_cu_k')[:bs + 1])
        g['chain_topks'][:bs].copy_(blob.device_view_i64('ctopks')[:bs])
        g['v_topks'][:bs * rows].copy_(blob.device_view_i64('v_topks')[:bs * rows])
        bt = blob.device_view_i64('btables', (M, W))
        g['v_btables'][:bs].copy_(bt[:bs])
        g['v_ctx_lens'][:bs * rows].copy_(
            blob.device_view_i64('v_ctx_lens')[:bs * rows])
        if self._host_expanded_verify_tables():
            g['v_btables_exp'][:bs * rows].copy_(
                blob.device_view_i64('v_btables_exp', (M * rows, W))[:bs * rows])
        g['chain_temps'][:bs].copy_(blob.device_view_f32('ctemps')[:bs])
        g['chain_topps'][:bs].copy_(blob.device_view_f32('ctopps')[:bs])
        g['v_temps'][:bs * rows].copy_(blob.device_view_f32('v_temps')[:bs * rows])
        g['v_topps'][:bs * rows].copy_(blob.device_view_f32('v_topps')[:bs * rows])

    def _sg_draft_chain(self, bs: int, use_cuda_graph: bool):
        g = self._sg
        k = self.config.spec_num_tokens
        seed = g['carry_seed'][:bs]
        for i in range(1, k):
            set_context(False,
                        slot_mapping=g['chain_slots'][i][:bs],
                        context_lens=g['chain_ctxlen'][i][:bs],
                        block_tables=g['v_btables'][:bs],
                        cu_seqlens_q=g['chain_cu_q'][:bs + 1],
                        cu_seqlens_k=g['chain_cu_k'][i, :bs + 1],
                        max_context_len=self._ctx_bound(),
                        use_cuda_graph=use_cuda_graph,
                        block_size=self.block_size)
            seed, logits = self.draft_model.forward_decode(
                g['chain_pos'][i][:bs], seed, g['drafted_ids'][i - 1][:bs])
            prev_uniform = self.sampler.uniform_override
            if (self._capturing_spec_graph and self.graph_sample
                    and not self._spec_capture_greedy):
                self.sampler.uniform_override = self._spec_uniform_buffer(
                    "chain", bs, rows=logits.shape[0])[1]
            try:
                ids = self._sg_sample(
                    logits, g['chain_temps'][:bs], g['chain_topps'][:bs], g['chain_topks'][:bs],
                    use_cuda_graph)
            finally:
                self.sampler.uniform_override = prev_uniform
            g['drafted_ids'][i][:bs] = self.draft_model.map_to_target_ids(ids)

    def _spec_constraint_rows(self, bs: int):
        '按草稿 token 在图内推进禁词自动机，得到 verify 每行的状态索引。'
        if self.word_filter is None:
            return
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        view = g['row_state'][:bs * rows].view(bs, rows)
        current = g['cstate'][:bs]
        view[:, 0] = current
        flat = self._constraint_next
        vocab = self.config.model_config.vocab_size
        for step in range(k):
            token = g['drafted_ids'][step][:bs]
            advanced = flat.index_select(0, current * vocab + token)
            current = torch.where(advanced >= 0, advanced.to(torch.int64), current)
            view[:, step + 1] = current

    def _sg_verify(self, bs: int, use_cuda_graph: bool = True, seqs=None, forward_only=False):
        g = self._sg
        rows = self.config.spec_num_tokens + 1
        block_tables = self._prepare_spec_verify_tables(g, bs, rows, use_cuda_graph, seqs)
        multiquery = getattr(self, "_spec_multiquery_verify", False)
        verify_lens = g['v_ctx_lens'][:bs * rows]
        if multiquery:
            verify_lens = verify_lens.view(bs, rows)[:, -1].contiguous()
        set_context(True,
                    cu_seqlens_q=g['v_cu_q'][:bs + 1],
                    cu_seqlens_k=g['v_cu_k'][:bs + 1],
                    max_seqlen_q=rows,
                    max_seqlen_k=self._ctx_bound(),
                    slot_mapping=g['v_slots'][:bs * rows],
                    context_lens=verify_lens,
                    block_tables=block_tables,
                    block_size=self.block_size,
                    spec_verify_rows=rows,
                    spec_verify_kernel=self._verify_policy.kernel,
                    spec_verify_graph=use_cuda_graph)
        if self.state_runtime:
            self.state_runtime.bind_verify(get_context(), bs)
        self._df_phase_mark(6)
        hidden, aux = self.model(g['v_input_ids'][:bs * rows], g['v_positions'][:bs * rows])
        self._df_phase_mark(7)
        logits = self.backend.linear(
            hidden, getattr(self.model.lm_head, "weight_nz", self.model.lm_head.weight))
        if self.world_size > 1:
            from flashengine.layers.embed_head import gather_vocab_logits
            logits = gather_vocab_logits(logits)
        if self.word_filter is not None:
            # 采样前加偏置：gather 一次 [bs*rows, 词表]，图内完成，不经主机。
            logits = logits + self._constraint_bias.index_select(
                0, g['row_state'][:bs * rows])
        g['v_aux'][:bs * rows].copy_(aux)
        self._df_phase_mark(8)
        if forward_only:
            if g['path_logits'].dtype != logits.dtype:
                raise RuntimeError('Structured graph logits dtype mismatch')
            g['path_logits'][:bs * rows].copy_(logits)
            return
        constrained = seqs is not None and any(
            getattr(seq, "path_constraint", None) is not None for seq in seqs[:bs])
        if not use_cuda_graph and constrained:
            # 草稿 token 在设备侧产生，这里只回拷 k 个整数，代价可忽略。
            ck = self.config.spec_num_tokens
            draft_rows = g['drafted_ids'][:ck, :bs].to("cpu").tolist()
            drafts_per_seq = [[draft_rows[step][i] for step in range(ck)]
                              for i in range(bs)]
            logits = self._apply_spec_path_masks(logits, seqs[:bs], drafts_per_seq)
        greedy = ((use_cuda_graph and (self._spec_capture_greedy or not self.graph_sample))
                  or (not use_cuda_graph and self._spec_batch_greedy))
        sample = self._sg_sample
        if not greedy and self._verify_sampler == "flashinfer":
            sample = lambda logits, t, p, k, graph: self.sampler.forward_verify_native(logits,t,p,k)
        no_filter = self._spec_no_filter_arg(seqs)
        prev_uniform = self.sampler.uniform_override
        if (self._capturing_spec_graph and self.graph_sample and not greedy):
            self.sampler.uniform_override = self._spec_uniform_buffer(
                "verify", bs, rows=bs * rows)[1]
        try:
            if self.backend.spec_graph_sampling_no_filter:
                g['v_token_ids'][:bs * rows] = sample(
                    logits, g['v_temps'][:bs * rows], g['v_topps'][:bs * rows],
                    g['v_topks'][:bs * rows], use_cuda_graph, no_filter=no_filter)
            else:
                g['v_token_ids'][:bs * rows] = sample(
                    logits, g['v_temps'][:bs * rows], g['v_topps'][:bs * rows],
                    g['v_topks'][:bs * rows], use_cuda_graph)
        finally:
            self.sampler.uniform_override = prev_uniform

    def _sg_acceptance(self, bs: int):
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        t = g['v_token_ids'][:bs * rows].view(bs, rows)
        g['d_pad'][:bs, :k].copy_(g['drafted_ids'][:k, :bs].transpose(0, 1))
        g['d_pad'][:bs, k].zero_()
        d = g['d_pad'][:bs, :k]
        match = t[:, :k] == d
        # 310P: avoid AI-CPU cumprod (crashes under current driver/CANN).
        _idx = torch.arange(k, device=match.device).expand_as(match)
        m_f = torch.where(match, torch.full_like(_idx, k), _idx).min(dim=-1).values.to(torch.float32)
        m = m_f.to(torch.int64)
        g['accept_m'][:bs] = m
        t_m = t.gather(1, m[:, None])
        ar_f = g['v_ar_f'][:rows]
        gathered = g['d_pad'][:bs].gather(1, g['v_ar_clamp'][:rows].expand(bs, rows))
        out = torch.where(ar_f.expand(bs, rows) < m_f[:, None], gathered, t_m.expand(bs, rows))
        g['commit_buf'][:bs, :rows] = torch.where(
            ar_f.expand(bs, rows) <= m_f[:, None], out, g['neg1_tok'][:bs])
        g['commit_buf'][:bs, rows] = (m_f + 1.0).to(torch.int64)

    def _sg_refill(self, bs: int, use_cuda_graph: bool = True):
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        seed_r = self.draft_model.project_aux(g['v_aux'][:bs * rows])
        t = g['v_token_ids'][:bs * rows].view(bs, rows)
        m_idx = g['accept_m'][:bs]
        ids_r = refill_ids(t, m_idx, rows, k, ar_f=g['v_ar_f'][:rows], shift_idx=g['v_shift_idx'][:rows])
        set_context(True,
                    cu_seqlens_q=g['v_cu_q'][:bs + 1],
                    cu_seqlens_k=g['v_cu_k'][:bs + 1],
                    max_seqlen_q=rows,
                    max_seqlen_k=self._ctx_bound(),
                    slot_mapping=g['v_slots'][:bs * rows],
                    context_lens=g['v_ctx_lens'][:bs * rows],
                    block_tables=self._verify_block_tables(g, bs, rows),
                    block_size=self.block_size)
        h = self.draft_model.forward_prefill(
            g['v_positions'][:bs * rows], seed_r, ids_r)
        h_m = h.view(bs, rows, -1).gather(
            1, m_idx[:, None, None].expand(bs, 1, h.size(-1))).squeeze(1)
        logits = self.backend.linear(self.draft_model.norm(h_m), self.draft_model.lm_head.weight)
        prev_uniform = self.sampler.uniform_override
        if (self._capturing_spec_graph and self.graph_sample
                and not self._spec_capture_greedy):
            self.sampler.uniform_override = self._spec_uniform_buffer(
                "refill", bs, rows=logits.shape[0])[1]
        try:
            ids = self._sg_sample(
                logits, g['chain_temps'][:bs], g['chain_topps'][:bs], g['chain_topks'][:bs],
                use_cuda_graph)
        finally:
            self.sampler.uniform_override = prev_uniform
        g['drafted_ids'][0][:bs] = self.draft_model.map_to_target_ids(ids)
        g['carry_seed'][:bs] = h_m
        g['commit_buf'][:bs, rows + 1] = g['drafted_ids'][0][:bs]

    def _sg_round(self, bs: int, use_cuda_graph: bool = True, seqs=None, forward_only=False):
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        block_draft = self.config.spec_is_block_draft
        self._df_phase_mark(0)
        self._sg_scatter(bs)
        if block_draft:
            self._df_scatter(bs)
            self._df_phase_mark(1)
            self._df_append_context_graph(bs)
            self._df_phase_mark(2)
            self._df_draft_block_graph(bs, use_cuda_graph, seqs)
            self._df_phase_mark(3)
        else:
            self._sg_draft_chain(bs, use_cuda_graph)
        v = g['v_input_ids'][:bs * rows].view(bs, rows)
        v[:, 0] = g['chain_tokens'][:bs]
        v[:, 1:].copy_(g['drafted_ids'][:k, :bs].t())
        self._spec_constraint_rows(bs)
        self._sg_verify(bs, use_cuda_graph, seqs, forward_only)
        self._df_phase_mark(4)
        if forward_only:
            return
        self._sg_finish_round(bs, use_cuda_graph)

    def _sg_finish_round(self, bs, use_cuda_graph):
        g = self._sg
        block_draft = self.config.spec_is_block_draft
        self._sg_acceptance(bs)
        if block_draft:
            if self.state_runtime:
                self.state_runtime.commit_verify_device(g['commit_buf'], bs)
        else:
            self._sg_refill(bs, use_cuda_graph)
        self._df_phase_mark(5)

    @torch.inference_mode()
    def capture_spec_cudagraph(self):
        def prepare():
            k = self.config.spec_num_tokens
            rows = k + 1
            M, W = self._pin_M, self._pin_W
            blob = self._sblob
            blob.view_i64('chain_ctxlen', (k, M)).fill_(self._graph_pad_ctx())
            blob.view_i64('chain_slots', (k, M)).fill_(self._graph_pad_slot())
            blob.view_i64('btables', (M, W)).fill_(self._graph_pad_block())
            blob.view_i64('v_slots', (M, rows)).fill_(self._graph_pad_slot())
            blob.view_i64('v_ctx_lens').fill_(1)
            if self._host_expanded_verify_tables():
                blob.view_i64('v_btables_exp', (M, rows, W)).fill_(self._graph_pad_block())
        self._capture_spec_graphs(
            prepare, self._sg_round,
            "Speculative")

    @torch.inference_mode()
    def _spec_round_graph(self, seqs: list[Sequence], bucket: int, constrained=False) -> list[list[int]]:
        if constrained and bucket not in self.spec_path_graphs:
            return self._spec_round_eager(seqs)
        n = self._fill_spec_meta(seqs)
        self._reset_spec_padding(n, bucket, False)
        self._load_spec_carry(seqs, n)
        if constrained:
            return self._replay_path_graph(seqs, bucket, bucket)
        self._replay_spec_graph(bucket)
        return self._readback_spec_commit(seqs)

    @torch.inference_mode()
    def capture_cudagraph(self):
        try:
            if self.state_runtime:
                self.state_runtime.prepare_capture()
            config = self.config
            tc = config.model_config
            max_bs = self._graph_max_bs
            max_num_blocks = self._pin_W
            io = torch.zeros(2 * max_bs, dtype=torch.int64)
            sc = torch.zeros(max_bs, dtype=self.backend.graph_slot_mapping_dtype())
            pad_slot = self._graph_pad_slot()
            capture_block = self.backend.graph_capture_block(
                config.num_kvcache_blocks
            )
            capture_ctx = self.backend.graph_capture_context_len()
            if capture_ctx > 0 and capture_block >= 0:
                for module in self.model.modules():
                    k_cache = getattr(module, "k_cache", None)
                    v_cache = getattr(module, "v_cache", None)
                    if (isinstance(k_cache, torch.Tensor)
                            and isinstance(v_cache, torch.Tensor)
                            and k_cache.numel() and v_cache.numel()):
                        k_cache[capture_block].zero_()
                        v_cache[capture_block].zero_()
            sc.fill_(pad_slot)
            ctx = torch.zeros(max_bs, dtype=torch.int32)
            ctx.fill_(capture_ctx)
            input_ids, positions = io[:max_bs], io[max_bs:]
            slot_mapping, context_lens = sc, ctx
            block_tables = torch.full(
                (max_bs, max_num_blocks), capture_block, dtype=torch.int32
            )
            cu_seqlens_q = torch.arange(max_bs + 1, dtype=torch.int32)
            cu_seqlens_k = (
                torch.arange(max_bs + 1, dtype=torch.int32) * capture_ctx
            )
            outputs = torch.zeros(max_bs, tc.hidden_size, dtype=self.dtype)
            temperatures = torch.ones(max_bs, dtype=torch.float32)
            top_ps = torch.ones(max_bs, dtype=torch.float32)
            top_ks = torch.full((max_bs,), tc.vocab_size, dtype=torch.int64)
            token_ids = torch.zeros(max_bs, dtype=torch.int64)
            self.graph_bs = graph_buckets_for(max_bs)
            self.graphs = {}
            self.graph_pool = None
            ids_d = self._dblob.device_view_i64('ids')
            pos_d = self._dblob.device_view_i64('pos')
            slots_d = self._dblob.device_view_i64('slots')
            ctx_d = self._dblob.device_view_i64('ctx')
            ctx_cu_d = self._dblob.device_view_i64('ctx_cu')
            bt_d = self._dblob.device_view_i64('bt', (max_bs, max_num_blocks))
            topks_d = self._dblob.device_view_i64('topks')
            temps_d = self._dblob.device_view_f32('temperatures')
            topps_d = self._dblob.device_view_f32('top_ps')
            self._dblob.view_i64('slots')[:max_bs] = pad_slot
            self._dblob.view_i64('ctx')[:max_bs] = capture_ctx
            self._dblob.view_i64('ctx_cu')[:max_bs + 1].copy_(
                torch.arange(max_bs + 1, dtype=torch.int64) * capture_ctx
            )
            self._dblob.view_i64(
                'bt', (max_bs, max_num_blocks)
            ).fill_(capture_block)
            self._dblob.h2d()

            def scatter(bs):
                input_ids[:bs].copy_(ids_d[:bs])
                positions[:bs].copy_(pos_d[:bs])
                slot_mapping[:bs].copy_(slots_d[:bs])
                context_lens[:bs].copy_(ctx_d[:bs])
                cu_seqlens_k[:bs + 1].copy_(ctx_cu_d[:bs + 1])
                block_tables[:bs].copy_(bt_d[:bs])
                top_ks[:bs].copy_(topks_d[:bs])
                temperatures[:bs].copy_(temps_d[:bs])
                top_ps[:bs].copy_(topps_d[:bs])
            for bs in reversed(self.graph_bs):
                graph = self.backend.new_graph()
                set_context(
                    False,
                    slot_mapping=slot_mapping[:bs],
                    context_lens=context_lens[:bs],
                    block_tables=block_tables[:bs],
                    cu_seqlens_q=cu_seqlens_q[:bs + 1],
                    cu_seqlens_k=cu_seqlens_k[:bs + 1],
                    max_context_len=config.max_model_len,
                    use_cuda_graph=True,
                    block_size=self.block_size,
                )
                if self.state_runtime:
                    self.state_runtime.bind_decode(get_context(), bs)
                scatter(bs)
                for _ in range(self.backend.graph_warmup_iters()):
                    hidden = self.model(input_ids[:bs], positions[:bs])    # warmup
                    if self.graph_sample:
                        token_ids[:bs] = self.sampler(
                            self.model.compute_logits(hidden), temperatures[:bs], top_ps[:bs], top_ks[:bs])
                    self.backend.synchronize()
                with self.backend.graph_ctx(graph, pool=self.graph_pool):
                    scatter(bs)
                    hidden = self.model(input_ids[:bs], positions[:bs])    # capture
                    if self.graph_sample:
                        token_ids[:bs] = self.sampler(
                            self.model.compute_logits(hidden), temperatures[:bs], top_ps[:bs], top_ks[:bs])
                    else:
                        outputs[:bs].copy_(hidden)
                if self.graph_pool is None:
                    self.graph_pool = self.backend.graph_pool(graph)
                self.graphs[bs] = graph
                if (self.graph_sample and self.backend.supports_greedy_graph_variants
                        and os.getenv("FLASHENGINE_DECODE_GREEDY_GRAPH", "1") != "0"):
                    try:
                        greedy_graph = self.backend.new_graph()
                        with self.backend.graph_ctx(greedy_graph, pool=self.graph_pool):
                            scatter(bs)
                            greedy_hidden = self.model(input_ids[:bs], positions[:bs])
                            token_ids[:bs].copy_(self.model.compute_logits(greedy_hidden).argmax(dim=-1))
                        self.backend.synchronize()
                        self.decode_greedy_graphs[bs] = greedy_graph
                    except Exception as exc:
                        print(f"[FlashEngine] Greedy decode graph bucket {bs} unavailable; "
                              f"using sampling graph: {type(exc).__name__}: {exc}", flush=True)
                self.backend.synchronize()
                reset_context()
            self.graph_vars = dict(
                block_tables=block_tables,
                outputs=outputs,
                top_ks=top_ks,
                token_ids=token_ids,
                input_ids=input_ids,
                positions=positions,
                slot_mapping=slot_mapping,
                context_lens=context_lens,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                temperatures=temperatures,
                top_ps=top_ps,
            )
        except Exception as e:
            print(
                "[FlashEngine] Decode graph capture failed; falling back to eager mode: "
                f"{type(e).__name__}: {e}",
                flush=True,
            )
            traceback.print_exc()
            reset_context()
            self.backend.synchronize()
            self.graphs = None
            self.decode_greedy_graphs.clear()
            self.graph_pool = None
            self.backend.empty_cache()
