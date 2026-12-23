"""块草稿（DFlash/DSpark）前缀快照的有界缓存与恢复。

三种草稿 KV 形态共用有界 LRU 统计，但内容各自保持原格式：
- 稠密草稿 KV：CPU 快照 (k, v)；
- 分页草稿 + ring：尾部辅助隐层快照，可带异步 D2H event；
- 分页草稿无 ring：由 BlockManager 的末块保护处理，不经此缓存。

本模块只管理快照、分块拼接游标和恢复状态，不改变模型数值计算。
"""

from collections import OrderedDict
import torch

from flashengine.engine.block_manager import BlockManager
from flashengine.utils.pinned import PIN_MEMORY


class DraftPrefixCache:
    # 有界主机快照预算；保留历史默认口径。
    DEFAULT_LIMIT_BYTES = 1 << 30

    def __init__(self, runner, limit_bytes: int = DEFAULT_LIMIT_BYTES):
        self.runner = runner
        self.limit_bytes = int(limit_bytes)
        self.snapshots: OrderedDict[int, tuple] = OrderedDict()
        self.bytes = 0
        self.stats = {"saved": 0, "restored": 0, "evicted": 0}
        self.partial: dict = {}
        self.hash_cursor: dict[int, tuple[int, int]] = {}
        self.restored_ids: set[int] = set()

    def has_snapshot(self, block_id: int, block_hash: int) -> bool:
        snapshot = self.snapshots.get(block_id)
        return snapshot is not None and snapshot[0] == block_hash

    def snapshot_stats(self) -> dict:
        return {**self.stats, "bytes": self.bytes}

    def reset_stats(self) -> None:
        for key in self.stats:
            self.stats[key] = 0

    def clear_requests(self) -> None:
        """清空请求级游标/恢复标记；已发布块快照仍按 LRU 保留。"""
        self.partial.clear()
        self.hash_cursor.clear()
        self.restored_ids.clear()

    def drop_request(self, seq_id: int) -> None:
        self.partial.pop(seq_id, None)
        self.hash_cursor.pop(seq_id, None)
        self.restored_ids.discard(seq_id)

    def was_restored(self, seq_id: int) -> bool:
        return seq_id in self.restored_ids

    def mark_restored(self, seq_id: int) -> None:
        self.restored_ids.add(seq_id)

    def _insert(self, block_id: int, block_hash: int, payload, size: int) -> bool:
        """写入一条快照并执行同历史口径的 LRU 淘汰。"""
        old = self.snapshots.pop(block_id, None)
        if old is not None:
            self.bytes -= old[2]
        if size > self.limit_bytes:
            return False
        while self.bytes + size > self.limit_bytes:
            _, evicted = self.snapshots.popitem(last=False)
            self.bytes -= evicted[2]
            self.stats["evicted"] += 1
        self.snapshots[block_id] = (block_hash, payload, size)
        self.bytes += size
        self.stats["saved"] += 1
        return True

    def save_ring_block(self, block_id: int, block_hash: int, aux) -> None:
        size = aux.numel() * aux.element_size()
        if self.has_snapshot(block_id, block_hash):
            return
        old = self.snapshots.get(block_id)
        if old is not None:
            self.snapshots.pop(block_id, None)
            self.bytes -= old[2]
        if size > self.limit_bytes:
            return
        while self.bytes + size > self.limit_bytes:
            _, evicted = self.snapshots.popitem(last=False)
            self.bytes -= evicted[2]
            self.stats["evicted"] += 1
        runner = self.runner
        # Publish an event-backed host snapshot. Readers wait for this copy
        # before touching its data. No device-wide synchronization on commit.
        event = None
        if (aux.is_cuda
                and getattr(getattr(runner, "backend", None),
                            "supports_async_prefix_snapshots", False)):
            host = torch.empty(aux.shape, dtype=aux.dtype, device="cpu", pin_memory=True)
            host.copy_(aux.detach(), non_blocking=True)
            event = runner.backend.new_readback_event()
            event.record()
        else:
            host = aux.detach().to("cpu", copy=True)
        self.snapshots[block_id] = (block_hash, (host, event), size)
        self.bytes += size
        self.stats["saved"] += 1

    @torch.inference_mode()
    def save_ring_aux(self, seq, aux, start=None) -> None:
        runner = self.runner
        config = runner.config
        if not config.enable_prefix_cache or not seq.block_table or getattr(seq, "skip_prefix_cache", False):
            return
        start = seq.num_cached_tokens if start is None else start
        end = start + aux.size(0)
        page = runner.block_size
        first = max(0, runner._df_ring.prefix_start(end) - page)
        partial = self.partial.pop(seq.seq_id, None)
        count, h = self.hash_cursor.get(seq.seq_id, (0, -1))
        if end // page > start // page:
            if count != start // page:
                h = -1
                for i in range(start // page):
                    h = BlockManager.compute_hash(seq.block(i), h, getattr(seq, "lora_id", 0))
                count = start // page
            for i in range(count, end // page):
                h = BlockManager.compute_hash(seq.block(i), h, getattr(seq, "lora_id", 0))
                begin, stop = i * page, (i + 1) * page
                if begin < first or stop <= start:
                    continue
                if begin < start:
                    if partial is None or partial[0] != begin or partial[1] != start - begin:
                        continue
                    buf = partial[2]
                    buf[start - begin:].copy_(aux[:stop - start])
                    piece = buf
                else:
                    piece = aux[begin - start:stop - start]
                self.save_ring_block(seq.block_table[i], h, piece)
            self.hash_cursor[seq.seq_id] = (end // page, h)
        tail_begin = end // page * page
        if tail_begin < end:
            lo = max(start, tail_begin)
            if tail_begin < start:
                if partial is None or partial[0] != tail_begin or partial[1] != start - tail_begin:
                    return
                buf = partial[2]
            else:
                buf = aux.new_empty((page, *aux.shape[1:]))
            buf[lo - tail_begin:end - tail_begin].copy_(aux[lo - start:])
            self.partial[seq.seq_id] = (tail_begin, end - tail_begin, buf)

    def save_dense(self, seqs) -> None:
        """稠密草稿 KV：保存已投影完整块的主机快照。"""
        runner = self.runner
        if runner.dflash_paged or not runner.config.enable_prefix_cache:
            return
        for seq in seqs:
            if not seq.block_table or seq.seq_id not in runner.block_draft_state.slots:
                continue
            slot = runner.block_draft_state.slots[seq.seq_id]
            block_hash = -1
            # 分块 prefill 只保存已经投影的完整块，不能缓存尚未写入的草稿 KV。
            computed = seq.num_cached_tokens + seq.num_scheduled_tokens
            for i in range(computed // runner.block_size):
                block_hash = BlockManager.compute_hash(
                    seq.block(i), block_hash, getattr(seq, "lora_id", 0))
                block_id = seq.block_table[i]
                if self.has_snapshot(block_id, block_hash):
                    continue
                begin = i * runner.block_size
                end = begin + runner.block_size
                k = runner.draft_model.ctx_k_cache[slot, begin:end].to("cpu").contiguous()
                v = runner.draft_model.ctx_v_cache[slot, begin:end].to("cpu").contiguous()
                size = k.numel() * k.element_size() + v.numel() * v.element_size()
                self._insert(block_id, block_hash, (k, v), size)

    def project_ring_context(self, aux, positions, slot, start) -> None:
        runner = self.runner
        if not aux.size(0):
            return
        if runner.dflash_paged:
            slots = torch.tensor(
                [runner._df_ring.physical_slot(slot, pos)
                 for pos in range(start, start + aux.size(0))],
                dtype=runner.backend.graph_slot_mapping_dtype(), device="cpu",
                pin_memory=PIN_MEMORY,
            ).to(runner.device, non_blocking=True)
        else:
            slots = torch.full((aux.size(0),), slot, dtype=torch.int64, device=runner.device)
        runner.draft_model.project_context_kv(aux, positions, slots)

    def restore_ring(self, seq, slot) -> None:
        runner = self.runner
        end = seq.num_cached_tokens
        if not end:
            return
        begin = runner._df_ring.prefix_start(end)
        h = -1
        chunks = []
        for i in range(end // runner.block_size):
            h = BlockManager.compute_hash(seq.block(i), h, getattr(seq, "lora_id", 0))
            if i * runner.block_size < begin:
                continue
            block_id = seq.block_table[i]
            if not self.has_snapshot(block_id, h):
                raise RuntimeError("Draft ring prefix missing after cache admission")
            _, (snapshot, ready), _ = self.snapshots[block_id]
            if ready is not None:
                ready.synchronize()
            chunks.append(snapshot)
            self.snapshots.move_to_end(block_id)
            self.stats["restored"] += 1
        self.hash_cursor[seq.seq_id] = (end // runner.block_size, h)
        if chunks:
            aux = torch.cat(chunks, dim=0).to(runner.device)
            positions = torch.arange(begin, end, dtype=torch.int64, device=runner.device)
            self.project_ring_context(aux, positions, slot, begin)

    def restore(self, seq, slot) -> None:
        """按当前草稿 KV 形态恢复该请求的已命中前缀。"""
        runner = self.runner
        if runner._df_ring is not None:
            self.restore_ring(seq, slot)
            return
        if not seq.num_cached_tokens or runner.dflash_paged:
            return
        block_hash = -1
        for i in range(seq.num_cached_tokens // runner.block_size):
            block_hash = BlockManager.compute_hash(
                seq.block(i), block_hash, getattr(seq, "lora_id", 0))
            block_id = seq.block_table[i]
            if not self.has_snapshot(block_id, block_hash):
                raise RuntimeError("DFlash prefix snapshot missing after cache admission")
            _, (k, v), _ = self.snapshots[block_id]
            self.snapshots.move_to_end(block_id)
            begin = i * runner.block_size
            end = begin + runner.block_size
            runner.draft_model.ctx_k_cache[slot, begin:end].copy_(k)
            runner.draft_model.ctx_v_cache[slot, begin:end].copy_(v)
            self.stats["restored"] += 1
