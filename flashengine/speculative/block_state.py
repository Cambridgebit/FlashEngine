"""块草稿请求的上下文槽、pending 特征缓冲与释放管理。

该状态独立于模型权重和前向计算：槽位在请求生命周期内按需分配，
pending 特征缓冲按请求复用，完成、抢占或 warmup 后统一归还。
"""


class BlockDraftWorkspace:
    def __init__(self, max_num_seqs: int):
        self.capacity = int(max_num_seqs)
        self.pad_ctx_slot = self.capacity
        self.slots: dict[int, int] = {}
        self._free = set(range(self.capacity))
        self.ctx_pending: dict[int, object] = {}
        self.pending_buffers: dict[int, object] = {}

    def slot_for(self, seq_id: int) -> int:
        slot = self.slots.get(seq_id)
        if slot is None:
            try:
                slot = self._free.pop()
            except KeyError:
                raise RuntimeError(
                    "Draft-context slots are exhausted; live sequences exceeded "
                    f"max_num_seqs={self.capacity}."
                ) from None
            self.slots[seq_id] = slot
        return slot

    def pending_buffer(self, seq_id: int, source):
        """返回请求复用的稳定 staging 缓冲，并按需分配一次。"""
        buf = self.pending_buffers.get(seq_id)
        if buf is None:
            import torch
            buf = torch.empty_like(source)
            self.pending_buffers[seq_id] = buf
        return buf

    def publish_pending(self, seq_id: int, count: int) -> None:
        self.ctx_pending[seq_id] = self.pending_buffers[seq_id][:count]

    def set_pending(self, seq_id: int, value) -> None:
        self.ctx_pending[seq_id] = value

    def pending(self, seq_id: int):
        return self.ctx_pending.get(seq_id)

    def take_pending(self, seq_id: int):
        return self.ctx_pending.pop(seq_id, None)

    def release(self, seq_id: int) -> None:
        self.ctx_pending.pop(seq_id, None)
        self.pending_buffers.pop(seq_id, None)
        slot = self.slots.pop(seq_id, None)
        if slot is not None:
            self._free.add(slot)

    def clear(self) -> None:
        self.ctx_pending.clear()
        self.pending_buffers.clear()
        self.slots.clear()
        self._free = set(range(self.capacity))
