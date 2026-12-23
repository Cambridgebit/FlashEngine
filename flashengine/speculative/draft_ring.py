"""Independent block-draft KV ring geometry and bounded prefix recovery."""

from dataclasses import dataclass


@dataclass(frozen=True)
class DraftRing:
    window: int
    rows: int
    page_size: int

    def __post_init__(self):
        if min(self.window, self.rows, self.page_size) <= 0:
            raise ValueError("Draft ring dimensions must be positive")

    @property
    def pages(self):
        # Include the first partial page and all speculative writes. Extra
        # space also protects history while pending accepted aux is injected.
        return (self.window + 2 * self.rows + 2 * self.page_size - 2) // self.page_size

    @property
    def capacity(self):
        return self.pages * self.page_size

    def physical_slot(self, slot, position):
        return slot * self.capacity + position % self.capacity

    def page_table(self, slot, history_end, query_rows):
        first = max(0, history_end - self.window) // self.page_size
        end = history_end + query_rows
        last = (end + self.page_size - 1) // self.page_size
        table = [slot * self.pages + i % self.pages for i in range(first, last)]
        if not 0 < len(table) <= self.pages:
            raise RuntimeError("Draft ring window exceeds physical capacity")
        return table, end - first * self.page_size

    def prefix_start(self, end):
        # Restore the entire first partial page, not just its visible tokens.
        return max(0, end - self.window) // self.page_size * self.page_size

    def longest_restorable_prefix(self, candidates, has_snapshot, end_validator=None):
        required = (self.window + self.page_size - 1) // self.page_size
        consecutive = best = 0
        for i, (block_id, block_hash) in enumerate(candidates, 1):
            consecutive = consecutive + 1 if has_snapshot(block_id, block_hash) else 0
            if consecutive >= min(i, required) and (end_validator is None or end_validator(block_id, block_hash)):
                best = i
        return best

def window_page_count(history_end, query_rows, page_size, window):
    first = 0 if window is None else max(0, history_end - window + 1) // page_size
    last = (history_end + query_rows + page_size - 1) // page_size
    return last - first


def legacy_window_mask_nz(lengths, rows, width, causal, window):
    """Build legacy SplitFuse [1, key_tiles, aligned_queries, 16] on CPU."""
    import torch
    query_positions = (lengths.to(device="cpu", dtype=torch.int32)[:, None] - rows
                       + torch.arange(rows, dtype=torch.int32, device="cpu")).flatten()
    return legacy_mask_nz(query_positions, width, causal, window)


def legacy_mask_nz(query_positions, width, causal=True, window=None):
    import torch
    if width % 16:
        raise ValueError("Legacy SplitFuse mask width must be aligned to 16")
    q = query_positions.to(device="cpu", dtype=torch.int32)
    n = q.numel()
    aligned = (n + 15) // 16 * 16
    mask = torch.zeros((1, width // 16, aligned, 16), dtype=torch.float16, device="cpu")
    if n == 0:
        return mask
    keys = torch.arange(width, dtype=torch.int32, device="cpu").view(-1, 1, 16)
    if causal and window is None:
        visible = q[None, :, None] >= keys
    elif not causal and window is None:
        return mask
    else:
        delta = q[None, :, None] - keys
        if causal:
            visible = delta >= 0
            visible &= delta < window
        else:
            visible = delta.abs() < window
    mask[0, :, :n].masked_fill_(~visible, float("-inf"))
    return mask


def extend_legacy_window_mask_nz(mask, old_total, total):
    """Extend a causal legacy_window_mask_nz buffer in place for growing context.

    The mask only depends on the absolute query positions, so when the total
    length grows by a small delta, only the newly visible boundary entries
    change.  Returns False when the caller must rebuild the full mask.
    """
    import torch
    delta = total - old_total
    if delta <= 0 or delta > 64 or mask.shape[1] * 16 < total:
        return False
    qi = torch.arange(16, dtype=torch.int32, device="cpu")
    offsets = torch.arange(1, delta + 1, dtype=torch.int32, device="cpu")
    keys = (old_total - 16 + qi)[:, None] + offsets[None, :]
    rows = qi[:, None].expand(-1, delta)
    mask[0, keys >> 4, rows, keys & 15] = 0.0
    return True


def dense_ring_history(cache, slots, ends, width):
    """Gather a bounded chronological tail using graph-safe tensor indexing."""
    import torch
    start = (ends - width).clamp_min(0)
    indices = (start[:, None] + torch.arange(width, device=cache.device)) % cache.shape[1]
    return cache[slots[:, None], indices], ends.clamp(max=width)
