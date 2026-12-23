"""块草稿状态与快照缓存的生命周期回归。"""
from types import SimpleNamespace
import unittest

from flashengine.speculative.block_state import BlockDraftWorkspace

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from flashengine.speculative.prefix_cache import DraftPrefixCache


class BlockDraftWorkspaceTest(unittest.TestCase):
    def test_allocate_release_and_clear(self):
        state = BlockDraftWorkspace(2)
        self.assertEqual(state.pad_ctx_slot, 2)
        first = state.slot_for(10)
        second = state.slot_for(11)
        self.assertEqual({first, second}, {0, 1})
        self.assertEqual(state.slot_for(10), first)
        with self.assertRaises(RuntimeError):
            state.slot_for(12)
        state.set_pending(10, None)
        state.release(10)
        self.assertEqual(state.slot_for(12), first)
        state.release(99)
        state.clear()
        self.assertEqual(set(state.slots), set())
        self.assertEqual(state.slot_for(20) in (0, 1), True)

    @unittest.skipIf(torch is None, "requires PyTorch")
    def test_pending_buffer_is_reused_per_request(self):
        state = BlockDraftWorkspace(1)
        source = torch.zeros(3, 4)
        first = state.pending_buffer(7, source)
        first.copy_(source)
        self.assertIs(state.pending_buffer(7, source), first)
        state.publish_pending(7, 2)
        self.assertEqual(state.pending(7).shape, (2, 4))
        pending = state.take_pending(7)
        self.assertEqual(pending.shape, (2, 4))
        self.assertIsNone(state.take_pending(7))
        state.release(7)
        self.assertNotIn(7, state.pending_buffers)


@unittest.skipIf(torch is None, "requires PyTorch")
class DraftPrefixCacheTest(unittest.TestCase):
    def setUp(self):
        self.runner = SimpleNamespace(backend=None)
        self.cache = DraftPrefixCache(self.runner, limit_bytes=10)

    def test_lru_limit_and_stats(self):
        self.assertTrue(self.cache._insert(1, 101, ("k1", "v1"), 6))
        self.assertTrue(self.cache._insert(2, 102, ("k2", "v2"), 4))
        self.assertEqual(self.cache.bytes, 10)
        self.assertTrue(self.cache.has_snapshot(2, 102))
        self.assertFalse(self.cache.has_snapshot(2, 999))
        self.assertTrue(self.cache._insert(3, 103, ("k3", "v3"), 2))
        self.assertFalse(self.cache.has_snapshot(1, 101))
        self.assertEqual(self.cache.bytes, 6)
        self.assertEqual(self.cache.stats, {"saved": 3, "restored": 0, "evicted": 1})
        self.assertEqual(self.cache.snapshot_stats()["bytes"], 6)
        self.cache.reset_stats()
        self.assertEqual(self.cache.stats, {"saved": 0, "restored": 0, "evicted": 0})
        self.assertEqual(self.cache.bytes, 6)

    def test_request_state_drop_and_clear(self):
        self.cache.partial[5] = (0, 1, None)
        self.cache.hash_cursor[5] = (1, 2)
        self.cache.mark_restored(5)
        self.assertTrue(self.cache.was_restored(5))
        self.cache.drop_request(5)
        self.assertFalse(self.cache.was_restored(5))
        self.assertNotIn(5, self.cache.partial)
        self.cache.mark_restored(6)
        self.cache.clear_requests()
        self.assertFalse(self.cache.was_restored(6))


if __name__ == "__main__":
    unittest.main()
