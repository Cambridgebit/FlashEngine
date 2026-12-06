"""CPU regressions for draft-only windows and independent ring storage."""
from collections import OrderedDict
from types import SimpleNamespace
import unittest

import torch

from flashengine.backends.ascend import Ascend310PBackend
from flashengine.engine.block_manager import BlockManager
from flashengine.engine.model_runner import ModelRunner
from flashengine.engine.sequence import Sequence
from flashengine.models.dflash import block_attention_mask
from flashengine.speculative.draft_ring import DraftRing, dense_ring_history
from flashengine.speculative.registry import block_draft_attention
from flashengine.speculative.runtime import BlockDraftRuntime


class DraftRingTest(unittest.TestCase):
    def setUp(self):
        old = Sequence.block_size
        self.addCleanup(setattr, Sequence, "block_size", old)
        Sequence.block_size = 16

    def test_window_preserves_checkpoint_causality_and_native_cap(self):
        cfg = SimpleNamespace(num_hidden_layers=2, layer_types=["full_attention", "sliding_attention"],
                              sliding_window=16)
        self.assertEqual(block_draft_attention(cfg), ((False, None), (True, 16)))
        cfg._flashengine_draft_window_size = 32
        self.assertEqual(block_draft_attention(cfg), ((False, 32), (True, 16)))
        cfg._flashengine_draft_window_size = 8
        self.assertEqual(block_draft_attention(cfg), ((False, 8), (True, 8)))

    def test_ring_page_table_wrap_and_independent_slots(self):
        for page in (16, 64, 256):
            ring = DraftRing(512, 8, page)
            for end in (0, 1, 511, 512, 513, ring.capacity - 2, ring.capacity,
                        ring.capacity + 1, 32768, 102400):
                table, rel = ring.page_table(2, end, 8)
                first = max(0, end - ring.window) // page * page
                self.assertEqual(rel, end + 8 - first)
                self.assertEqual(len(table), len(set(table)))
                self.assertTrue(all(2 * ring.pages <= p < 3 * ring.pages for p in table))
                for pos in range(first, end + 8):
                    offset = pos - first
                    self.assertEqual(table[offset // page] * page + offset % page,
                                     ring.physical_slot(2, pos))
                self.assertNotEqual(ring.physical_slot(1, end), ring.physical_slot(2, end))

    def test_dense_history_after_rejections_and_wrap(self):
        ring = DraftRing(32, 4, 16)
        cache = torch.full((2, ring.capacity, 1), -999, dtype=torch.int64)
        # Long prefill is trimmed to at most the visible aligned tail.
        end = 91
        for pos in range(ring.prefix_start(end), end):
            cache[0, pos % ring.capacity] = pos
        # Draft writes can be rejected; accepted target features must overwrite
        # them before they ever become visible to the next draft.
        for accepted in [1, 4, 2, 1, 3] * 50:
            for pos in range(end, end + ring.rows):
                cache[0, pos % ring.capacity] = -1
            for pos in range(end, end + accepted):
                cache[0, pos % ring.capacity] = pos
            end += accepted
            result, lengths = dense_ring_history(cache, torch.tensor([0]), torch.tensor([end]), ring.window)
            self.assertEqual(lengths.tolist(), [ring.window])
            self.assertEqual(result[0, :, 0].tolist(), list(range(end - ring.window, end)))
        # Reusing the slot with a short request must not expose stale history.
        cache[0, :3, 0] = torch.arange(3)
        cache[1, :2, 0] = torch.tensor([100, 101])
        result, lengths = dense_ring_history(cache, torch.tensor([0, 1]), torch.tensor([3, 2]), ring.window)
        self.assertEqual(lengths.tolist(), [3, 2])
        self.assertEqual(result[0, :3, 0].tolist(), [0, 1, 2])
        self.assertEqual(result[1, :2, 0].tolist(), [100, 101])

    def test_dense_cropped_mask_matches_full_attention(self):
        ring = DraftRing(32, 4, 16)
        end = 179
        torch.manual_seed(7)
        key = torch.randn(end + 4, 8)
        value = torch.randn(end + 4, 8)
        query = torch.randn(4, 8)
        cache_k = torch.zeros((1, ring.capacity, 8))
        cache_v = torch.zeros_like(cache_k)
        for pos in range(ring.prefix_start(end), end):
            cache_k[0, pos % ring.capacity] = key[pos]
            cache_v[0, pos % ring.capacity] = value[pos]
        tail_k, relative = dense_ring_history(cache_k, torch.tensor([0]), torch.tensor([end]), ring.window)
        tail_v, _ = dense_ring_history(cache_v, torch.tensor([0]), torch.tensor([end]), ring.window)
        for causal, window in ((False, 32), (True, 16), (False, 16)):
            full_mask = block_attention_mask(torch.tensor([end]), end, 4, causal, window)[0, 0]
            cropped_mask = block_attention_mask(relative, ring.window, 4, causal, window)[0, 0]
            cropped_k = torch.cat((tail_k[0], key[end:]))
            cropped_v = torch.cat((tail_v[0], value[end:]))
            expected = (query @ key.T).masked_fill(~full_mask, -torch.inf).softmax(-1) @ value
            actual = (query @ cropped_k.T).masked_fill(~cropped_mask, -torch.inf).softmax(-1) @ cropped_v
            torch.testing.assert_close(actual, expected)

    def make_runner(self, window=32):
        r = object.__new__(ModelRunner)
        r._df_ring = DraftRing(window, 4, 16)
        r.block_size = 16
        r.config = SimpleNamespace(enable_prefix_cache=True, spec_num_tokens=3, max_num_seqs=2,
                                   spec_method="dflash", dflash_max_spec_context=0)
        r.dflash_paged = False
        r._df_prefix_snapshots = OrderedDict()
        r._df_prefix_snapshot_limit = 1 << 20
        r._df_prefix_snapshot_bytes = 0
        r.df_prefix_snapshot_stats = {"saved": 0, "restored": 0, "evicted": 0}
        r._df_prefix_partial = {}
        r._df_prefix_hash_cursor = {}
        r._df_prefix_restored = set()
        r.draft_ctx_slots = {}
        r.spec_ctx_pending = {}
        r.spec_hidden = {}
        r.spec_carry = {}
        r._df_ctx_free = {0, 1}
        r.device = "cpu"
        r._df_pad_ctx_slot = 2
        return r

    def test_generated_prefix_tail_is_published_before_release(self):
        r = self.make_runner()
        r.config.spec_is_block_draft = True
        r.state_runtime = None
        bm = BlockManager(16,16)
        bm.prefix_tail_validator = r.draft_prefix_tail_validator()
        seq = Sequence(list(range(31)))
        bm.allocate(seq,0)
        seq.num_scheduled_tokens = 31
        r._save_ring_prefix_aux(seq,torch.arange(31).view(-1,1))
        bm.hash_blocks(seq)
        seq.num_cached_tokens = 31
        seq.append_token(31)
        for start,end in ((31,34),(34,39),(39,48),(48,51)):
            bm.ensure_capacity(seq,end+1)
            while len(seq) < end+1:
                seq.append_token(len(seq))
            r.spec_ctx_pending[seq.seq_id] = torch.arange(start,end).view(-1,1)
            r.commit_spec_prefix(seq,start,end)
            bm.hash_blocks(seq,start=start,end=end)
            seq.num_cached_tokens = end
        ids = seq.token_ids.copy()
        bm.deallocate(seq)
        fresh = Sequence(ids+[99])
        self.assertEqual(bm.can_allocate(fresh),3)
        bm.allocate(fresh,3)
        captured=[]
        r._project_ring_context=lambda aux,pos,slot,start: captured.extend(aux.flatten().tolist())
        r._restore_ring_prefix(fresh,0)
        self.assertEqual(captured,list(range(16,48)))

    def test_prefix_tail_restore_and_partial_chunk(self):
        r = self.make_runner()
        manager = BlockManager(32, 16)
        manager.prefix_tail_validator = r.draft_prefix_tail_validator()
        seq = Sequence(list(range(161)))
        manager.allocate(seq, 0)
        for end in (19, 35, 161):
            start = seq.num_cached_tokens
            seq.num_scheduled_tokens = end - start
            r._save_ring_prefix_aux(seq, torch.arange(start, end).view(-1, 1))
            manager.hash_blocks(seq)
            seq.num_cached_tokens = end
        self.assertEqual(r._df_prefix_snapshots[seq.block_table[1]][1].flatten().tolist(), list(range(16, 32)))
        manager.deallocate(seq)
        fresh = Sequence(list(range(162)))
        hit = manager.can_allocate(fresh)
        self.assertEqual(hit, 10)
        manager.allocate(fresh, hit)
        captured = []
        r._project_ring_context = lambda aux, positions, slot, start: captured.append(
            (aux.flatten().tolist(), positions.tolist(), slot, start))
        r._restore_ring_prefix(fresh, 1)
        self.assertEqual(captured, [(list(range(128, 160)), list(range(128, 160)), 1, 128)])
        last_id = fresh.block_table[9]
        manager.deallocate(fresh)
        # An evicted or mismatched tail snapshot must shorten the hit, not
        # restore an old sequence's ring.
        r._df_prefix_snapshots.pop(last_id)
        self.assertLess(manager.can_allocate(Sequence(list(range(162)))), 10)

    def test_prefix_full_page_boundary_and_recurrent_state(self):
        r = self.make_runner()
        manager = BlockManager(32, 16, keep_last_block_unhashed=True)
        manager.prefix_tail_validator = r.draft_prefix_tail_validator()
        seq = Sequence(list(range(160)))
        manager.allocate(seq, 0)
        seq.num_scheduled_tokens = 160
        r._save_ring_prefix_aux(seq, torch.arange(160).view(-1, 1))
        manager.hash_blocks(seq)
        ids = seq.block_table.copy()
        manager.deallocate(seq)
        self.assertEqual(manager.can_allocate(Sequence(list(range(160)))), 9)
        # Only the recurrent state at block 8 is recoverable; intersect both
        # validation constraints without requiring snapshots for early blocks.
        manager.prefix_state_validator = lambda block_id, h: block_id == ids[8]
        self.assertEqual(manager.can_allocate(Sequence(list(range(160)))), 9)
        manager.prefix_state_validator = lambda block_id, h: block_id == ids[7]
        self.assertEqual(manager.can_allocate(Sequence(list(range(160)))), 0)

    def test_partial_page_staging_is_stable_and_snapshots_own_data(self):
        r = self.make_runner()
        bm = BlockManager(16, 16)
        seq = Sequence(list(range(64)))
        bm.allocate(seq, 0)
        r._save_ring_prefix_aux(seq, torch.arange(5).view(-1,1), 0)
        first = r._df_prefix_partial[seq.seq_id]
        self.assertEqual(first[:2], (0,5))
        self.assertEqual(first[2].shape[0],16)
        for start,end in ((5,8),(8,11),(11,15)):
            r._save_ring_prefix_aux(seq,torch.arange(start,end).view(-1,1),start)
            current = r._df_prefix_partial[seq.seq_id]
            self.assertIs(current[2],first[2])
            self.assertEqual(current[1],end)
        r._save_ring_prefix_aux(seq,torch.arange(15,19).view(-1,1),15)
        snap = r._df_prefix_snapshots[seq.block_table[0]][1]
        with torch.inference_mode():
            first[2].zero_()
        self.assertEqual(snap.flatten().tolist(),list(range(16)))
        self.assertEqual(r._df_prefix_partial[seq.seq_id][:2],(16,3))

    def test_snapshot_read_waits_for_ready_event(self):
        r = self.make_runner()
        bm = BlockManager(16,16)
        seq = Sequence(list(range(32)))
        bm.allocate(seq,0)
        r._save_ring_prefix_aux(seq,torch.arange(32).view(-1,1),0)
        calls=[]
        class Event:
            def synchronize(self):
                calls.append("ready")
        key=seq.block_table[0]
        h,a,_,size=r._df_prefix_snapshots[key]
        r._df_prefix_snapshots[key]=(h,a,Event(),size)
        seq.num_cached_tokens=32
        r._project_ring_context=lambda *args: calls.append("project")
        r._restore_ring_prefix(seq,0)
        self.assertEqual(calls,["ready","project"])

    def test_snapshot_budget_and_slot_release(self):
        r = self.make_runner()
        r._df_prefix_snapshot_limit = 32
        for i in range(10):
            r._save_ring_prefix_block(i, i + 100, torch.ones(4, dtype=torch.float32))
        self.assertLessEqual(r._df_prefix_snapshot_bytes, 32)
        self.assertEqual(len(r._df_prefix_snapshots), 2)
        self.assertEqual(r.df_prefix_snapshot_stats["evicted"], 8)
        seq = Sequence([1, 2, 3])
        slot = r._df_ctx_get_or_alloc(seq)
        r.spec_ctx_pending[seq.seq_id] = torch.ones(1)
        r._df_prefix_partial[seq.seq_id] = (0, torch.ones(1))
        r._df_prefix_hash_cursor[seq.seq_id] = (1, 123)
        r._df_prefix_restored.add(seq.seq_id)
        BlockDraftRuntime(r).drop_state(seq.seq_id)
        self.assertIn(slot, r._df_ctx_free)
        self.assertNotIn(seq.seq_id, r.spec_ctx_pending)
        self.assertNotIn(seq.seq_id, r._df_prefix_partial)
        self.assertNotIn(seq.seq_id, r._df_prefix_hash_cursor)
        self.assertNotIn(seq.seq_id, r._df_prefix_restored)

    def test_paged_graph_metadata_is_bounded_and_target_is_unchanged(self):
        r = self.make_runner()
        ring = r._df_ring
        r.dflash_paged = True
        r.state_runtime = None
        r.draft_model = SimpleNamespace(query_rows=lambda k: k + 1)
        r._pin_M, r._pin_W = 2, 200
        r._df_legacy_graph_pages = 4096
        r._df_legacy_limits = {(False, 32): 4096, (True, 16): 4096}
        r._df_paged_graph_buffers, r._df_ring_host_buffers, r._df_paged_windows = {}, {}, {}
        r._sg = {}
        r.backend = object.__new__(Ascend310PBackend)
        r.backend._splitfuse_v2 = None
        r.backend._cast_legacy_mask = lambda mask, device: mask
        class Blob:
            def __init__(self):
                self.data = {"btables": torch.arange(400).view(2, 200),
                             "df_l1": torch.zeros(2, dtype=torch.int64),
                             "df_c": torch.zeros(2, dtype=torch.int64),
                             "df_ctxslot": torch.zeros(2, dtype=torch.int64),
                             "df_total_lens": torch.zeros(2, dtype=torch.int64)}
                for name in ("df_ctx_pos", "df_ctx_phys_slots", "df_query_slots"):
                    self.data[name] = torch.zeros((2, 4), dtype=torch.int64)
            def view_i64(self, name, shape=None):
                return self.data[name] if shape is None else self.data[name].view(shape)
        r._sblob = Blob()
        target_before = r._sblob.data["btables"].clone()
        original = None
        for end in (6, 47, 99, 32768, 102400):
            seqs = [Sequence([1] * (end + 1)), Sequence([2] * 10)]
            r.draft_ctx_slots = {seqs[0].seq_id: 0, seqs[1].seq_id: 1}
            # Deliberately no target block_table: draft must not call _slot_of.
            r.spec_ctx_pending = {seqs[0].seq_id: torch.zeros(2, 1)}
            r._fill_df_meta(seqs)
            self.assertEqual(r._sblob.data["df_query_slots"][0].tolist(),
                             [ring.physical_slot(0, p) for p in range(end, end + 4)])
            self.assertEqual(r._sblob.data["df_ctx_phys_slots"][0].tolist(),
                             [ring.physical_slot(0, p) for p in range(end - 2, end + 2)])
            r._prepare_df_paged_windows(2, 9999, graph=True)
            buffers = r._df_paged_graph_buffers[2]
            if original is None:
                original = buffers.copy()
            for (causal, window), (table, lengths, mask) in buffers.items():
                self.assertIs(table, original[(causal, window)][0])
                self.assertLessEqual(table.shape[1], ring.pages)
                rel = int(lengths[0])
                first = end + 4 - rel
                mask = mask.permute(0, 2, 1, 3).reshape(-1, table.shape[1] * 16)
                for q in range(4):
                    visible = []
                    for j in range(rel):
                        if mask[q, j] == 0:
                            visible.append(int(table[0, j // 16]) * 16 + j % 16)
                    expected = [ring.physical_slot(0, pos) for pos in range(first, end + 4)
                                if (0 <= end + q - pos < window if causal
                                    else abs(end + q - pos) < window)]
                    self.assertEqual(visible, expected)
            torch.testing.assert_close(r._sblob.data["btables"], target_before)
            self.assertFalse(r.needs_target_only_spec_round(seqs[0]))


if __name__ == "__main__":
    unittest.main()
