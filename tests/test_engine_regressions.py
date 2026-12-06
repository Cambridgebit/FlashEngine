"""Host-side regression tests for engine scheduling and resource lifecycle."""
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import weakref
import gc

from flashengine.engine.block_manager import BlockManager
from flashengine.engine.scheduler import Scheduler
from flashengine.engine.sequence import Sequence, SequenceStatus
from flashengine.sampling_params import SamplingParams
from flashengine.engine.llm_engine import LLMEngine
import flashengine.backends as backends


class EngineRegressionTest(unittest.TestCase):
    def setUp(self):
        previous = Sequence.block_size
        self.addCleanup(setattr, Sequence, "block_size", previous)
        Sequence.block_size = 16

    def scheduler(self, blocks=3, **overrides):
        options = dict(
            max_num_seqs=2, max_num_batched_tokens=8,
            enable_chunked_prefill=True, max_num_partial_prefills=1,
            eos=-1, kvcache_block_size=16, max_model_len=128,
            num_kvcache_blocks=blocks, enable_prefix_cache=False,
            keep_last_block_unhashed=False,
            backend_impl=SimpleNamespace(reserve_dummy_kv_block=lambda: False),
        )
        options.update(overrides)
        return Scheduler(SimpleNamespace(**options))

    def assert_pool_consistent(self, scheduler):
        manager = scheduler.block_manager
        self.assertEqual(len(manager.free_block_ids) + len(manager.used_block_ids),
                         len(manager.blocks))
        self.assertFalse(set(manager.free_block_ids) & manager.used_block_ids)
        for block in manager.blocks:
            refs = sum(seq.block_table.count(block.block_id)
                       for seq in (*scheduler.running, *scheduler.waiting))
            self.assertEqual(block.ref_count, refs)

    def test_engine_memory_quota_and_physical_free_are_independent(self):
        from flashengine.engine.memory import plan_kv_memory, MemoryBudgetError
        kw = dict(total=1000, free=400, resident=200, workspace=20,
                  block_bytes=10, utilization=.5, reserve_bytes=10, graph_bytes=30)
        plan = plan_kv_memory(**kw)
        self.assertEqual(plan.engine_budget_bytes,500)
        self.assertEqual(plan.num_blocks,25)
        self.assertEqual(plan_kv_memory(**dict(kw,free=180)).num_blocks,12)
        self.assertEqual(plan_kv_memory(**dict(kw,budget_bytes=400)).num_blocks,15)
        with self.assertRaises(MemoryBudgetError):
            plan_kv_memory(**dict(kw,requested_blocks=26))

    def test_weight_storage_audit_counts_tied_tensors_once(self):
        import torch
        from flashengine.engine.memory import audit_weight_storage
        m = torch.nn.Module()
        m.a = torch.nn.Linear(8,16,bias=False)
        m.b = torch.nn.Linear(8,16,bias=False)
        m.b.weight = m.a.weight
        a = audit_weight_storage(("target",m))
        self.assertEqual(a["logical_bytes"],2*8*16*4)
        self.assertEqual(a["unique_storage_bytes"],8*16*4)
        self.assertEqual(a["aliases"],[("target.a.weight","target.b.weight")])
        self.assertFalse(a["uninspectable"])

    def test_graph_memory_uses_allocator_deltas_not_global_usage(self):
        from flashengine.engine.memory import graph_memory_delta
        before=dict(resident_bytes=100,reserved_bytes=128,peak_bytes=100,free_bytes=500)
        after=dict(resident_bytes=120,reserved_bytes=160,peak_bytes=150,free_bytes=200)
        self.assertEqual(graph_memory_delta(before,after),
                         dict(allocated_bytes=20,reserved_bytes=32,
                              peak_extra_bytes=50,device_used_delta_bytes=300))

    def test_overlap_hash_preparation_never_mutates_pool(self):
        sch=self.scheduler(blocks=12,enable_prefix_cache=True)
        bm=sch.block_manager
        seq=Sequence(list(range(65)))
        sch.add(seq)
        self.assertTrue(sch.has_waiting_prefix_work())
        before=(list(bm.free_block_ids),dict(bm.hash_to_block_id))
        sch.prepare_waiting_prefix()
        self.assertFalse(sch.has_waiting_prefix_work())
        self.assertEqual(before,(list(bm.free_block_ids),dict(bm.hash_to_block_id)))
        expected=bm.can_allocate(seq)
        with patch.object(bm,"compute_hash",side_effect=AssertionError("duplicate hash")):
            self.assertEqual(bm.can_allocate(seq),expected)
        seq.append_token(77)
        self.assertTrue(sch.has_waiting_prefix_work())
        sch.prepare_waiting_prefix()
        self.assertFalse(sch.has_waiting_prefix_work())

    def test_partial_prefill_not_blocked_by_preempted_decode(self):
        scheduler = self.scheduler()
        seqs = [Sequence([1] * 15, SamplingParams(max_tokens=10)),
                Sequence([2] * 17, SamplingParams(max_tokens=10))]
        for seq in seqs:
            scheduler.add(seq)
        for _ in range(100):
            if scheduler.is_finished():
                break
            batch, prefill = scheduler.schedule()
            scheduler.postprocess(batch, [3] * len(batch), prefill)
            self.assert_pool_consistent(scheduler)
        self.assertTrue(scheduler.is_finished())
        self.assertTrue(all(seq.num_completion_tokens == 10 for seq in seqs))
        self.assertGreater(scheduler.stats["preemptions"], 0)

    def test_spec_commit_registers_verified_pages_not_bonus(self):
        scheduler = self.scheduler(blocks=12, enable_prefix_cache=True)
        seq = Sequence(list(range(15)), SamplingParams(max_tokens=20))
        bm = scheduler.block_manager
        bm.allocate(seq, 0)
        seq.num_scheduled_tokens = 15
        scheduler.running.append(seq)
        seq.status = SequenceStatus.RUNNING
        scheduler.postprocess([seq], [15], True)
        self.assertEqual(len(seq), 16)
        bm.ensure_capacity(seq, 20)
        calls = []
        scheduler.commit_spec([seq], [[16, 17, 18]], lambda q, a, b: calls.append((a,b)))
        self.assertEqual(calls, [(15,18)])
        self.assertEqual(seq.num_cached_tokens,18)
        self.assertNotEqual(bm.blocks[seq.block_table[0]].hash,-1)
        self.assertEqual(bm.blocks[seq.block_table[1]].hash,-1)
        bm.ensure_capacity(seq, 33)
        scheduler.commit_spec([seq], [list(range(19,32))])
        self.assertEqual(len(seq),32)
        self.assertEqual(bm.blocks[seq.block_table[1]].hash,-1)
        scheduler.commit_spec([seq], [[32]])
        self.assertNotEqual(bm.blocks[seq.block_table[1]].hash,-1)
        fresh = Sequence(seq.token_ids + [99])
        self.assertEqual(bm.can_allocate(fresh),2)

    def test_cache_admission_bypasses_blocked_head_once(self):
        scheduler = self.scheduler(blocks=5, max_num_seqs=3, max_num_batched_tokens=64,
                                   enable_prefix_cache=True)
        bm = scheduler.block_manager
        running = Sequence([1]*17)
        bm.allocate(running,0)
        running.num_scheduled_tokens = 17
        bm.hash_blocks(running)
        running.num_cached_tokens = 17
        running.status = SequenceStatus.RUNNING
        scheduler.running.append(running)
        head = Sequence([2]*64)
        cached = Sequence([1]*16+[3])
        scheduler.add(head)
        scheduler.add(cached)
        self.assertEqual(scheduler._schedule_prefill(),[cached])
        self.assertIs(scheduler.waiting[0],head)
        self.assertTrue(head._prefill_bypassed)

    def test_atomic_spec_reservation(self):
        manager = BlockManager(2, 16)
        seq = Sequence([1] * 15)
        manager.allocate(seq, 0)
        before = list(manager.free_block_ids)
        self.assertFalse(manager.ensure_capacity(seq, 48))
        self.assertEqual(list(manager.free_block_ids), before)
        self.assertEqual(len(seq.block_table), 1)

    def test_spec_pressure_preempts_other_request_not_speculation(self):
        scheduler = self.scheduler(blocks=2)
        seqs = [Sequence([1] * 14, SamplingParams(max_tokens=32)),
                Sequence([2] * 14, SamplingParams(max_tokens=32))]
        for seq in seqs:
            scheduler.block_manager.allocate(seq, 0)
            seq.status = SequenceStatus.RUNNING
            scheduler.running.append(seq)
        active, capped = scheduler.prepare_spec_round(7)
        self.assertEqual(active, [seqs[0]])
        self.assertFalse(capped)
        self.assertEqual(len(seqs[0].block_table), 2)
        self.assertEqual(list(scheduler.waiting), [seqs[1]])
        self.assertEqual(scheduler.stats["preemptions"], 1)
        self.assert_pool_consistent(scheduler)

    def test_existing_context_or_backend_limit_does_not_overreserve(self):
        for limit, predicate in [(128, lambda seq: True), (18, lambda seq: False)]:
            with self.subTest(limit=limit):
                scheduler = self.scheduler(blocks=2, max_model_len=limit)
                seq = Sequence([1] * 14, SamplingParams(max_tokens=32))
                scheduler.block_manager.allocate(seq, 0)
                seq.status = SequenceStatus.RUNNING
                scheduler.running.append(seq)
                active, _ = scheduler.prepare_spec_round(7, predicate)
                self.assertEqual(active, [seq])
                self.assertEqual(len(seq.block_table), 1)

    def test_short_output_still_reserves_full_spec_round(self):
        scheduler = self.scheduler(blocks=2)
        seq = Sequence([1] * 14, SamplingParams(max_tokens=2))
        scheduler.block_manager.allocate(seq, 0)
        seq.status = SequenceStatus.RUNNING
        scheduler.running.append(seq)
        active, _ = scheduler.prepare_spec_round(7)
        self.assertEqual(active, [seq])
        self.assertEqual(len(seq.block_table), 2)

    def test_bonus_token_does_not_reserve_an_unwritten_page(self):
        scheduler = self.scheduler(blocks=1)
        seq = Sequence([1] * 9, SamplingParams(max_tokens=32))
        scheduler.block_manager.allocate(seq, 0)
        seq.status = SequenceStatus.RUNNING
        scheduler.running.append(seq)
        active, _ = scheduler.prepare_spec_round(7)
        self.assertEqual(active, [seq])
        self.assertEqual(len(seq.block_table), 1)
        self.assertEqual(scheduler.stats["preemptions"], 0)

    def test_spec_step_keeps_full_round_under_pressure(self):
        scheduler = self.scheduler(blocks=2)
        seqs = [Sequence([1] * 14, SamplingParams(max_tokens=8)),
                Sequence([2] * 14, SamplingParams(max_tokens=8))]
        for seq in seqs:
            scheduler.block_manager.allocate(seq, 0)
            seq.status = SequenceStatus.RUNNING
            scheduler.running.append(seq)
        calls = []
        def call(method, *args):
            calls.append(method)
            if method == "spec_round":
                return [[3] * 8 for _ in args[0]]
            if method == "drop_seq_state":
                return None
            raise AssertionError(f"Unexpected model path: {method}")

        engine = object.__new__(LLMEngine)
        engine.scheduler = scheduler
        engine.config = SimpleNamespace(max_model_len=128)
        engine.observer = None
        engine.model_runner = SimpleNamespace(
            config=SimpleNamespace(spec_num_tokens=7),
            needs_target_only_spec_round=lambda seq: False,
            call=call,
        )
        outputs, _ = engine._step_spec()
        self.assertEqual(outputs, [(seqs[0].seq_id, [3] * 8)])
        self.assertIn("spec_round", calls)
        self.assertNotIn("context_limited_spec_round", calls)
        self.assertEqual(list(scheduler.waiting), [seqs[1]])
        self.assert_pool_consistent(scheduler)

    def test_spec_request_capacity_includes_verify_slack(self):
        from flashengine.engine.requests import EngineRequests, RequestCapacityError

        engine = EngineRequests()
        engine.scheduler = self.scheduler(blocks=1)
        engine.config = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=100),
            max_model_len=128, kvcache_block_size=16,
            max_pending_requests=8, spec_model="draft", spec_num_tokens=7,
        )
        with self.assertRaisesRegex(RequestCapacityError, "full speculative round"):
            engine.add_request([1] * 14, SamplingParams(max_tokens=2))
        self.assertTrue(engine.scheduler.is_finished())
        engine.add_request([1] * 14, SamplingParams(max_tokens=1))

    def test_lease_checks_entire_pool_before_breaking_pin(self):
        manager = BlockManager(513, 16)
        for block in manager.blocks[:512]:
            block.pin_until = time.monotonic() + 300
        self.assertEqual(manager._allocate_block(), 512)
        self.assertEqual(manager.evict_stats["lease_broken"], 0)

    def test_evicted_child_edges_are_removed(self):
        manager = BlockManager(2, 16)
        for i in range(1000):
            seq = Sequence([1] * 16 + [i + 2] * 16)
            manager.allocate(seq, manager.can_allocate(seq))
            seq.num_scheduled_tokens = seq.num_tokens - seq.num_cached_tokens
            manager.hash_blocks(seq)
            parent_id, child_id = seq.block_table
            self.assertEqual(manager.blocks[parent_id].children,
                             {manager.blocks[child_id].hash})
            manager.deallocate(seq)
        self.assertEqual(len(manager.hash_to_block_id), 2)

    def test_duplicate_child_replaces_topology_edge(self):
        manager = BlockManager(4, 16)
        a, b = (Sequence([1] * 16 + [2] * 16) for _ in range(2))
        for seq in (a, b):
            manager.allocate(seq, manager.can_allocate(seq))
        for seq in (a, b):
            seq.num_scheduled_tokens = seq.num_tokens
            manager.hash_blocks(seq)
        self.assertFalse(manager.blocks[a.block_table[0]].children)
        self.assertEqual(manager.blocks[b.block_table[0]].children,
                         {manager.blocks[b.block_table[1]].hash})
        manager.deallocate(a)
        manager.deallocate(b)

    def test_backend_mismatch_is_explicit(self):
        backend = SimpleNamespace(name="cuda")
        with patch.object(backends, "_backend", backend):
            self.assertIs(backends.get_backend(), backend)
            self.assertIs(backends.get_backend("CUDA"), backend)
            with self.assertRaisesRegex(RuntimeError, "cannot switch"):
                backends.get_backend("ascend310p")

    def test_eos_only_is_empty(self):
        engine = object.__new__(LLMEngine)
        engine.config = SimpleNamespace(eos=7, eos_ids=(7, 8))
        self.assertEqual(engine._trim_stop_tokens([7]), [])
        self.assertEqual(engine._trim_stop_tokens([8, 7]), [])
        self.assertEqual(engine._trim_stop_tokens([1, 7]), [1])
        self.assertEqual(engine._trim_stop_tokens([1]), [1])

    def test_close_releases_lease_listener(self):
        class State:
            def pin(self, *args):
                pass

        class Runner:
            def __init__(self, state):
                self.state = state

            def call(self, method):
                self.state = None

        engine = object.__new__(LLMEngine)
        engine.scheduler = self.scheduler()
        state = State()
        ref = weakref.ref(state)
        engine.model_runner = Runner(state)
        engine.scheduler.block_manager.lease_listener = state.pin
        del state
        engine._close()
        gc.collect()
        self.assertIsNone(engine.scheduler.block_manager.lease_listener)
        self.assertIsNone(ref())


if __name__ == "__main__":
    unittest.main()
