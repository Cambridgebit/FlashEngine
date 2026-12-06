"""Graph coverage, target/draft metadata isolation and CUDA ring kernels."""
import os
import unittest
from types import SimpleNamespace

import torch

from flashengine.speculative.graph_policy import (
    context_buckets, capture_full_context, select_captured_context,
)
from flashengine.speculative.draft_ring import DraftRing
from flashengine.engine.model_runner import MetaBlob, ModelRunner
from flashengine.engine.sequence import Sequence
from flashengine.sampling_params import SamplingParams


class SpecGraphPolicyTest(unittest.TestCase):
    def test_cuda_covers_full_target_context_and_ring_is_independent(self):
        self.assertEqual(context_buckets(8192, "cuda", False), [2048, 8192])
        self.assertEqual(context_buckets(8192, "cuda", True), [8192])
        self.assertTrue(capture_full_context([2048, 8192], "cuda"))
        self.assertFalse(capture_full_context([2048, 8192], "cuda", "0"))
        self.assertEqual(context_buckets(8192, "cuda", True, "2048,4096"),
                         [2048, 4096, 8192])
        self.assertTrue(capture_full_context([2048, 8192], "ascend310p"))
        for backend in ("corex", "ascend310p"):
            self.assertEqual(context_buckets(131072, backend, True), [131072])
            self.assertTrue(capture_full_context([2048, 131072], backend))
            self.assertFalse(capture_full_context([2048, 131072], backend, "0"))

    def test_select_only_captured_safe_context(self):
        graphs = {(1, 2048): object(), (1, 4096): object(), 1: object(),
                  (2, 2048): object()}
        self.assertEqual(select_captured_context(graphs, 1, 2048, 8192), 2048)
        self.assertEqual(select_captured_context(graphs, 1, 2049, 8192), 4096)
        self.assertEqual(select_captured_context(graphs, 1, 6000, 8192), 0)
        self.assertIsNone(select_captured_context(graphs, 2, 2049, 8192))
        self.assertIsNone(select_captured_context(graphs, 1, 8193, 8192))
        self.assertEqual(select_captured_context({1: object()}, 1, 200, 8192), 0)

    def test_target_bound_does_not_shrink_with_draft_window(self):
        r = object.__new__(ModelRunner)
        r.config = SimpleNamespace(max_model_len=8192)
        r._df_ctx_active = None
        r._df_ring = DraftRing(512, 5, 256)
        r.dflash_paged = False
        self.assertEqual(r._ctx_bound(), 8192)
        self.assertEqual(r._draft_ctx_bound(), 512)
        r._df_ctx_active = 2048
        self.assertEqual(r._ctx_bound(), 2048)
        self.assertEqual(r._draft_ctx_bound(), 512)
        r.dflash_paged = True
        self.assertEqual(r._draft_ctx_bound(), r._df_ring.capacity)

    def test_block_host_metadata_matches_existing_path(self):
        old_block_size = Sequence.block_size
        self.addCleanup(setattr, Sequence, "block_size", old_block_size)
        Sequence.block_size = 16
        for paged in (False, True):
            with self.subTest(paged=paged):
                r = object.__new__(ModelRunner)
                r.config = SimpleNamespace(spec_num_tokens=4, spec_is_block_draft=False,
                                           model_config=SimpleNamespace(vocab_size=100))
                r.draft_config = SimpleNamespace(draft_vocab_size=80)
                r._pin_M, r._pin_W, r.block_size = 2, 8, 16
                r.word_filter = None
                r.paged_context_attn = paged
                r._graph_pad_block = lambda: -1
                M, W, k, rows = 2, 8, 4, 5
                i64 = [('chain_tokens', M), ('chain_pos', k*M), ('chain_ctxlen', k*M),
                       ('chain_slots', k*M), ('v_pos', rows*M), ('v_slots', rows*M),
                       ('v_cu_k', M+1), ('ctopks', M), ('v_topks', rows*M),
                       ('btables', M*W), ('v_ctx_lens', rows*M),
                       ('v_btables_exp', rows*M*W if paged else 0)]
                f32 = [('ctemps', M), ('ctopps', M), ('v_temps', rows*M), ('v_topps', rows*M)]
                r._sblob = MetaBlob(i64, f32, "cpu")
                a = Sequence(list(range(31)), SamplingParams(temperature=0.5, top_p=0.8, top_k=7))
                b = Sequence(list(range(47)), SamplingParams(temperature=0.0))
                a.block_table = [0, 2, 5]
                b.block_table = [1, 3, 4, 6]
                seqs = [a, b]
                self.assertEqual(r._fill_spec_meta(seqs), 2)
                names = ('chain_tokens', 'v_pos', 'v_slots', 'v_cu_k', 'ctopks',
                         'v_topks', 'btables', 'v_ctx_lens', 'v_btables_exp')
                expected_i = {name:r._sblob.view_i64(name).clone() for name in names}
                expected_f = r._sblob.f32.clone()
                r._sblob.i64.zero_()
                r._sblob.f32.zero_()
                r.config.spec_is_block_draft = True
                self.assertEqual(r._fill_spec_meta(seqs), 2)
                for name, expected in expected_i.items():
                    torch.testing.assert_close(r._sblob.view_i64(name), expected)
                torch.testing.assert_close(r._sblob.f32, expected_f)
                self.assertEqual(r._sblob.view_i64("chain_pos").count_nonzero().item(), 0)

    def test_narrow_context_uses_matching_greedy_graph(self):
        r = object.__new__(ModelRunner)
        r._df_ctx_width = 2048
        r._spec_batch_greedy = True
        r._push_spec_meta = lambda: None
        calls = []
        key = (1,2048)
        r.spec_graphs = {key: SimpleNamespace(replay=lambda: calls.append("sampling"))}
        r.spec_greedy_graphs = {key: SimpleNamespace(replay=lambda: calls.append("greedy"))}
        r.spec_graph_stats = {"replay":0,"greedy_replays":0,"bucket_hits":{}}
        r._replay_spec_graph(1)
        self.assertEqual(calls,["greedy"])
        self.assertEqual(r.spec_graph_stats["greedy_replays"],1)
        self.assertEqual(r.spec_graph_stats["bucket_hits"],{1:1})

    def test_attention_dispatch_keeps_verify_distinct_from_prefill_and_decode(self):
        from flashengine.layers.attention import Attention
        from flashengine.utils.context import set_context, reset_context
        from unittest.mock import patch
        calls = []
        backend = SimpleNamespace(
            supports_paged_context_attn=False, supports_prefix_cache_attn=True,
            store_kvcache=lambda *a: calls.append("store"),
            verify_attention=lambda *a: calls.append("verify") or a[0],
            prefill_attention=lambda *a: calls.append("prefill") or a[0],
            decode_attention=lambda *a: calls.append("decode") or a[0])
        with patch("flashengine.layers.attention.get_backend", return_value=backend):
            layer = Attention(2, 4, .5, 1)
        layer.k_cache = layer.v_cache = torch.zeros(1, 16, 1, 4)
        q = torch.zeros(5, 2, 4)
        k = v = torch.zeros(5, 1, 4)
        try:
            for is_prefill, rows, kernel, expected in (
                (True, 5, "varlen", "verify"), (True, 5, "pa", "verify"),
                (True, 0, "", "prefill"), (False, 0, "", "decode"),
            ):
                calls.clear()
                set_context(is_prefill, spec_verify_rows=rows, spec_verify_kernel=kernel)
                self.assertIs(layer(q,k,v),q)
                self.assertEqual(calls,["store",expected])
        finally:
            reset_context()

    def test_backend_owned_verify_policy_and_corex_adapter(self):
        import importlib.util
        import sys
        from types import ModuleType
        from unittest.mock import patch
        from pathlib import Path
        from flashengine.backends.cuda import CUDABackend
        from flashengine.backends.ascend import Ascend310PBackend
        from flashengine.utils.context import Context
        config = SimpleNamespace(spec_is_block_draft=True, max_model_len=8192,
                                 kvcache_block_size=16)
        cuda = object.__new__(CUDABackend)
        cuda.flashinfer = None
        cuda.supports_spec_multiquery_verify = True
        cuda.spec_verify_split_threshold = 2048
        policy = cuda.verify_policy(config)
        self.assertEqual((policy.kernel,policy.context_ladder,policy.greedy_buckets),
                         ("splitkv","2048",True))
        self.assertFalse(policy.per_query)
        config.spec_is_block_draft = False
        self.assertEqual(cuda.verify_policy(config).kernel,"varlen")
        config.spec_is_block_draft = True
        ascend = object.__new__(Ascend310PBackend)
        for multi in (False, True):
            ascend.supports_spec_multiquery_verify = multi
            policy = ascend.verify_policy(config)
            self.assertEqual(policy.kernel,"splitfuse" if multi else "pa")
            self.assertEqual(policy.per_query,not multi)
            self.assertEqual(policy.device_expand,not multi)
            self.assertEqual(policy.graph_pages,512)
            self.assertTrue(policy.pad_cumulative)
        calls = []
        fake = ModuleType("ixformer.contrib.vllm_flash_attn")
        fake.flash_attn_varlen_func = lambda q,*a,**kw: q
        def paged(q,k,v,**kw):
            calls.append((q.shape,kw))
            return q
        fake.flash_attn_with_kvcache = paged
        stubs = {name:ModuleType(name) for name in
                 ("ixformer","ixformer.inference","ixformer.inference.functions","ixformer.contrib")}
        stubs[fake.__name__] = fake
        source = Path(__file__).resolve().parents[1] / "flashengine/backends/corex.py"
        spec = importlib.util.spec_from_file_location("flashengine.backends._corex_contract_test",source)
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,stubs):
            spec.loader.exec_module(module)
        with patch.dict(os.environ,{"FLASHENGINE_COREX_VERIFY_ATTENTION":"paged"}):
            corex = module.CoreXBackend()
        self.assertEqual(corex.verify_policy(config).kernel,"ixformer_paged")
        q = torch.zeros(10,4,128)
        kv = torch.zeros(3,2,16,128)
        lengths = torch.tensor([19,37],dtype=torch.int32)
        table = torch.tensor([[1,0,0],[2,0,1]],dtype=torch.int32)
        lengths = (lengths[:,None]-4+torch.arange(5,dtype=torch.int32)).flatten()
        table = table.repeat_interleave(5,dim=0)
        ctx = Context(is_prefill=True,spec_verify_rows=5,
                      spec_verify_kernel="ixformer_paged",spec_verify_graph=True,
                      context_lens=lengths,block_tables=table,max_seqlen_k=8192)
        torch.testing.assert_close(corex.verify_attention(q,kv,kv,ctx,.125),q)
        shape,kw = calls[0]
        self.assertEqual(shape,(10,1,4,128))
        self.assertIs(kw["cache_seqlens"],lengths)
        self.assertIs(kw["block_table"],table)
        self.assertTrue(kw["causal"] and kw["use_cuda_graph"])
        self.assertNotIn("num_splits",kw)

    def test_verify_native_sampler_preserves_greedy_and_filter_order(self):
        from flashengine.layers.sampler import Sampler
        s = Sampler()
        captured = {}
        def native(logits,k,p,**kw):
            captured.update(logits=logits,k=k,p=p,**kw)
            return torch.tensor([0,2],dtype=torch.int32)
        s.verify_native_op=native
        logits=torch.tensor([[1.,3.,2.],[1.,2.,3.]])
        t=torch.tensor([0.,.5])
        ks=torch.tensor([99,2])
        ps=torch.tensor([1.,.8])
        self.assertEqual(s.forward_verify_native(logits,t,ps,ks).tolist(),[1,2])
        self.assertEqual(captured["filter_apply_order"],"top_k_first")
        self.assertEqual(captured["k"].tolist(),[3,2])
        torch.testing.assert_close(captured["logits"],torch.tensor([[1.,3.,2.],[2.,4.,6.]]))

    def test_phase_stats_aggregate_by_execution_path(self):
        r = object.__new__(ModelRunner)
        r._df_profile_enabled = True
        r._df_profile_stats = {}
        class Event:
            def __init__(self, time):
                self.time = time
            def synchronize(self):
                pass
            def elapsed_time(self, end):
                return end.time-self.time
        events = [Event(i) for i in (0,1,3,7,14,15)]
        r._df_profile_collect("graph", events, 2, 4)
        r._df_profile_collect("graph", events, 3, 5)
        r._df_profile_collect("eager", events, 6, 8)
        self.assertEqual(r._df_profile_stats["graph"]["rounds"], 2)
        self.assertEqual(r._df_profile_stats["graph"]["draft"], 8)
        self.assertEqual(r._df_profile_stats["graph"]["verify"], 14)
        self.assertEqual(r._df_profile_stats["eager"]["metadata_host"], 6)


@unittest.skipUnless(os.getenv("FLASHENGINE_TEST_CUDA_RING") == "1" and torch.cuda.is_available(),
                     "set FLASHENGINE_TEST_CUDA_RING=1 on a CUDA device")
class CudaRingKernelTest(unittest.TestCase):
    def test_target_splitkv_matches_varlen_with_dynamic_paged_metadata(self):
        from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
        from flashengine.backends.cuda import CUDABackend
        from flashengine.utils.context import Context
        torch.manual_seed(2026)
        backend = object.__new__(CUDABackend)
        backend.flashinfer = None
        backend.supports_spec_multiquery_verify = True
        backend.spec_verify_split_threshold = 2048
        backend._varlen = flash_attn_varlen_func
        backend._with_kvcache = flash_attn_with_kvcache
        b, rows, heads, kv, d = 2, 5, 16, 8, 128
        for dtype in (torch.float16, torch.bfloat16):
            q = torch.randn(b * rows, heads, d, device="cuda", dtype=dtype)
            k = torch.randn(64, 256, kv, d, device="cuda", dtype=dtype)
            v = torch.randn_like(k)
            tables = torch.randperm(64, device="cuda").int().view(b, 32)
            lengths = torch.tensor([6000, 197], device="cuda", dtype=torch.int32)
            cuq = torch.arange(b + 1, device="cuda", dtype=torch.int32) * rows
            cuk = torch.cat((torch.zeros(1, device="cuda", dtype=torch.int32),
                             lengths.cumsum(0, dtype=torch.int32)))
            ctx = Context(is_prefill=True, spec_verify_rows=rows, spec_verify_kernel="splitkv", context_lens=lengths,
                          max_seqlen_q=rows, max_seqlen_k=8192, block_tables=tables,
                          cu_seqlens_q=cuq, cu_seqlens_k=cuk)
            def ref():
                return flash_attn_varlen_func(q, k, v, cuq, cuk, rows, 8192,
                                              softmax_scale=d**-.5, causal=True, block_table=tables)
            def actual():
                return backend.verify_attention(q, k, v, ctx, d**-.5)
            torch.testing.assert_close(actual(), ref(), atol=.004, rtol=.03)
            graph = torch.cuda.CUDAGraph()
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                result = actual()
            for new_lens in ([2049, 8192], [8191, 5], [257, 6001]):
                lengths.copy_(torch.tensor(new_lens, device="cuda", dtype=torch.int32))
                cuk[1:].copy_(lengths.cumsum(0, dtype=torch.int32))
                tables.copy_(torch.randperm(64, device="cuda").int().view(b,32))
                graph.replay()
                torch.testing.assert_close(result, ref(), atol=.004, rtol=.03)

    def test_ring_attention_wrap_gqa_window_and_graph_replay(self):
        from flash_attn import flash_attn_varlen_func
        from flashengine.backends.cuda_dflash import attention as pack
        from flashengine.backends.cuda_dflash_ring import attention as direct
        from flashengine.speculative.draft_ring import dense_ring_history
        torch.manual_seed(123)
        for dtype in (torch.float16, torch.bfloat16):
            n, rows, heads, kv, d = 3, 5, 8, 2, 128
            kc = torch.randn(5,1024,3,kv,d,device="cuda",dtype=dtype)[:,:,1]
            vc = torch.randn(5,1024,3,kv,d,device="cuda",dtype=dtype)[:,:,1]
            q = torch.randn(n,rows,heads,d,device="cuda",dtype=dtype)
            k = torch.randn(n,rows,kv,d,device="cuda",dtype=dtype)
            v = torch.randn_like(k)
            slots = torch.tensor([3,0,4],device="cuda")
            ends = torch.tensor([0,1026,3701],device="cuda")
            for causal, window in ((False,512),(True,512),(True,128),(False,128)):
                with self.subTest(dtype=dtype, causal=causal, window=window):
                    def reference():
                        a,l = dense_ring_history(kc,slots,ends,512)
                        b,_ = dense_ring_history(vc,slots,ends,512)
                        return pack(flash_attn_varlen_func,q,k,v,a,b,l,d**-.5,causal,window)
                    def packed():
                        return pack(flash_attn_varlen_func,q,k,v,kc,vc,ends,d**-.5,causal,window,slots,512)
                    def fused():
                        return direct(q,k,v,kc,vc,ends,d**-.5,causal,window,slots,512)
                    expected = reference()
                    torch.testing.assert_close(packed(),expected,rtol=0,atol=0)
                    torch.testing.assert_close(fused(),expected,rtol=0.03,atol=0.005)
                    graph = torch.cuda.CUDAGraph()
                    torch.cuda.synchronize()
                    with torch.cuda.graph(graph):
                        po, fo = packed(), fused()
                    ends.copy_(torch.tensor([1027,7,99999],device="cuda"))
                    graph.replay()
                    torch.cuda.synchronize()
                    expected = reference()
                    torch.testing.assert_close(po,expected,rtol=0,atol=0)
                    torch.testing.assert_close(fo,expected,rtol=0.03,atol=0.005)


if __name__ == "__main__":
    unittest.main()
