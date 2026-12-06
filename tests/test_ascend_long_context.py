"""Host-only regressions for 310P long-context spec metadata and verify routing."""
from types import SimpleNamespace
import unittest

import torch

from flashengine.backends.ascend import Ascend310PBackend
from flashengine.backends.base import VerifyAttentionPolicy
from flashengine.engine.model_runner import ModelRunner
from flashengine.speculative.draft_ring import (
    DraftRing, legacy_window_mask_nz, window_page_count,
)
from flashengine.speculative.graph_policy import ascend_graph_page_budget
from flashengine.utils.context import Context


class AscendLongContextTest(unittest.TestCase):
    def test_target_graph_budget_is_independent_of_draft_window(self):
        self.assertEqual(ascend_graph_page_budget(102400, 64, legacy=True), 1600)
        self.assertEqual(ascend_graph_page_budget(131072, 16, legacy=True), 4096)
        self.assertEqual(ascend_graph_page_budget(131072, 16, legacy=False), 8192)
        self.assertEqual(ascend_graph_page_budget(102400, 64, legacy=True,
                                                override="40960"), 640)
        with self.assertRaises(ValueError):
            ascend_graph_page_budget(102400, 64, legacy=True, override="0")

    def test_ring_window_page_count_and_absolute_slots(self):
        for page in (16, 64, 128):
            ring = DraftRing(2048, 8, page)
            for end in (0, 1, 2047, 2048, 2049, 40960, 65536, 102400, 131000):
                table, rel = ring.page_table(1, end, 8)
                for window in (512, 1024, 2048):
                    first = max(0, end - window + 1) // page
                    last = (end + 8 + page - 1) // page
                    self.assertEqual(window_page_count(end, 8, page, window), last-first)
                    self.assertLessEqual(last-first, len(table))
                    self.assertLessEqual(last-first, (window + 8 + 2*page-3)//page)
                start = end + 8 - rel
                for pos in range(max(0, end-2047), end+8):
                    j = pos - start
                    self.assertEqual(table[j//page]*page+j%page, ring.physical_slot(1,pos))

    def test_direct_host_nz_mask_matches_original_nd_layout(self):
        lengths = torch.tensor([8, 529, 588, 1023], dtype=torch.int32)
        rows, width = 8, 1088
        for causal in (False, True):
            for window in (None, 512, 1024):
                nz = legacy_window_mask_nz(lengths, rows, width, causal, window)
                actual = nz.permute(0, 2, 1, 3).reshape(-1,width)[:len(lengths)*rows]
                delta = (lengths[:,None]-rows+torch.arange(rows))[:,:,None]-torch.arange(width)
                visible = delta >= 0 if causal else torch.ones_like(delta,dtype=torch.bool)
                if window is not None:
                    visible &= delta < window if causal else delta.abs() < window
                expected = torch.zeros((len(lengths)*rows,width),dtype=torch.float16)
                expected.masked_fill_(~visible.flatten(0,1),float("-inf"))
                torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_splitfuse_verify_uses_full_target_lengths_and_fixed_queries(self):
        backend = object.__new__(Ascend310PBackend)
        calls = []
        backend._splitfuse_v2 = lambda **kw: calls.append(kw)
        backend._compressed_splitfuse_mask = lambda device: torch.zeros(2,2)
        backend._get_decode_out = lambda bs,h,d,dtype,device: torch.empty(bs,h,d,dtype=dtype)
        rows, batch = 8, 2
        q = torch.zeros(batch*rows,4,128,dtype=torch.float16)
        kv = torch.zeros(1,16,1,16,dtype=torch.float16)
        table = torch.arange(3200,dtype=torch.int32).reshape(batch,1600)
        lengths = torch.tensor([102400,8],dtype=torch.int32)
        ctx = Context(is_prefill=True, spec_verify_rows=rows, spec_verify_kernel="splitfuse",
                      block_tables=table, context_lens=lengths)
        out = backend.verify_attention(q,kv,kv,ctx,0.125)
        self.assertEqual(out.shape,q.shape)
        self.assertIs(calls[0]["block_table"],table)
        self.assertIs(calls[0]["context_lens"],lengths)
        self.assertEqual(calls[0]["seq_len"].tolist(),[8,8])
        lengths[0] = 65536
        backend.verify_attention(q,kv,kv,ctx,0.125)
        self.assertIs(calls[0]["seq_len"],calls[1]["seq_len"])
        self.assertIs(calls[0]["context_lens"],calls[1]["context_lens"])
        self.assertEqual(calls[1]["context_lens"].tolist(),[65536,8])
        with self.assertRaises(ValueError):
            backend.verify_attention(q[:7],kv,kv,ctx,0.125)

    def test_legacy_device_expansion_keeps_full_target_and_fixed_graph_address(self):
        r = object.__new__(ModelRunner)
        r.paged_context_attn = True
        r._spec_multiquery_verify = False
        r._spec_device_expand_verify = True
        r.block_size = 64
        r.backend = SimpleNamespace(name="ascend310p")
        r._verify_policy = VerifyAttentionPolicy(per_query=True, device_expand=True, compact_eager_tables=True)
        bs, rows, width = 2, 8, 1600
        source = torch.arange(bs*(width+1),dtype=torch.int32).view(bs,width+1)
        graph_table = torch.empty(bs*rows,width,dtype=torch.int32)
        g = {"v_btables":source,"v_btables_graph":graph_table}
        self.assertFalse(r._host_expanded_verify_tables())
        actual = r._prepare_spec_verify_tables(g,bs,rows,True,None)
        self.assertEqual(actual.data_ptr(), graph_table.data_ptr())
        torch.testing.assert_close(actual,source[:,:width].repeat_interleave(rows,dim=0))
        source.add_(5)
        actual = r._prepare_spec_verify_tables(g,bs,rows,True,None)
        torch.testing.assert_close(actual,source[:,:width].repeat_interleave(rows,dim=0))
        actual = r._prepare_spec_verify_tables(g,bs,rows,False,[[0]*4000,[0]*100])
        self.assertEqual(actual.shape,(bs*rows,63))
        torch.testing.assert_close(actual,source[:,:63].repeat_interleave(rows,dim=0))

    def test_verify_dispatch_table_layout_and_graph_limit(self):
        r = object.__new__(ModelRunner)
        r.paged_context_attn = True
        r._spec_multiquery_verify = True
        r.config = SimpleNamespace(spec_num_tokens=7)
        r._df_target_graph_pages = 1600
        r._df_legacy_graph_pages = 1600
        r._df_ring = DraftRing(512,8,64)
        r.block_size = 64
        r._df_query_rows = lambda: 8
        r._df_legacy_limits = {(False,512):1024}
        r._sg = {"v_btables_graph":torch.zeros(2,1600)}
        g = {"v_btables":torch.zeros(2,1601), "v_btables_exp":torch.zeros(16,1601)}
        self.assertEqual(r._verify_block_tables(g,2,8).shape,(2,1601))
        self.assertFalse(r._df_exceeds_page_limit([0]*102393,graph=True))
        self.assertTrue(r._df_exceeds_page_limit([0]*102394,graph=True))
        self.assertFalse(r._df_exceeds_page_limit([0]*102394,graph=False))
        r._spec_multiquery_verify = False
        self.assertEqual(r._verify_block_tables(g,2,8).shape,(16,1601))


if __name__ == "__main__":
    unittest.main()
