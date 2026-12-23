import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from flashengine.backends.ascend import Ascend310PBackend


class LegacySplitFuseMetadataTests(unittest.TestCase):
    def setUp(self):
        self.backend = object.__new__(Ascend310PBackend)
        self.backend._splitfuse_v2 = None
        self.backend._dflash_noncausal_mask = lambda rows, width, device: torch.zeros(
            rows, width, dtype=torch.float16, device=device)
        self.backend._nd_to_nz_spec = lambda mask: mask

    def test_legacy_window_selects_smallest_supported_page_size(self):
        self.backend._splitfuse_legacy = object()
        model = SimpleNamespace(head_dim=256, hidden_size=4096, num_attention_heads=16)
        for length, expected in ((40960, 16), (65536, 16), (81920, 32), (102400, 32)):
            with self.subTest(length=length):
                config = SimpleNamespace(model_config=model, kvcache_block_size=16,
                                         max_model_len=length, max_num_batched_tokens=4096)
                self.backend.normalize_config(config)
                self.assertEqual(config.kvcache_block_size, expected)
        self.backend._splitfuse_v2 = object()
        config.kvcache_block_size = 16
        self.backend.normalize_config(config)
        self.assertEqual(config.kvcache_block_size, 16)

    def test_global_table_preserves_history_and_graph_padding(self):
        blocks = torch.arange(20).view(2, 10)
        table, lengths, mask = self.backend.prepare_dflash_paged_window(
            blocks, torch.tensor([17, 8]), 8, 16, 99, False, None, 'cpu', graph_pages=4)
        self.assertEqual(table.tolist(), [[0, 1, 99, 99], [10, 99, 99, 99]])
        self.assertEqual(lengths.tolist(), [17, 8])
        self.assertEqual(mask.shape, (16, 64))
        updated = self.backend.prepare_dflash_paged_window(
            blocks, torch.tensor([48, 8]), 8, 16, 99, False, None, 'cpu',
            buffers=(table, lengths, mask), graph_pages=4)
        self.assertIs(updated[0], table)
        self.assertIs(updated[2], mask)
        self.assertEqual(table.tolist(), [[0, 1, 2, 99], [10, 99, 99, 99]])

    def test_eager_page_boundary_and_partial_window(self):
        blocks = torch.arange(6500).view(1, -1)
        table, _, _ = self.backend.prepare_dflash_paged_window(
            blocks, torch.tensor([65536]), 8, 16, 9999, False, None, 'cpu')
        self.assertEqual(table.shape, (1, 4096))
        with self.assertRaisesRegex(ValueError, 'need 4097 pages'):
            self.backend.prepare_dflash_paged_window(
                blocks, torch.tensor([65537]), 8, 16, 9999, False, None, 'cpu')
        table, lengths, mask = self.backend.prepare_dflash_paged_window(
            blocks, torch.tensor([65555]), 8, 16, 9999, True, 16, 'cpu')
        self.assertEqual(table.tolist(), [[4095, 4096, 4097]])
        self.assertEqual(lengths.tolist(), [35])
        rows = mask.permute(0, 2, 1, 3).reshape(mask.shape[2], -1)
        self.assertEqual(torch.where(rows[0] == 0)[0].tolist(), list(range(12, 28)))
        self.assertEqual(torch.where(rows[7] == 0)[0].tolist(), list(range(19, 35)))

    def test_legacy_prefill_excludes_reserved_future_pages(self):
        context = SimpleNamespace(
            cu_seqlens_q=torch.tensor([0, 8, 16]),
            cu_seqlens_k=torch.tensor([0, 17, 49]),
            block_tables=torch.arange(200).view(2, 100),
            max_seqlen_k=32,
            block_size=16,
        )
        qlens, lengths, tables = self.backend._build_splitfuse_meta(context, 'cpu')
        self.assertEqual(qlens.tolist(), [8, 8])
        self.assertEqual(lengths.tolist(), [17, 32])
        self.assertEqual(tables.tolist(), [[0, 1], [100, 101]])
        self.assertTrue(tables.is_contiguous())
        self.backend._splitfuse_v2 = object()
        _, _, tables = self.backend._build_splitfuse_meta(context, 'cpu')
        self.assertEqual(tables.shape, (2, 100))

    def test_prefill_mask_matches_selected_causal_rows_and_nz_padding(self):
        npu = SimpleNamespace(npu_format_cast=lambda tensor, _: tensor)
        with patch('flashengine.backends.ascend310p.common._torch_npu', return_value=npu), \
                patch('flashengine.backends.ascend310p.common._acl_format_nz', return_value=29):
            mask = self.backend._build_splitfuse_legacy_mask(
                torch.tensor([3, 2]), torch.tensor([1030, 21]))
        rows = mask.permute(0, 2, 1, 3).reshape(16, 2048)
        positions = torch.tensor([1027, 1028, 1029, 19, 20])
        expected = torch.zeros_like(rows)
        expected[:5].masked_fill_(torch.arange(2048) > positions[:, None], float('-inf'))
        torch.testing.assert_close(rows, expected, rtol=0, atol=0)
