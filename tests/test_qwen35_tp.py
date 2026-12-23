"""Qwen3.5 TP 分片回归（CPU-only，不初始化分布式或 NPU）。

覆盖两个 TP=2 实机排障根因：
1. GDN 状态池规格必须取本地层分片维度，不能取完整 checkpoint 配置；
2. GDN 深度卷积权重按 [q|k|v] 三段分别 TP 分片，不能整段 contiguous chunk。
"""
import unittest
from types import SimpleNamespace

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


@unittest.skipIf(torch is None, "requires PyTorch")
class Qwen35TPShardingTest(unittest.TestCase):
    def test_gdn_state_spec_uses_local_layer_shard(self):
        from flashengine.models.qwen3_5 import Qwen3_5Model

        cfg = SimpleNamespace(
            linear_num_key_heads=16, linear_key_head_dim=128,
            linear_num_value_heads=32, linear_value_head_dim=128,
            linear_conv_kernel_dim=4, mamba_ssm_dtype="float32",
        )
        layer = SimpleNamespace(
            conv_dim=4096, num_v_heads=16, head_k_dim=128, head_v_dim=128,
        )
        dummy = SimpleNamespace(
            config=cfg,
            gdn_layers=[layer],
            embed_tokens=SimpleNamespace(weight=torch.empty(1, dtype=torch.float16)),
        )
        spec = Qwen3_5Model.get_gdn_state_spec(dummy)
        self.assertEqual(spec["conv_shape"], (4096, 3))
        self.assertEqual(spec["ssm_shape"], (16, 128, 128))
        self.assertEqual(spec["conv_dtype"], torch.float16)
        self.assertEqual(spec["ssm_dtype"], torch.float32)

    def test_conv_weight_loader_shards_qkv_segments(self):
        from flashengine.models.qwen3_5 import Qwen3_5GatedDeltaNet

        k_dim, v_dim, k = 4, 8, 3
        loaded = torch.arange((2 * k_dim + v_dim) * k, dtype=torch.float32).view(
            2 * k_dim + v_dim, 1, k)
        dummy = SimpleNamespace(
            total_num_k_heads=2, total_num_v_heads=4,
            head_k_dim=k_dim // 2, head_v_dim=v_dim // 4,
            tp_rank=1, tp_size=2,
        )
        param = SimpleNamespace(data=torch.empty(2 * (k_dim // 2) + (v_dim // 2), 1, k))
        Qwen3_5GatedDeltaNet._conv_weight_loader(dummy, param, loaded)
        q, kk, v = loaded.split([k_dim, k_dim, v_dim], dim=0)
        expected = torch.cat([
            q.chunk(2, dim=0)[1], kk.chunk(2, dim=0)[1], v.chunk(2, dim=0)[1],
        ], dim=0)
        self.assertTrue(torch.equal(param.data, expected))


if __name__ == "__main__":
    unittest.main()
