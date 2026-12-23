import unittest
from types import SimpleNamespace

from flashengine.backends.ascend import Ascend310PBackend


class VerifyPolicySelectionTests(unittest.TestCase):
    """310P 验证注意力策略选择：TP>1 且具备 SplitFuse-v2 时 auto 也走多 query。"""

    def _backend(self, mode, v2=True, legacy=True):
        backend = object.__new__(Ascend310PBackend)
        backend.name = "ascend310p"
        backend._splitfuse_v2 = object() if v2 else None
        backend._splitfuse_legacy = object() if legacy else None
        backend.spec_verify_attention = mode
        # 与 Ascend310PBackend.__init__ 中的能力位保持一致。
        backend.supports_spec_multiquery_verify = (
            mode == "splitkv" or (mode != "pa" and backend._splitfuse_v2 is not None))
        return backend

    def _config(self, tp=1, **overrides):
        values = dict(
            spec_is_block_draft=True,
            tensor_parallel_size=tp,
            max_num_seqs=1,
            spec_method="dflash",
            spec_num_tokens=15,
            enforce_eager=False,
            enable_path_constraints=False,
            enable_constraints=False,
            enable_lora=False,
            lora_modules=(),
            max_model_len=2048,
            kvcache_block_size=128,
            spec_model="/models/draft",
        )
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_tp1_auto_uses_multiquery_splitfuse(self):
        policy = self._backend("auto").verify_policy(self._config(tp=1))
        self.assertEqual(policy.kernel, "splitfuse")
        self.assertFalse(policy.per_query)
        self.assertFalse(policy.device_expand)
        self.assertIsNotNone(policy.graph_pages)

    def test_tp2_auto_uses_multiquery_splitfuse(self):
        # 回归：此前 TP>1 的 auto 被强制回退为逐 query PA，长上下文下 KV 被
        # 重复读取 16 份，导致 TP=2 + DFlash 几乎吃掉全部 TP 收益。
        policy = self._backend("auto").verify_policy(self._config(tp=2))
        self.assertEqual(policy.kernel, "splitfuse")
        self.assertFalse(policy.per_query)
        self.assertFalse(policy.device_expand)
        self.assertIsNotNone(policy.graph_pages)
        self.assertTrue(policy.pad_cumulative)

    def test_tp2_auto_graph_budget_matches_tp1(self):
        tp1 = self._backend("auto").verify_policy(self._config(tp=1))
        tp2 = self._backend("auto").verify_policy(self._config(tp=2))
        self.assertEqual(tp2.graph_pages, tp1.graph_pages)

    def test_tp2_auto_falls_back_to_pa_without_splitfuse_v2(self):
        policy = self._backend("auto", v2=False).verify_policy(self._config(tp=2))
        self.assertEqual(policy.kernel, "pa")
        self.assertTrue(policy.per_query)
        self.assertTrue(policy.device_expand)

    def test_tp2_explicit_pa_keeps_per_query_pa(self):
        policy = self._backend("pa").verify_policy(self._config(tp=2))
        self.assertEqual(policy.kernel, "pa")
        self.assertTrue(policy.per_query)
        self.assertTrue(policy.device_expand)

    def test_tp2_explicit_splitfuse_uses_multiquery(self):
        for tp in (1, 2):
            with self.subTest(tp=tp):
                policy = self._backend("splitfuse").verify_policy(self._config(tp=tp))
                self.assertEqual(policy.kernel, "splitfuse")
                self.assertFalse(policy.per_query)
                self.assertFalse(policy.device_expand)

    def test_tp2_splitkv_uses_splitkv_multiquery(self):
        policy = self._backend("splitkv").verify_policy(self._config(tp=2))
        self.assertEqual(policy.kernel, "splitkv")
        self.assertFalse(policy.per_query)
        self.assertFalse(policy.device_expand)

    def test_legacy_grouped_still_rejected_for_tp2(self):
        backend = self._backend("legacy_grouped", v2=False)
        with self.assertRaisesRegex(ValueError, "legacy_grouped requires"):
            backend.verify_policy(self._config(tp=2))

    def test_legacy_grouped_rejects_lora(self):
        backend = self._backend("legacy_grouped", v2=False)
        for kwargs in ({"enable_lora": True},
                       {"lora_modules": (("adapter", "/tmp/adapter"),)}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "legacy_grouped requires"):
                    backend.verify_policy(self._config(tp=1, **kwargs))

    def test_legacy_grouped_unchanged_for_tp1(self):
        backend = self._backend("legacy_grouped", v2=False)
        policy = backend.verify_policy(self._config(tp=1))
        self.assertEqual(policy.kernel, "legacy_grouped")
        self.assertFalse(policy.per_query)
        self.assertTrue(policy.pad_cumulative)


if __name__ == "__main__":
    unittest.main()
