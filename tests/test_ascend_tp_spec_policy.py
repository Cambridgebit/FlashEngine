"""Ascend 310P TP speculative graph bucket policy (CPU-only)."""
import unittest

from flashengine.parallel.graph import select_spec_capture_buckets
from flashengine.parallel.policy import ASCEND_PARALLEL_POLICY, DEFAULT_PARALLEL_POLICY


def _buckets(cap):
    return [x for x in (1, 2, 4, 8) if x <= cap]


class AscendTPSpecPolicyTest(unittest.TestCase):
    def test_ascend_limits_large_k_on_tp(self):
        self.assertEqual(ASCEND_PARALLEL_POLICY.spec_graph_batch_limit(4, 15, 2), 1)
        self.assertEqual(ASCEND_PARALLEL_POLICY.spec_graph_batch_limit(4, 10, 2), 1)
        self.assertEqual(ASCEND_PARALLEL_POLICY.spec_graph_batch_limit(4, 7, 2), 4)
        self.assertEqual(ASCEND_PARALLEL_POLICY.spec_graph_batch_limit(8, 7, 2), 4)

    def test_capture_buckets_follow_policy(self):
        self.assertEqual(
            select_spec_capture_buckets(ASCEND_PARALLEL_POLICY, 4, 15, 2, _buckets),
            [1])
        self.assertEqual(
            select_spec_capture_buckets(ASCEND_PARALLEL_POLICY, 4, 10, 2, _buckets),
            [1])
        self.assertEqual(
            select_spec_capture_buckets(ASCEND_PARALLEL_POLICY, 4, 7, 2, _buckets),
            [1, 2, 4])
        self.assertEqual(
            select_spec_capture_buckets(ASCEND_PARALLEL_POLICY, 8, 7, 2, _buckets),
            [1, 2, 4])
        # TP=1 不受 TP 批量上限约束。
        self.assertEqual(
            select_spec_capture_buckets(DEFAULT_PARALLEL_POLICY, 4, 15, 1, _buckets),
            [1, 2, 4])


if __name__ == "__main__":
    unittest.main()
