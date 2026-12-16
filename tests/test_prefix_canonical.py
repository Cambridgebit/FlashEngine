import unittest
from flashengine.parallel.prefix import canonical_query_tokens
from flashengine.parallel.graph import select_spec_capture_buckets
from flashengine.parallel.policy import ASCEND_PARALLEL_POLICY
from unittest.mock import patch

class CanonicalPrefixTests(unittest.TestCase):
    def test_block_boundaries(self):
        self.assertEqual(canonical_query_tokens(0,200,1024,128),128)
        self.assertEqual(canonical_query_tokens(128,72,1024,128),72)
        self.assertEqual(canonical_query_tokens(1920,80,1024,128),80)
        self.assertEqual(canonical_query_tokens(127,5,1024,128),1)
    def test_single_bucket(self):
        with patch.dict("os.environ",{"FLASHENGINE_SPEC_GRAPH_SINGLE_BUCKET":"8"}):
            self.assertEqual(select_spec_capture_buckets(ASCEND_PARALLEL_POLICY,8,7,4,lambda n:[n]),[8])
            with self.assertRaises(ValueError):
                select_spec_capture_buckets(ASCEND_PARALLEL_POLICY,4,7,4,lambda n:[n])
