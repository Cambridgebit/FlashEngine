"""CPU-only contract tests: no model or accelerator needed."""
import unittest
from types import SimpleNamespace as NS
from flashengine.parallel.policy import ASCEND_PARALLEL_POLICY as P, DEFAULT_PARALLEL_POLICY
from flashengine.parallel.sharding import DENSE_ATTENTION_PLAN, BLOCK_DRAFT_PLAN, shard_range, validate_registered_tp
from flashengine.parallel.worker import dispatch_socket, validate_committed_tokens
from flashengine.parallel.capabilities import evaluate_parallel

class Conn:
    def __init__(self, result): self.result=result; self.sent=[]
    def send(self, value): self.sent.append(value)
    def poll(self, timeout): return True
    def recv(self): return ("ok", self.result)

class Contracts(unittest.TestCase):
    def config(self):
        m=NS(num_attention_heads=32,num_key_value_heads=8,intermediate_size=12288,vocab_size=151936)
        return NS(tensor_parallel_size=4,target_adapter=NS(tp_shard_plan=DENSE_ATTENTION_PLAN),model_config=m,
                  quant_method="",enable_lora=False,device_ids=(0,1,2,3),spec_model="draft",
                  spec_adapter=NS(tp_shard_plan=BLOCK_DRAFT_PLAN),draft_config=m,
                  enable_prefix_cache=False,enable_constraints=False,enable_path_constraints=False,draft_window_size=0)
    def test_shards(self):
        self.assertEqual([shard_range(16,4,i) for i in range(4)],[(0,4),(4,4),(8,4),(12,4)])
        with self.assertRaises(ValueError): shard_range(15,4,0)
    def test_registered(self):
        c=self.config()
        validate_registered_tp(c,P)
        c.model_config.num_key_value_heads=6
        with self.assertRaises(ValueError): validate_registered_tp(c,P)
    def test_fail_closed(self):
        for field in ("enable_prefix_cache","enable_lora","enable_constraints"):
            c=self.config();setattr(c,field,True)
            with self.assertRaises(NotImplementedError): validate_registered_tp(c,P)
        c=self.config();c.spec_adapter=NS(tp_shard_plan=None)
        with self.assertRaises(NotImplementedError): validate_registered_tp(c,P)
    def test_prefix_experimental_gate(self):
        import os
        from unittest.mock import patch
        c=self.config()
        c.enable_prefix_cache=True
        c.use_paged_draft=True
        with patch.dict(os.environ, {"FLASHENGINE_EXPERIMENTAL_TP_PREFIX": "0"}):
            with self.assertRaises(NotImplementedError):
                validate_registered_tp(c,P)
        with patch.dict(os.environ, {"FLASHENGINE_EXPERIMENTAL_TP_PREFIX": "1"}):
            validate_registered_tp(c,P)
            c.use_paged_draft=False
            with self.assertRaises(NotImplementedError):
                validate_registered_tp(c,P)

    def test_graph_budget(self):
        self.assertEqual(P.spec_graph_batch_limit(8,7,4),4)
        self.assertEqual(P.spec_graph_batch_limit(8,15,4),1)
        self.assertEqual(P.spec_graph_batch_limit(8,7,1),8)
        self.assertEqual(DEFAULT_PARALLEL_POLICY.spec_graph_batch_limit(8,7,4),8)
    def test_candidate_status(self):
        c=self.config()
        self.assertEqual(evaluate_parallel(c.target_adapter,c.spec_adapter,P,4).state,"experimental")
        candidate=NS(tp_shard_plan=None,tp_candidate_plan=DENSE_ATTENTION_PLAN)
        self.assertEqual(evaluate_parallel(candidate,None,P,4).state,"candidate")
        self.assertEqual(evaluate_parallel(c.target_adapter,candidate,P,4).state,"candidate")
    def test_reduce_rank_results(self):
        self.assertEqual(dispatch_socket([Conn(3),Conn(4)],"prefix_status",(),lambda:5,reduce_result=min),3)
    def test_commit_agreement(self):
        c=Conn([[1,2]])
        self.assertEqual(dispatch_socket([c],"spec_round",("request",),lambda _: [[1,2]],validate_committed_tokens),[[1,2]])
        with self.assertRaises(RuntimeError): dispatch_socket([Conn([[2]])],"spec_round",("request",),lambda _: [[1,2]],validate_committed_tokens)
if __name__=="__main__": unittest.main()
