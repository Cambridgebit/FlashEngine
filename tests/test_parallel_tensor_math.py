import unittest
import torch
from flashengine.parallel.sharding import shard_packed_tensor, shard_expert_weight
from flashengine.parallel.lora import shard_lora_factors
from flashengine.parallel.state import common_prefix_length, all_ranks_have_prefix, local_tail_mask, longest_common_tail, prefix_result_reducer

class TensorMath(unittest.TestCase):
    def test_packed_fields(self):
        w=torch.arange(24,device="cpu").view(12,2)
        a=shard_packed_tensor(w,(4,4,4),2,0)
        b=shard_packed_tensor(w,(4,4,4),2,1)
        self.assertTrue(torch.equal(a,torch.cat([w[:2],w[4:6],w[8:10]])))
        self.assertTrue(torch.equal(b,torch.cat([w[2:4],w[6:8],w[10:12]])))
    def test_lora_row(self):
        x=torch.arange(8,dtype=torch.float32,device="cpu").view(2,4)/8
        a=torch.arange(8,dtype=torch.float32,device="cpu").view(2,4)/8
        b=torch.arange(6,dtype=torch.float32,device="cpu").view(3,2)/8
        full=x@a.T@b.T
        parts=[]
        for rank in range(2):
            la,lb=shard_lora_factors(a,b,tp_dim=1,world_size=2,rank=rank,local_output_widths=(3,))
            parts.append(x[:,rank*2:(rank+1)*2]@la.T@lb.T)
        torch.testing.assert_close(parts[0]+parts[1],full)
    def test_lora_column_packed(self):
        a=torch.arange(8,dtype=torch.float32,device="cpu").view(2,4)
        b=torch.arange(16,dtype=torch.float32,device="cpu").view(8,2)
        la,lb=shard_lora_factors(a,b,tp_dim=0,world_size=2,rank=1,local_output_widths=(2,2))
        self.assertTrue(torch.equal(la,a))
        self.assertTrue(torch.equal(lb,torch.cat([b[2:4],b[6:8]])))
    def test_moe_experts(self):
        torch.manual_seed(0)
        x=torch.randn(3,4,device="cpu")
        w13=torch.randn(1,12,4,device="cpu")
        w2=torch.randn(1,4,6,device="cpu")
        def f(a,b):
            g,u=(x@a[0].T).chunk(2,dim=-1)
            return (torch.nn.functional.silu(g)*u)@b[0].T
        full=f(w13,w2)
        parts=[f(shard_expert_weight(w13,"gate_up_proj",2,r),
                 shard_expert_weight(w2,"down_proj",2,r)) for r in range(2)]
        torch.testing.assert_close(parts[0]+parts[1],full,rtol=1e-5,atol=1e-5)
    def test_nonmonotone_tail_consensus(self):
        a=(True,False,True,False,True)
        b=(True,False,False,True,False)
        self.assertEqual(longest_common_tail([a,b]),1)
        self.assertEqual(longest_common_tail([a,(False,False,True,False,False)]),3)
        self.assertEqual(longest_common_tail([(),()]),0)
        with self.assertRaises(ValueError):longest_common_tail([(True,),()])
    def test_local_tail_mask(self):
        self.assertEqual(local_tail_mask([True,False,True,True],2), (True,False,False,True))
        self.assertEqual(local_tail_mask([True,True,True],2,[True,False,True]),(True,False,True))
        self.assertIs(prefix_result_reducer("tp_prefix_tail_mask"),longest_common_tail)
        self.assertIsNone(prefix_result_reducer("run"))
    def test_prefix(self):
        self.assertEqual(common_prefix_length([5,3,4,5],5),3)
        self.assertFalse(all_ranks_have_prefix([True,True,False,True]))
        with self.assertRaises(ValueError):common_prefix_length([6],5)
if __name__=="__main__": unittest.main()
