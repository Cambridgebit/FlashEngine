"""Mathematical LoRA factor partitioning, independent of device backend."""
from flashengine.parallel.sharding import shard_range, shard_packed_tensor

def shard_lora_factors(a,b,*,tp_dim,world_size,rank,local_output_widths):
    if a.ndim!=2 or b.ndim!=2 or a.shape[0]!=b.shape[1]:
        raise ValueError("Invalid LoRA factor shapes")
    widths=tuple(local_output_widths)
    if world_size==1:
        return a,b
    if tp_dim==0:
        global_widths=tuple(w*world_size for w in widths)
        return a,shard_packed_tensor(b,global_widths,world_size,rank,0)
    if tp_dim==1:
        if b.shape[0]!=sum(widths):
            raise ValueError("Row-parallel LoRA output width mismatch")
        start,width=shard_range(a.shape[1],world_size,rank)
        return a.narrow(1,start,width).contiguous(),b
    if tp_dim is None:
        if b.shape[0]!=sum(widths):
            raise ValueError("Replicated LoRA output width mismatch")
        return a,b
    raise ValueError("Unsupported LoRA TP axis")
