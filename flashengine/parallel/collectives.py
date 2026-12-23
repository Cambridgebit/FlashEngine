"""Collectives with explicit destination semantics; no model names."""
def all_reduce(tensor):
    import torch.distributed as dist
    dist.all_reduce(tensor)
    return tensor

def gather_vocab(logits, all_ranks: bool):
    import torch
    import torch.distributed as dist
    size = dist.get_world_size()
    if size == 1:
        return logits
    rank = dist.get_rank()
    logits = logits.contiguous()
    if all_ranks:
        shards = [torch.empty_like(logits) for _ in range(size)]
        dist.all_gather(shards, logits)
    else:
        shards = [torch.empty_like(logits) for _ in range(size)] if rank == 0 else None
        dist.gather(logits, shards, 0)
    return torch.cat(shards, dim=-1) if shards is not None else None

def min_int(value, device, size):
    if size == 1:
        return int(value)
    import torch
    import torch.distributed as dist
    t = torch.tensor([int(value)], dtype=torch.int32, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())

def all_ranks_ok(ok, device, size):
    return bool(min_int(int(bool(ok)), device, size))
