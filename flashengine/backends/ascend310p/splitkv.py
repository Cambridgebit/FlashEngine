"""Experimental 310P grouped tiled Split-KV verify.

Uses native torch_npu matmul/gather/elementwise operations, not a compiled
AscendC fused kernel. Does not maintain a duplicate contiguous KV cache.
Static graph shapes, device lengths, FP32 online softmax and causal mask.
"""
import torch


def attention(q, k, v, context, scale):
    rows = context.spec_verify_rows
    lengths, table = context.context_lens, context.block_tables
    b = lengths.numel()
    _, heads, dim = q.shape
    page = k.shape[2]
    kvh = k.shape[1] * 16 // dim
    if (q.shape[0] != b * rows or table.shape[0] != b
            or heads % kvh or dim % 16 or q.dtype != torch.float16
            or k.ndim != 4 or k.shape[-1] != 16 or k.shape != v.shape):
        raise ValueError("Invalid 310P NZ verify geometry")
    group = heads // kvh
    # Compact eager tables and explicitly bounded graph tables already
    # cover every admissible real request; the runner enforces that bound.
    bound = min(context.max_seqlen_k, table.shape[1] * page)
    if bound < rows:
        raise ValueError("Verify page table cannot hold the query block")
    # A group of independent 512-token splits maps to batched Cube matmuls.
    tile_pages = max(1, 512 // page)
    tile = tile_pages * page
    wave = 4
    width = (bound + tile - 1) // tile
    query = q.reshape(b, rows, kvh, group, dim).permute(0,2,1,3,4)
    query = query.reshape(b,kvh,rows*group,dim)
    max_global = torch.full((b,kvh,rows*group,1),-float("inf"),device=q.device,dtype=torch.float32)
    den_global = torch.zeros_like(max_global)
    acc_global = torch.zeros((b,kvh,rows*group,dim),device=q.device,dtype=torch.float32)
    query_limit = (lengths[:,None] - rows +
                   torch.arange(rows,device=q.device,dtype=torch.int32)[None,:])
    query_limit = query_limit.repeat_interleave(group,dim=1)
    local_pages = torch.arange(tile_pages,device=q.device,dtype=torch.int32)
    local_pos = torch.arange(tile,device=q.device,dtype=torch.int32)
    for start in range(0,width,wave):
        count = min(wave,width-start)
        splits = torch.arange(start,start+count,device=q.device,dtype=torch.int32)
        logical = splits[:,None]*tile_pages+local_pages[None,:]
        # Last tile may extend beyond the captured page table. Such addresses
        # are replaced before gather and excluded by the causal validity mask.
        safe_logical = logical.clamp_max(table.shape[1]-1).long()
        physical = table[:,safe_logical.reshape(-1)].reshape(b,count,tile_pages)
        valid_page = (logical[None,:,:] < table.shape[1]) & (physical >= 0)
        physical = physical.clamp_min(0).reshape(-1).long()
        def gather(cache):
            # NZ logical dimensions are [page, hidden/16, token, 16].
            selected = cache.index_select(0,physical)
            return selected.reshape(b,count,tile_pages,kvh,dim//16,page,16).permute(
                0,1,3,2,5,4,6).reshape(b,count,kvh,tile,dim)
        key,value = gather(k),gather(v)
        positions = splits[:,None]*tile+local_pos[None,:]
        valid = (positions[None,:,None,:] <= query_limit[:,None,:,None]) & (
            positions[None,:,None,:] < bound)
        valid = valid & valid_page.repeat_interleave(page,dim=-1)[:,:,None,:]
        # Zero invalid rows before matmul to avoid padding NaNs.
        token_valid = valid.any(dim=2)[:,:,None,:,None]
        key = key.masked_fill(~token_valid,0)
        value = value.masked_fill(~token_valid,0)
        scores = torch.matmul(query[:,None],key.transpose(-1,-2)).float()*scale
        scores = scores.masked_fill(~valid[:,:,None],-float("inf"))
        m = scores.amax(dim=-1,keepdim=True)
        safe = torch.where(torch.isfinite(m),m,torch.zeros_like(m))
        prob = torch.exp(scores-safe)
        den = prob.sum(dim=-1,keepdim=True)
        weighted = torch.matmul(prob.to(q.dtype),value).float()
        merged = torch.maximum(max_global,m.amax(dim=1))
        safe_merged = torch.where(torch.isfinite(merged),merged,torch.zeros_like(merged))
        old_weight = torch.exp(max_global-safe_merged)
        weight = torch.exp(m-safe_merged[:,None])
        den_global = den_global*old_weight+(den*weight).sum(dim=1)
        acc_global = acc_global*old_weight+(weighted*weight).sum(dim=1)
        max_global = merged
    out = acc_global / den_global.clamp_min(1.e-20)
    return out.to(q.dtype).reshape(b,kvh,rows,group,dim).permute(0,2,1,3,4).reshape_as(q)
