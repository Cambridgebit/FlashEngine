"""Microbenchmark Qwen3.5 GDN chunk prefill on 310P and candidate block solve."""
import os, sys, time
import torch
import torch.nn.functional as F

sys.path.insert(0, "/data2/flashengine_proj/FlashEngine")
import flashengine.models.qwen3_5 as m

torch.npu.set_device(0)


def sync():
    torch.npu.synchronize()


def bench(fn, warmup=1, reps=3):
    for _ in range(warmup):
        fn(); sync()
    ts = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2]


def solve_orig(A):
    # A: [..., C, C] strictly lower
    attn = A.clone()
    C = attn.shape[-1]
    for i in range(1, C):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    return attn + torch.eye(C, dtype=attn.dtype, device=attn.device)


def solve_block(A, B):
    # block lower triangular inverse of I-A; A strictly lower, shape [..., C, C]
    C = A.shape[-1]
    if C % B:
        return solve_orig(A)
    M = C // B
    lead = A.shape[:-2]
    Ab = A.reshape(*lead, M, B, M, B)
    # diagonal blocks: batch leading + block index into leading dims
    idx = torch.arange(M, device=A.device)
    diag = Ab[..., idx, :, idx, :]  # [..., M, B, B]
    diag = diag.movedim(-3, 0).contiguous()  # [M, ..., B, B]
    # forward substitution within each diagonal block, batched across M and lead
    Tdiag = diag.clone()
    for i in range(1, B):
        row = Tdiag[..., i, :i].clone()
        sub = Tdiag[..., :i, :i].clone()
        Tdiag[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    Tdiag = Tdiag + torch.eye(B, dtype=A.dtype, device=A.device)
    # full inverse block by block; keep leading dims batch-friendly
    # Build list of block tensors [*lead, B, B]
    Tblocks = [[None] * M for _ in range(M)]
    for i in range(M):
        Tblocks[i][i] = Tdiag[i]
    # off-diagonal A blocks
    for i in range(1, M):
        for j in range(i):
            # S = sum_{k=j..i-1} A[i,k] @ T[k,j]
            terms = []
            for k in range(j, i):
                Aik = Ab[..., i, :, k, :]  # [..., B, B]
                Tkj = Tblocks[k][j]
                terms.append(torch.matmul(Aik, Tkj))
            S = terms[0]
            for t in terms[1:]:
                S = S + t
            Tblocks[i][j] = torch.matmul(Tdiag[i], S)
    # assemble full matrix
    rows = []
    for i in range(M):
        row_blocks = []
        for j in range(M):
            if j <= i:
                row_blocks.append(Tblocks[i][j])
            else:
                row_blocks.append(torch.zeros_like(Tblocks[i][i]))
        rows.append(torch.cat(row_blocks, dim=-1))
    T = torch.cat(rows, dim=-2)
    return T + torch.eye(C, dtype=A.dtype, device=A.device)


def chunk_rule_fast(query, key, value, g, beta, chunk_size=64,
                    initial_state=None, use_qk_l2norm_in_kernel=True,
                    solve_block=16, scan=True, mm_half=False):
    old_scan, old_half = m._GDN_SCAN, m._GDN_MM_HALF
    m._GDN_SCAN, m._GDN_MM_HALF = scan, mm_half
    try:
        initial_dtype = query.dtype
        if use_qk_l2norm_in_kernel:
            query = m._l2norm(query, dim=-1)
            key = m._l2norm(key, dim=-1)
        query, key, value, beta, g = [
            x.transpose(1, 2).contiguous().to(torch.float32)
            for x in (query, key, value, beta, g)
        ]
        batch_size, num_heads, sequence_length, k_head_dim = key.shape
        v_head_dim = value.shape[-1]
        pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
        query = F.pad(query, (0, 0, 0, pad_size))
        key = F.pad(key, (0, 0, 0, pad_size))
        value = F.pad(value, (0, 0, 0, pad_size))
        beta = F.pad(beta, (0, pad_size))
        g = F.pad(g, (0, pad_size))
        total_sequence_length = sequence_length + pad_size
        scale = 1 / (query.shape[-1] ** 0.5)
        query = query * scale
        v_beta = value * beta.unsqueeze(-1)
        k_beta = key * beta.unsqueeze(-1)
        query, key, value, k_beta, v_beta = [
            x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1])
            for x in (query, key, value, k_beta, v_beta)
        ]
        g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
        mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool,
                                     device=query.device), diagonal=0)
        g = g.cumsum(dim=-1)
        decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
        A = -(m._gdn_mm(k_beta, key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
        if solve_block:
            attn = solve_block(A, solve_block)
        else:
            attn = solve_orig(A)
        value = m._gdn_mm(attn, v_beta)
        k_cumdecay = m._gdn_mm(attn, k_beta * g.exp().unsqueeze(-1))
        last_state = (
            torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim,
                        dtype=value.dtype, device=value.device)
            if initial_state is None else initial_state.to(value).unsqueeze(0)
        )
        n_chunks = total_sequence_length // chunk_size
        if scan:
            decay_end = g[:, :, :, -1].exp()
            kg = (key * (g[:, :, :, -1, None] - g).exp().unsqueeze(-1)).transpose(-1, -2)
            eye_k = torch.eye(k_head_dim, dtype=value.dtype, device=value.device)
            mm = (decay_end[..., None, None] * eye_k - m._gdn_mm(kg, k_cumdecay)).contiguous()
            nn = m._gdn_mm(kg, value)
            attn0 = (m._gdn_mm(query, key.transpose(-1, -2)) * decay_mask).contiguous()
            rr = m._gdn_mm(attn0, value)
            pp = (query * g.exp().unsqueeze(-1) - m._gdn_mm(attn0, k_cumdecay)).contiguous()
            group = max(1, m._GDN_SCAN_GROUP)
            core = torch.empty_like(value)
            state = last_state
            for start in range(0, n_chunks, group):
                stop = min(start + group, n_chunks)
                width = stop - start
                g_mm = mm[:, :, start:stop]; g_nn = nn[:, :, start:stop]
                states = torch.empty(batch_size, num_heads, width, k_head_dim,
                                     v_head_dim, dtype=value.dtype, device=value.device)
                for i in range(width):
                    states[:, :, i] = state
                    state = m._gdn_mm(g_mm[:, :, i], state) + g_nn[:, :, i]
                core[:, :, start:stop] = rr[:, :, start:stop] + m._gdn_mm(pp[:, :, start:stop], states)
            last_state = state
        else:
            # reuse row loop via original? skip here
            raise NotImplementedError
        core = core.reshape(batch_size, num_heads, -1, v_head_dim)[:, :, :sequence_length]
        core = core.transpose(1, 2).contiguous().to(initial_dtype)
        return core.squeeze(0), last_state.squeeze(0)
    finally:
        m._GDN_SCAN, m._GDN_MM_HALF = old_scan, old_half


def main():
    dev = "npu:0"
    for L in (256, 2048):
        H, D = 32, 128
        gen = torch.Generator().manual_seed(0)
        q = torch.randn(1, L, H, D, generator=gen).half()
        k = torch.randn(1, L, H, D, generator=gen).half()
        v = torch.randn(1, L, H, D, generator=gen).half()
        g = (-torch.rand(1, L, H, generator=gen) * 0.1).float()
        beta = torch.rand(1, L, H, generator=gen).half()
        q, k, v, g, beta = [x.to(dev) for x in (q, k, v, g, beta)]
        # solve-only benchmark
        C = 64
        NC = (L + C - 1) // C
        A = torch.tril(torch.randn(1, H, NC, C, C, generator=torch.Generator().manual_seed(1)).to(dev), -1)
        t_so = bench(lambda: solve_orig(A), reps=2)
        print(f"L={L} NC={NC} solve_orig={t_so*1000:.1f}ms")
        ref = solve_orig(A)
        for B in (8, 16, 32):
            t_sb = bench(lambda: solve_block(A, B), reps=2)
            got = solve_block(A, B)
            diff = (got - ref).abs().max().item()
            print(f"  solve_block B={B}: {t_sb*1000:.1f}ms maxdiff={diff:.2e}")
        # full rule
        m._GDN_SCAN = True; m._GDN_MM_HALF = False
        t_orig = bench(lambda: m.chunk_gated_delta_rule(q, k, v, g, beta), reps=2)
        print(f"L={L} full orig scan fp32: {t_orig*1000:.1f}ms")
        m._GDN_MM_HALF = True
        t_fp16 = bench(lambda: m.chunk_gated_delta_rule(q, k, v, g, beta), reps=2)
        m._GDN_MM_HALF = False
        ref_o, ref_s = m.chunk_gated_delta_rule(q, k, v, g, beta)
        print(f"  full orig scan fp16: {t_fp16*1000:.1f}ms")
        for B in (16,):
            for half in (False, True):
                t_fast = bench(lambda: chunk_rule_fast(q, k, v, g, beta, solve_block=B, mm_half=half), reps=2)
                out, st = chunk_rule_fast(q, k, v, g, beta, solve_block=B, mm_half=half)
                od = (out.float() - ref_o.float()).abs().max().item()
                sd = (st.float() - ref_s.float()).abs().max().item()
                print(f"  fast block={B} half={half}: {t_fast*1000:.1f}ms out_diff={od:.2e} state_diff={sd:.2e}")

if __name__ == "__main__":
    main()
