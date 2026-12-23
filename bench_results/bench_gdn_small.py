"""Small-step GDN prefill microbenchmark with immediate flush."""
import sys, time
sys.path.insert(0, "/data2/flashengine_proj/FlashEngine")
import torch
import torch.nn.functional as F
import flashengine.models.qwen3_5 as m

torch.npu.set_device(0)


def sync():
    torch.npu.synchronize()


def bench(fn, warmup=1, reps=2):
    for _ in range(warmup):
        fn(); sync()
    ts = []
    for _ in range(reps):
        sync(); t0 = time.perf_counter(); fn(); sync(); ts.append(time.perf_counter() - t0)
    return sorted(ts)[len(ts) // 2]


def solve_orig(A):
    attn = A.clone()
    C = attn.shape[-1]
    for i in range(1, C):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    return attn + torch.eye(C, dtype=attn.dtype, device=attn.device)


def solve_block(A, B):
    C = A.shape[-1]
    M = C // B
    lead = A.shape[:-2]
    Ab = A.reshape(*lead, M, B, M, B)
    idx = torch.arange(M, device=A.device)
    diag = Ab[..., idx, :, idx, :]
    Tdiag = diag.movedim(-3, 0).contiguous().clone()
    for i in range(1, B):
        row = Tdiag[..., i, :i].clone()
        sub = Tdiag[..., :i, :i].clone()
        Tdiag[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    Tdiag = Tdiag + torch.eye(B, dtype=A.dtype, device=A.device)
    Tblocks = [[None] * M for _ in range(M)]
    for i in range(M):
        Tblocks[i][i] = Tdiag[i]
    for i in range(1, M):
        for j in range(i):
            S = None
            for k in range(j, i):
                Aik = Ab[..., i, :, k, :]
                t = torch.matmul(Aik, Tblocks[k][j])
                S = t if S is None else S + t
            Tblocks[i][j] = torch.matmul(Tdiag[i], S)
    rows = []
    for i in range(M):
        row_blocks = []
        for j in range(M):
            row_blocks.append(Tblocks[i][j] if j <= i else torch.zeros_like(Tblocks[i][i]))
        rows.append(torch.cat(row_blocks, dim=-1))
    T = torch.cat(rows, dim=-2)
    return T + torch.eye(C, dtype=A.dtype, device=A.device)


print("import ok", flush=True)
for L in (128, 1024):
    H = 32
    NC = (L + 63) // 64
    torch.manual_seed(0)
    A = torch.tril(torch.randn(1, H, NC, 64, 64), -1).npu()
    print(f"L={L} NC={NC} A={tuple(A.shape)}", flush=True)
    t = bench(lambda: solve_orig(A), warmup=1, reps=1)
    print(f"  solve_orig {t*1000:.1f}ms", flush=True)
    ref = solve_orig(A)
    for B in (8, 16, 32):
        t = bench(lambda: solve_block(A, B), warmup=1, reps=1)
        got = solve_block(A, B)
        print(f"  solve_block B={B} {t*1000:.1f}ms diff={float((got-ref).abs().max()):.2e}", flush=True)
    del A, ref, got
    sync()
print("done solve", flush=True)
