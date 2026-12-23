"""CPU check of blockwise triangular solve for GDN chunk prefill."""
import torch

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
    diag = torch.stack([Ab[..., m, :, m, :] for m in range(M)], dim=-3)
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
    return T

def main():
    torch.manual_seed(0)
    for H, NC in ((32, 4), (32, 32), (16, 8)):
        A = torch.tril(torch.randn(1, H, NC, 64, 64), -1) * 0.1
        ref = solve_orig(A)
        for B in (8, 16, 32):
            got = solve_block(A, B)
            err = (got - ref).abs().max().item()
            rel = err / max(ref.abs().max().item(), 1e-9)
            # diagonal blocks must be exact-ish
            print(f"H={H} NC={NC} B={B} max_abs={err:.3e} max_ref={ref.abs().max().item():.2f} rel={rel:.2e}")

if __name__ == "__main__":
    main()
