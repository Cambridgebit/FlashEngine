'Gated DeltaNet 数值实现：分块递推、矩阵求解、扫描与诊断。'
import os
import time
from collections.abc import Callable
import torch
import torch.nn.functional as F
# 第一遍对全部 chunk 批量算出 M/N/输出项，第二遍只做 80 次小型矩阵递推。
_GDN_SCAN = os.environ.get("FLASHENGINE_GDN_SCAN", "1") != "0"
# 单个扫描分组的 chunk 数上限：分组只影响（M/N/state 的）中间张量显存，不影响正确性。
_GDN_SCAN_GROUP = int(os.environ.get("FLASHENGINE_GDN_SCAN_GROUP", "128") or 128)
# GDN 内部小矩阵乘的数据精度：fp32（历史默认，310P 上 128×128 的 fp32 乘法无 cube 加速）
# 或 fp16（操作数降到 fp16、累加仍在 fp32，纯速度换精度）。溢出风险由 l2norm/decay<=1 约束。
_GDN_MM_HALF = os.environ.get("FLASHENGINE_GDN_MM", "fp32").lower() == "fp16"
# block 内 16 次（4 个对角块并行）加少量块间矩阵乘，减少 310P 上
_GDN_SOLVE_BLOCK = int(os.environ.get("FLASHENGINE_GDN_SOLVE_BLOCK", "16") or 0)
# 因子分解 (I-A)^-1 = Π(I+A^(2^j))，再递归合并 32/64 块）；block = 旧分块
_GDN_SOLVE_MODE = os.environ.get("FLASHENGINE_GDN_SOLVE_MODE", "recursive").strip().lower()
# 设备耗时，会显著拖慢 prefill，只用于定位耗时构成，不参与性能口径）。
_GDN_PROF = os.environ.get("FLASHENGINE_GDN_PROFILE", "0") == "1"
_GDN_PROF_MAX_TOKENS = int(
    os.environ.get("FLASHENGINE_GDN_PROFILE_MAX_TOKENS", "4096") or 0)
_GDN_PROF_ACTIVE = False
_GDN_PROF_STATS: dict[str, list] = {}


def _gdn_prof_sync():
    try:
        torch.npu.synchronize()
    except Exception:
        pass


def _gdn_prof_begin():
    if not _GDN_PROF_ACTIVE:
        return 0.0
    _gdn_prof_sync()
    return time.perf_counter()


def _gdn_prof_end(name: str, start: float):
    if not _GDN_PROF_ACTIVE:
        return 0.0
    _gdn_prof_sync()
    now = time.perf_counter()
    row = _GDN_PROF_STATS.setdefault(name, [0, 0.0])
    row[0] += 1
    row[1] += (now - start) * 1000.0
    return now


def _gdn_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    'GDN 内部矩阵乘：可选把操作数降到 fp16（结果仍回到输入精度）。'
    if _GDN_MM_HALF and a.dtype == torch.float32:
        return (a.half() @ b.half()).float()
    return a @ b


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    '逐头 L2 归一化（非 RMS）：x / ||x||₂（+eps）。'
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)
_GDN_STATIC_CACHE: dict = {}


def _cached_eye(n: int, dtype, device):
    key = ("eye", int(n), dtype, str(device))
    tensor = _GDN_STATIC_CACHE.get(key)
    if tensor is None or tensor.device != device:
        tensor = torch.eye(n, dtype=dtype, device=device)
        _GDN_STATIC_CACHE[key] = tensor
    return tensor


def _cached_triu_mask(chunk_size: int, device):
    key = ("triu_mask", int(chunk_size), str(device))
    tensor = _GDN_STATIC_CACHE.get(key)
    if tensor is None or tensor.device != device:
        tensor = torch.triu(
            torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=device),
            diagonal=0)
        _GDN_STATIC_CACHE[key] = tensor
    return tensor


def _gdn_gating(a: torch.Tensor, b: torch.Tensor, A_log: torch.Tensor,
                dt_bias: torch.Tensor, neg_exp_a: torch.Tensor | None = None):
    'GDN 门控：g = -exp(A_log)·softplus(a + dt_bias)（逐 v-head 标量，fp32）；'
    if neg_exp_a is None:
        neg_exp_a = -A_log.float().exp()
    g = neg_exp_a * F.softplus(a.float() + dt_bias)
    beta = torch.sigmoid(b)
    return g, beta


def _gdn_split_heads(x: torch.Tensor, num_k_heads: int, num_v_heads: int,
                     head_k_dim: int, head_v_dim: int):
    q, k, v = x.split((num_k_heads * head_k_dim, num_k_heads * head_k_dim,
                       num_v_heads * head_v_dim), dim=-1)
    return (q.reshape(-1, num_k_heads, head_k_dim),
            k.reshape(-1, num_k_heads, head_k_dim),
            v.reshape(-1, num_v_heads, head_v_dim))


def _gdn_expand_gqa(q: torch.Tensor, k: torch.Tensor, ratio: int):
    if ratio <= 1:
        return q, k
    return (q.repeat_interleave(ratio, dim=1),
            k.repeat_interleave(ratio, dim=1))


def _gdn_norm_qk(q: torch.Tensor, k: torch.Tensor, scale: float):
    return _l2norm(q).float() * scale, _l2norm(k).float()


def _gdn_recurrent_step(state: torch.Tensor, q: torch.Tensor, k: torch.Tensor,
                        v: torch.Tensor, g_exp: torch.Tensor,
                        beta: torch.Tensor):
    """单步 gated delta rule；支持批量或逐行前导维。"""
    state = state * g_exp.unsqueeze(-1).unsqueeze(-1)
    kv_mem = (state * k.unsqueeze(-1)).sum(dim=-2)
    delta = (v - kv_mem) * beta.unsqueeze(-1)
    state = state.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
    out = (state * q.unsqueeze(-1)).sum(dim=-2)
    return state, out


def _gdn_solve_lower_recursive(attn: torch.Tensor) -> torch.Tensor:
    '64x64 严格下三角 (I-A)^-1 的 fp32 分块递归求逆。'
    lead = attn.shape[:-2]
    blocks = attn.reshape(*lead, 4, 16, 4, 16)
    diag = torch.stack(
        [blocks[..., m, :, m, :] for m in range(4)], dim=-3
    )  # [*lead, 4, 16, 16]
    eye16 = _cached_eye(16, attn.dtype, attn.device)
    q = diag
    p = diag + eye16
    for _ in range(3):
        q = q @ q
        p = p + p @ q
    d0, d1, d2, d3 = (p[..., m, :, :] for m in range(4))
    off = torch.stack(
        [blocks[..., 1, :, 0, :], blocks[..., 3, :, 2, :]], dim=0)
    d_left = torch.stack([d1, d3], dim=0)
    d_right = torch.stack([d0, d2], dim=0)
    toff = (d_left @ off) @ d_right
    zero = torch.zeros_like(d0)
    t_tl = torch.cat([
        torch.cat([d0, zero], dim=-1),
        torch.cat([toff[0], d1], dim=-1),
    ], dim=-2)
    t_br = torch.cat([
        torch.cat([d2, zero], dim=-1),
        torch.cat([toff[1], d3], dim=-1),
    ], dim=-2)
    a_bl = blocks[..., 2:4, :, 0:2, :].reshape(*lead, 32, 32)
    t_bl = t_br @ (a_bl @ t_tl)
    zero32 = torch.zeros_like(t_tl)
    return torch.cat([
        torch.cat([t_tl, zero32], dim=-1),
        torch.cat([t_bl, t_br], dim=-1),
    ], dim=-2)


def _gdn_solve_lower(attn: torch.Tensor, chunk_size: int, block: int) -> torch.Tensor:
    '求严格下三角矩阵 A（attn）对应的 (I-A)^{-1}，返回含单位对角的结果。'
    if block <= 0 or block >= chunk_size or chunk_size % block:
        for i in range(1, chunk_size):
            row = attn[..., i, :i].clone()
            sub = attn[..., :i, :i].clone()
            attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        return attn + _cached_eye(chunk_size, attn.dtype, attn.device)
    n_blocks = chunk_size // block
    lead = attn.shape[:-2]
    prof = _GDN_PROF_ACTIVE
    t_prof = _gdn_prof_begin() if prof else 0.0
    blocks = attn.reshape(*lead, n_blocks, block, n_blocks, block)
    diag = torch.stack(
        [blocks[..., m, :, m, :] for m in range(n_blocks)], dim=-3
    ).movedim(-3, 0).contiguous().clone()
    if prof:
        t_prof = _gdn_prof_end("solve_extract_diag", t_prof)
    for i in range(1, block):
        row = diag[..., i, :i].clone()
        sub = diag[..., :i, :i].clone()
        diag[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    diag = diag + _cached_eye(block, attn.dtype, attn.device)
    if prof:
        t_prof = _gdn_prof_end("solve_diag_loop", t_prof)
    tblocks = [[None] * n_blocks for _ in range(n_blocks)]
    for i in range(n_blocks):
        tblocks[i][i] = diag[i]
    for i in range(1, n_blocks):
        for j in range(i):
            acc = None
            for k in range(j, i):
                term = torch.matmul(blocks[..., i, :, k, :], tblocks[k][j])
                acc = term if acc is None else acc + term
            tblocks[i][j] = torch.matmul(diag[i], acc)
    if prof:
        t_prof = _gdn_prof_end("solve_offdiag", t_prof)
    zero = torch.zeros_like(tblocks[0][0])
    rows = [
        torch.cat(
            [tblocks[i][j] if j <= i else zero for j in range(n_blocks)], dim=-1
        )
        for i in range(n_blocks)
    ]
    out = torch.cat(rows, dim=-2)
    if prof:
        _gdn_prof_end("solve_assemble", t_prof)
    return out


def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    use_qk_l2norm_in_kernel: bool = True,
    *,
    state_checkpoints: tuple[int, ...] = (),
    capture_state: Callable[[int, torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    '分块 Gated Delta Rule 递归（prefill 金标准，纯 torch）。'
    if state_checkpoints and capture_state is None:
        raise ValueError("state_checkpoints require capture_state")
    prof = _GDN_PROF_ACTIVE
    t_prof = _gdn_prof_begin() if prof else 0.0
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        query = _l2norm(query, dim=-1)
        key = _l2norm(key, dim=-1)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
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
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = _cached_triu_mask(chunk_size, query.device)
    # 同一批 fp16 操作数在多个矩阵乘间复用：只转一次，省去 _gdn_mm 重复 half cast。
    def _mm(a, b, a_h=None, b_h=None):
        if _GDN_MM_HALF and a.dtype == torch.float32:
            return ((a.half() if a_h is None else a_h) @
                    (b.half() if b_h is None else b_h)).float()
        return a @ b
    key_t = key.transpose(-1, -2)
    key_t_h = key_t.half() if _GDN_MM_HALF else None
    if prof:
        t_prof = _gdn_prof_end("rule_prep", t_prof)
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    if prof:
        t_prof = _gdn_prof_end("rule_decay", t_prof)
    attn = -(_mm(k_beta, key_t, b_h=key_t_h) * decay_mask).masked_fill(mask, 0)
    if prof:
        t_prof = _gdn_prof_end("rule_attn", t_prof)
    if _GDN_SOLVE_BLOCK and 0 < _GDN_SOLVE_BLOCK < chunk_size:
        if _GDN_SOLVE_MODE == "recursive" and chunk_size == 64:
            attn = _gdn_solve_lower_recursive(attn)
        else:
            attn = _gdn_solve_lower(attn, chunk_size, _GDN_SOLVE_BLOCK)
    else:
        for i in range(1, min(chunk_size, sequence_length)):
            row = attn[..., i, :i].clone()
            sub = attn[..., :i, :i].clone()
            attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
        attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    if prof:
        t_prof = _gdn_prof_end("rule_solve", t_prof)
    attn_h = attn.half() if _GDN_MM_HALF else None
    value = _mm(attn, v_beta, a_h=attn_h)
    k_cumdecay = _mm(attn, k_beta * g.exp().unsqueeze(-1), a_h=attn_h)
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value).unsqueeze(0)  # 差异②：[H, K, V] → [1, H, K, V]
    )
    if prof:
        t_prof = _gdn_prof_end("rule_apply", t_prof)
    n_chunks = total_sequence_length // chunk_size
    checkpoints = set(state_checkpoints)
    if _GDN_SCAN:
        # 两遍扫描：① 全部 chunk 批量算出 M_c / N_c / R_c / P_c；② 只做 chunk 间状态递推。
        decay_end = g[:, :, :, -1].exp()                                    # [1,H,NC]
        kg = (key * (g[:, :, :, -1, None] - g).exp().unsqueeze(-1)).transpose(-1, -2)  # [1,H,NC,K,CS]
        eye_k = _cached_eye(k_head_dim, value.dtype, value.device)
        kg_h = kg.half() if _GDN_MM_HALF else None
        kcd_h = k_cumdecay.half() if _GDN_MM_HALF else None
        value_h = value.half() if _GDN_MM_HALF else None
        mm = (decay_end[..., None, None] * eye_k - _mm(
            kg, k_cumdecay, a_h=kg_h, b_h=kcd_h)).contiguous()
        nn = _mm(kg, value, a_h=kg_h, b_h=value_h)
        attn0 = (_mm(query, key_t, b_h=key_t_h) * decay_mask).contiguous()    # [1,H,NC,CS,CS]
        attn0_h = attn0.half() if _GDN_MM_HALF else None
        rr = _mm(attn0, value, a_h=attn0_h, b_h=value_h)
        pp = (query * g.exp().unsqueeze(-1) - _mm(
            attn0, k_cumdecay, a_h=attn0_h, b_h=kcd_h)).contiguous()
        if prof:
            t_prof = _gdn_prof_end("rule_scan_prep", t_prof)
        # 分组：组内批量算 M/N 并递推，组间只传状态。分组上限决定中间张量（M、state）
        group = max(1, _GDN_SCAN_GROUP)
        core_attn_out = torch.empty_like(value)
        state = last_recurrent_state
        for start in range(0, n_chunks, group):
            stop = min(start + group, n_chunks)
            width = stop - start
            g_mm = mm[:, :, start:stop]
            g_nn = nn[:, :, start:stop]
            if _GDN_MM_HALF and g_mm.dtype == torch.float32:
                g_mm_ops = g_mm.half().unbind(dim=2)
            else:
                g_mm_ops = g_mm.unbind(dim=2)
            g_nn_ops = g_nn.unbind(dim=2)
            half_state = _GDN_MM_HALF and state.dtype == torch.float32
            state_list = []
            for i in range(width):
                state_list.append(state)
                if half_state:
                    state = (g_mm_ops[i] @ state.half()).float() + g_nn_ops[i]
                else:
                    state = (g_mm_ops[i] @ state) + g_nn_ops[i]
                offset = (start + i + 1) * chunk_size
                if offset in checkpoints:
                    state = capture_state(offset, state.squeeze(0)).unsqueeze(0)
            states = torch.stack(state_list, dim=2)
            core_attn_out[:, :, start:stop] = rr[:, :, start:stop] + _gdn_mm(pp[:, :, start:stop], states)
        last_recurrent_state = state
        if prof:
            t_prof = _gdn_prof_end("rule_scan_loop", t_prof)
    else:
        core_attn_out = torch.zeros_like(value)
        for i in range(0, n_chunks):
            q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
            attn = _gdn_mm(q_i, k_i.transpose(-1, -2)) * decay_mask[:, :, i]
            v_prime = _gdn_mm(k_cumdecay[:, :, i], last_recurrent_state)
            v_new = v_i - v_prime
            attn_inter = _gdn_mm(q_i * g[:, :, i, :, None].exp(), last_recurrent_state)
            core_attn_out[:, :, i] = attn_inter + _gdn_mm(attn, v_new)
            last_recurrent_state = (
                last_recurrent_state * g[:, :, i, -1, None, None].exp()
                + _gdn_mm((k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2), v_new)
            )
            offset = (i + 1) * chunk_size
            if offset in checkpoints:
                last_recurrent_state = capture_state(
                    offset, last_recurrent_state.squeeze(0)).unsqueeze(0)
        if prof:
            t_prof = _gdn_prof_end("rule_scan_loop", t_prof)
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    if prof:
        _gdn_prof_end("rule_tail", t_prof)
    return core_attn_out.squeeze(0), last_recurrent_state.squeeze(0)
