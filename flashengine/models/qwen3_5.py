"""Qwen3.5 dense/MoE 文本模型：Gated DeltaNet + 门控全注意力。

GDN 数学来自历史 qwen35-dflash 分支，按 Transformers 的 chunk/recurrent
参考公式验证。全注意力、MLP、路由专家与共享专家走现有三后端接口；310P 的
短卷积采用静态展开。多模态检查点只加载 language_model，视觉塔与 MTP 不加载。

TargetModelAdapter 选择文本配置和层输出 aux；RecurrentStateRuntime 管理
conv/SSM 主槽、投机行槽与接受后回滚。只有 full_attention 层分配分页 KV。
"""

import os
import time
from collections.abc import Callable

import torch
from flashengine.parallel.context import (
    rank as parallel_rank,
    world_size as parallel_world_size,
)
import torch.nn.functional as F
from torch import nn

from flashengine.layers.attention import Attention
from flashengine.layers.embed_head import ParallelLMHead, VocabParallelEmbedding
from flashengine.layers.linear import MergedColumnParallelLinear, QKVParallelLinear, RowParallelLinear, ReplicatedLinear
from flashengine.layers.layernorm import GemmaRMSNorm, RMSNormGated
from flashengine.layers.rotary_embedding import get_partial_rope
from flashengine.models.qwen3 import Qwen3MLP
from flashengine.models.qwen3_moe import Qwen3MoeSparseMoeBlock, Qwen3MoeForCausalLM
from flashengine.backends import get_backend
from flashengine.utils.context import get_context
from flashengine.utils.loader import default_weight_loader

# GDN 递推的两遍扫描（chunk-parallel scan）：把逐 chunk 的状态递推改写成
#   s_{c+1} = M_c s_c + N_c （M_c = a_c I - kg_c kcd_c，N_c = kg_c value_c）
# 第一遍对全部 chunk 批量算出 M/N/输出项，第二遍只做 80 次小型矩阵递推。
# 数值上与逐 chunk 版等价（都是 fp32 同序矩阵乘），但下发次数从 ~8/chunk 降到 ~1/chunk。
# 默认启用；设置 FLASHENGINE_GDN_SCAN=0 可回退逐 chunk 递推。
_GDN_SCAN = os.environ.get("FLASHENGINE_GDN_SCAN", "1") != "0"
# 单个扫描分组的 chunk 数上限：分组只影响（M/N/state 的）中间张量显存，不影响正确性。
# 128 chunk = 8,192 token，中间张量约 2×270 MB；40K 输入会被切成 5 组，靠组间状态串接。
_GDN_SCAN_GROUP = int(os.environ.get("FLASHENGINE_GDN_SCAN_GROUP", "128") or 128)
# GDN 内部小矩阵乘的数据精度：fp32（历史默认，310P 上 128×128 的 fp32 乘法无 cube 加速）
# 或 fp16（操作数降到 fp16、累加仍在 fp32，纯速度换精度）。溢出风险由 l2norm/decay<=1 约束。
_GDN_MM_HALF = os.environ.get("FLASHENGINE_GDN_MM", "fp32").lower() == "fp16"
_GDN_STATE_DTYPE = torch.float16 if _GDN_MM_HALF else torch.float32
# 前向替换求解 (I-A)X=I 的分块大小：每层把 64 次串行小算子折叠为
# block 内 16 次（4 个对角块并行）加少量块间矩阵乘，减少 310P 上
# 逐行小 kernel 的发射/编译开销。设 0 回退原始 64 行循环。
_GDN_SOLVE_BLOCK = int(os.environ.get("FLASHENGINE_GDN_SOLVE_BLOCK", "16") or 0)
# 三角求逆算法选择：recursive = 64x64 分块递归求逆（16x16 对角块内 fp32
# 因子分解 (I-A)^-1 = Π(I+A^(2^j))，再递归合并 32/64 块）；block = 旧分块
# 对角求解。两者全程 fp32；设 FLASHENGINE_GDN_SOLVE_BLOCK=0 回退逐行替换。
_GDN_SOLVE_MODE = os.environ.get("FLASHENGINE_GDN_SOLVE_MODE", "recursive").strip().lower()
# 诊断剖析（仅 FLASHENGINE_GDN_PROFILE=1 时开启；逐阶段 synchronize 取真实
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

# Qwen3.5 packed 权重重映射（repo 格式：检查点子串 → (参数子串, 分片号)）。
# qkv/gate_up 与 qwen3.py 相同；GDN 条目对应 vllm qwen3_5.py
# packed_modules_mapping 的 "in_proj_qkvz": ["in_proj_qkv", "in_proj_z"] /
# "in_proj_ba": ["in_proj_b", "in_proj_a"]（检查点 [q,k,v,z] / [b,a] 非交织布局）。
# in_proj_qkv（单张量 [q|k|v] → 前三分片）在 load_weights 特判，不放此表。
PACKED_MODULES_MAPPING = {
    "q_proj": ("qkv_proj", "q"),
    "k_proj": ("qkv_proj", "k"),
    "v_proj": ("qkv_proj", "v"),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
    "in_proj_z": ("in_proj_qkvz", 3),
    "in_proj_b": ("in_proj_ba", 0),
    "in_proj_a": ("in_proj_ba", 1),
}

# 检查点里跳过视觉塔和 MTP；lm_head 只在与 embedding 绑定时跳过。
_SKIP_PREFIXES = ("mtp.", "model.mtp.", "model.visual.", "visual.")
# 多模态壳内 text 权重前缀（index.json 实测：model.language_model.layers.N.* 等）。
_TEXT_PREFIX = "model.language_model."


def _gdn_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """GDN 内部矩阵乘：可选把操作数降到 fp16（结果仍回到输入精度）。

    310P 的 cube 只对 fp16 生效，fp32 的 64×64 / 64×128 小矩阵乘实际是向量核在跑；
    fp16 操作数 + fp32 累加在实测里数值稳定（decay ≤ 1、q/k 已 l2norm）。
    """
    if _GDN_MM_HALF and a.dtype == torch.float32:
        return (a.half() @ b.half()).float()
    return a @ b


def _l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """逐头 L2 归一化（非 RMS）：x / ||x||₂（+eps）。

    逐行对表 transformers modeling_qwen3_5.py l2norm（L242-245，注释声明对齐
    FLA l2norm_fwd）。GDN 的 q/k 归一化是 L2 而非 RMSNorm。
    """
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
    """GDN 门控：g = -exp(A_log)·softplus(a + dt_bias)（逐 v-head 标量，fp32）；
    beta = sigmoid(b)（模型 dtype，递归内再升 fp32）。

    出处：transformers Qwen3_5GatedDeltaNet.forward L497-499（= vllm
    qwen_gdn_linear_attn.fused_gdn_gating kernel：g = -A_log.float().exp() *
    softplus(a.float() + dt_bias)，beta = b.sigmoid()）。fp32 计算防 fp16 下
    A → -inf（vllm 同款注释）。
    """
    if neg_exp_a is None:
        neg_exp_a = -A_log.float().exp()
    g = neg_exp_a * F.softplus(a.float() + dt_bias)
    beta = torch.sigmoid(b)
    return g, beta


def _gdn_solve_lower_recursive(attn: torch.Tensor) -> torch.Tensor:
    """64x64 严格下三角 (I-A)^-1 的 fp32 分块递归求逆。

    16x16 对角块用 fp32 因子分解（3 次倍增 = 6 个批量小矩阵乘，替代 15 轮
    4 算子串行递推）；随后 32x32 / 64x64 用 2x2 分块下三角求逆公式合并。
    与旧 block16 相比发射数 ~100 -> ~28，全程 fp32 避免 fp16 幂次溢出。
    """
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
    # 32x32: T10 = D1 @ A10 @ D0, T32 = D3 @ A32 @ D2（两条支路批量算）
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
    # 64x64: T_BL = T_BR @ A_BL @ T_TL
    a_bl = blocks[..., 2:4, :, 0:2, :].reshape(*lead, 32, 32)
    t_bl = t_br @ (a_bl @ t_tl)
    zero32 = torch.zeros_like(t_tl)
    return torch.cat([
        torch.cat([t_tl, zero32], dim=-1),
        torch.cat([t_bl, t_br], dim=-1),
    ], dim=-2)


def _gdn_solve_lower(attn: torch.Tensor, chunk_size: int, block: int) -> torch.Tensor:
    """求严格下三角矩阵 A（attn）对应的 (I-A)^{-1}，返回含单位对角的结果。

    原始逐行前向替换需 chunk_size-1 次串行小算子；分块后对角块内的
    递推并行批处理（block-1 次），块间用矩阵乘组合。数学等价，仅改变
    浮点结合顺序。
    """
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
    # [*lead, n_blocks, block, block] -> [n_blocks, *lead, block, block]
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
    """分块 Gated Delta Rule 递归（prefill 金标准，纯 torch）。

    逐行移植 transformers modeling_qwen3_5.py torch_chunk_gated_delta_rule
    （L249-327，torch 原生 fallback 分支）。与原版的差异仅两点（已注释）：
    ① 固定 batch=1（本引擎 prefill 逐序列调用，n_seqs ≤ max_num_seqs 的 python 循环）；
    ② initial_state 接收 [H, K, V]（升维成 [1, H, K, V]；普通 prefill 传 None=零态，
    spec verify 行经 gdn_has_initial 传槽内状态）。

    输入：query/key/value [1, L, H, D]（模型 dtype）；g/beta [1, L, H]（g fp32）。
    输出：(core_attn_out [L, H, V] 模型 dtype, final_state [H, K, V] fp32)。
    chunk 大小 64 = transformers 默认参数（FLA_CHUNK_SIZE）。
    state_checkpoints 是调用内的 chunk 末端偏移。capture_state 保存状态，
    并返回下一 chunk 使用的状态，以保留分段路径的缓存精度舍入。
    """
    if state_checkpoints and capture_state is None:
        raise ValueError("state_checkpoints require capture_state")
    prof = _GDN_PROF_ACTIVE
    t_prof = _gdn_prof_begin() if prof else 0.0
    initial_dtype = query.dtype
    if use_qk_l2norm_in_kernel:
        # q/k 逐头 L2 归一化在输入 dtype 内进行，随后整批升 fp32（与原版同序）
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
    # reshape 到 chunk：[1, H, NC, CS, D]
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

    # chunk 内衰减矩阵：decay_mask[i, j] = exp(g_i - g_j)（i ≥ j）
    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    if prof:
        t_prof = _gdn_prof_end("rule_decay", t_prof)
    # 求解 (I - L) w = v_beta 的前向替换循环；分块路径把对角块递推并行化。
    attn = -(_mm(k_beta, key_t, b_h=key_t_h) * decay_mask).masked_fill(mask, 0)
    if prof:
        t_prof = _gdn_prof_end("rule_attn", t_prof)
    if _GDN_SOLVE_BLOCK and 0 < _GDN_SOLVE_BLOCK < chunk_size:
        if _GDN_SOLVE_MODE == "recursive" and chunk_size == 64:
            attn = _gdn_solve_lower_recursive(attn)
        else:
            attn = _gdn_solve_lower(attn, chunk_size, _GDN_SOLVE_BLOCK)
    else:
        # 短 prefill 的末尾补零行在严格下三角矩阵中恒为零，无需求解；
        # 多 chunk 时保留完整求解，避免改变任何真实行的运算顺序。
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
        #   s_{c+1} = M_c s_c + N_c
        #   out_c   = R_c + P_c s_c
        # 其中（value 已是 W v_beta）：
        #   M_c = exp(g_c[-1]) I - kg_c kcd_c, N_c = kg_c value_c,
        #   R_c = attn0_c value_c,          P_c = q_c exp(g_c) - attn0_c kcd_c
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
        # 的显存峰值，超长输入靠多组串接，正确性与单组完全一致。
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

        # 逐 chunk 递推（状态跨 chunk 传递；chunk 内向量批量计算）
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
    # 差异①：去掉 batch 维（恒为 1）
    return core_attn_out.squeeze(0), last_recurrent_state.squeeze(0)


class Qwen3_5Attention(nn.Module):
    """门控全注意力（full_attention 层）。

    出处：vllm qwen3_next.py Qwen3NextAttention（Qwen3.5 复用同结构）+ transformers
    Qwen3_5Attention。要点：
    - qkv 输出 2×q_size + 2×kv_size：检查点 q_proj 输出 2×q_size（q+gate 逐头配对，
      config attn_output_gate=true），经 QKVParallelLinear 以 total_heads×(1+gate) 装载
      （vllm qwen3_next.py L267-275）；
    - q/gate 逐头拆分：q_gate.view(H, 2×head_dim) 后 chunk（transformers
      Qwen3_5Attention.forward L667-670 同款，检查点行序 [head0_q|head0_gate|...]）；
    - q_norm/k_norm 为 Gemma 式 RMSNorm（weight+1，transformers Qwen3_5RMSNorm），
      作用于完整 head_dim、先 norm 后 rope；
    - attn 输出 × sigmoid(gate)（vllm qwen3_next.py L397-398）后过 o_proj。
    """

    def __init__(self, config) -> None:
        super().__init__()
        tp_size = parallel_world_size()
        self.total_num_heads = config.num_attention_heads
        self.total_num_kv_heads = config.num_key_value_heads
        assert self.total_num_heads % tp_size == 0
        assert self.total_num_kv_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = config.head_dim
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.attn_output_gate = getattr(config, "attn_output_gate", True)
        assert self.attn_output_gate, "Qwen3.5 全注意力层为门控注意力（attn_output_gate=true）"

        # q 输出翻倍含 gate：QKVParallelLinear 的「总头数」按 total×(1+gate) 传
        self.qkv_proj = QKVParallelLinear(
            config.hidden_size,
            self.head_dim,
            self.total_num_heads * (1 + self.attn_output_gate),
            self.total_num_kv_heads,
            bias=getattr(config, "attention_bias", False),
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            config.hidden_size,
            bias=False,
        )
        # rope 参数：Qwen3.5 用新式 rope_parameters dict（rope_theta / partial_rotary_factor），
        # 兼容旧式顶层字段；mrope_section / mrope_interleaved 仅多模态有效（text-only
        # 三行位置相同，见 PartialRotaryEmbedding 注释）。Qwen3.5-2B：256×0.25 → 64 维旋转。
        rp = getattr(config, "rope_parameters", None) or {}
        rope_theta = rp.get("rope_theta", getattr(config, "rope_theta", 10000000.0))
        partial = rp.get("partial_rotary_factor", getattr(config, "partial_rotary_factor", 1.0))
        self.rotary_emb = get_partial_rope(
            self.head_dim,
            int(self.head_dim * partial),
            config.max_position_embeddings,
            rope_theta,
        )
        self.attn = Attention(self.num_heads, self.head_dim, self.scaling, self.num_kv_heads)
        self.q_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = GemmaRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    # attention 经后端算子执行，设备 Graph 不需要对整模型做 Dynamo 编译。
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q_gate, k, v = qkv.split([self.q_size * 2, self.kv_size, self.kv_size], dim=-1)
        q_gate = q_gate.view(-1, self.num_heads, 2 * self.head_dim)
        q, gate = torch.chunk(q_gate, 2, dim=-1)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        # decode 路径 flash_attn_with_kvcache 返回 [n, 1, H, D]（prefill 为
        # [n, H, D]）——统一回 [n, H, D] 再过门控，否则 sigmoid(gate) 广播会把
        # 序列维错乘成 [n, H, H, D]（qwen3.py 用 view(-1, q_size) 侧身绕开，
        # 本层有逐头 gate 必须显式归形）。
        o = o.view(-1, self.num_heads, self.head_dim)
        # 门控：attn 输出 × sigmoid(gate)（逐头广播）
        o = o * torch.sigmoid(gate)
        return self.o_proj(o.flatten(1, -1))


class Qwen3_5GatedDeltaNet(nn.Module):
    """Gated DeltaNet 线性注意力（linear_attention 层，纯 torch 实现）。

    工程形态对齐 vllm qwen_gdn_linear_attn.py（Qwen3.5 非交织布局）：
    - in_proj_qkvz = MergedColumnParallelLinear(hidden → [q,k,v,z] 四分片，
      检查点 in_proj_qkv([q|k|v]) + in_proj_z 分片装入，见 load_weights）；
    - in_proj_ba = MergedColumnParallelLinear(hidden → [b,a])；
    - conv1d 深度可分离（groups=conv_dim，无 bias），检查点权重实测 [conv_dim, 1, K]
      （transformers nn.Conv1d 保存形态），按列 narrow 进本地 [dim_local, 1, K]（兼容 2D）；
    - conv 输出过 silu（activation = config.hidden_act，vllm gdn/base.py
      self.activation = config.hidden_act，causal_conv1d_fn/update 应用之）；
    - A_log / dt_bias 为 [num_v_heads] 的 fp32 参数（vllm A_log 显式 fp32；本任务
      契约两者均 fp32，计算时 .float() 升精度，见 _gdn_gating）；
    - 输出 norm = RMSNormGated（逐 v-head、norm 先 gate 后）→ out_proj。
    状态：conv_cache [slots, conv_dim, K-1]（模型 dtype，存 raw 输入窗口）+
    ssm_cache [slots, H, K, V]（fp32），均由引擎注入本层专属切片视图。
    """

    def __init__(self, config) -> None:
        super().__init__()
        self.tp_rank = parallel_rank()
        tp_size = parallel_world_size()
        self.tp_size = tp_size
        self.hidden_size = config.hidden_size
        self.total_num_k_heads = config.linear_num_key_heads
        self.total_num_v_heads = config.linear_num_value_heads
        assert self.total_num_k_heads % tp_size == 0
        assert self.total_num_v_heads % tp_size == 0
        self.num_k_heads = self.total_num_k_heads // tp_size
        self.num_v_heads = self.total_num_v_heads // tp_size
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = self.num_k_heads * self.head_k_dim
        self.value_dim = self.num_v_heads * self.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.activation = config.hidden_act
        assert self.activation in ("silu", "swish"), f"不支持的 conv 激活 {self.activation}"
        self.rms_norm_eps = config.rms_norm_eps
        # GQA 展开（transformers L500-502；Qwen3.5-2B 为 16/16=1，即无展开）
        self.gqa_ratio = self.total_num_v_heads // self.total_num_k_heads

        # 投影（分片顺序 [q,k,v,z] / [b,a]，output_sizes 传完整尺寸、层内按 TP 切）
        self.in_proj_qkvz = MergedColumnParallelLinear(
            self.hidden_size,
            [
                self.total_num_k_heads * self.head_k_dim,
                self.total_num_k_heads * self.head_k_dim,
                self.total_num_v_heads * self.head_v_dim,
                self.total_num_v_heads * self.head_v_dim,
            ],
            bias=False,
        )
        self.in_proj_ba = MergedColumnParallelLinear(
            self.hidden_size,
            [self.total_num_v_heads, self.total_num_v_heads],
            bias=False,
        )
        # 深度可分离因果卷积：weight [conv_dim, 1, K]（本地分片），模块 forward 不用，
        # 前向经 F.conv1d(·, weight, groups=conv_dim)（与 transformers nn.Conv1d 同构）。
        # 310P 注意：nn.Conv1d 默认 reset_parameters（kaiming uniform）会以
        # StatelessRandomUniformV2 走 AICPU，在 310P 旧驱动上直接报错（aicpu exception
        # → 流污染 507018）；故先在 CPU 上建模块再搬到默认设备，权重随后由 checkpoint
        # 覆盖（同 dspark 草稿的 CPU 建空权重模式）。
        with torch.device("cpu"):
            self.conv1d = nn.Conv1d(
                self.conv_dim,
                self.conv_dim,
                kernel_size=self.conv_kernel_size,
                groups=self.conv_dim,
                bias=False,
            )
        self.conv1d = self.conv1d.to(torch.get_default_device())
        self.conv1d.weight.weight_loader = self._conv_weight_loader

        # 离散化参数（fp32，见类注释）；检查点 [total_v_heads]，TP 按头 narrow
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.dt_bias.weight_loader = self._head_param_weight_loader
        self.A_log.weight_loader = self._head_param_weight_loader

        # 输出：逐 v-head RMSNormGated（head_v_dim 作用域）+ RowParallel
        output_gate_type = getattr(config, "output_gate_type", "silu")
        if output_gate_type == "swish":
            output_gate_type = "silu"  # vllm L453-454 同款别名归一
        self.norm = RMSNormGated(self.head_v_dim, eps=self.rms_norm_eps, activation=output_gate_type)
        self.out_proj = RowParallelLinear(
            self.total_num_v_heads * self.head_v_dim, self.hidden_size, bias=False)

        # 状态池切片（引擎注入；占位空张量与 Attention.k_cache 哨兵同款）
        self.backend = get_backend()
        self.conv_cache = torch.tensor([])
        self.ssm_cache = torch.tensor([])

    def _conv_weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        # 检查点实测 [conv_dim_full, 1, K]（transformers nn.Conv1d 保存形态，3D）；
        # 兼容 2D [conv_dim_full, K]（vllm 检查点口径）——统一到 3D 后按
        # [q|k|v] 三段分别 TP 分片（与 in_proj_qkv 的打包分片顺序一致）；
        # 不能整段 contiguous chunk：TP=2 时前半会变成 [q_all|k_all]，v 丢失。
        w = loaded_weight.unsqueeze(1) if loaded_weight.ndim == 2 else loaded_weight
        total_key_dim = self.total_num_k_heads * self.head_k_dim
        total_value_dim = self.total_num_v_heads * self.head_v_dim
        q, k, v = w.split([total_key_dim, total_key_dim, total_value_dim], dim=0)
        local = torch.cat([
            part.chunk(self.tp_size, dim=0)[self.tp_rank] for part in (q, k, v)
        ], dim=0)
        param.data.copy_(local)

    def _head_param_weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        # A_log / dt_bias：检查点 [total_v_heads] → 本地 [v_heads]（逐头 narrow）
        shard = param.data.size(0)
        param.data.copy_(loaded_weight.narrow(0, self.tp_rank * shard, shard))

    def _act(self, x: torch.Tensor) -> torch.Tensor:
        # conv 输出激活 = config.hidden_act（silu ≡ swish）
        return F.silu(x)

    # prefill 逐序列执行；decode 与 verify 行段在设备图中保持静态形状。
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ctx = get_context()
        prof = _GDN_PROF_ACTIVE and ctx.is_prefill
        t_prof = _gdn_prof_begin() if prof else 0.0

        # 消融/holding 缓存：-exp(A_log) 与 dt_bias 不随前向变化（权重加载后
        # 固定），按参数版本缓存；原式在 `g` 的乘法顺序保持逐位一致。
        gate_cache = getattr(self, "_gdn_gate_cache", None)
        gate_key = (self.A_log.data_ptr(), self.A_log._version,
                    self.dt_bias.data_ptr(), self.dt_bias._version)
        if gate_cache is None or gate_cache[0] != gate_key:
            gate_cache = (
                gate_key,
                -self.A_log.detach().float().exp(),
                self.dt_bias.detach(),
            )
            self._gdn_gate_cache = gate_cache
        self._gdn_neg_exp_a, self._gdn_dt_bias = gate_cache[1], gate_cache[2]

        # ---- 投影（整批一次）----
        qkvz = self.in_proj_qkvz(hidden_states)
        ba = self.in_proj_ba(hidden_states)
        qkv_size = self.key_dim * 2 + self.value_dim
        # Qwen3.5 非交织布局：检查点/权重序即 [q,k,v,z]（vllm forward_cuda L856-863）
        mixed_qkv, z = qkvz.split([qkv_size, self.value_dim], dim=-1)
        z = z.view(-1, self.num_v_heads, self.head_v_dim)
        b, a = ba.chunk(2, dim=-1)  # [n, H]，检查点顺序 [b, a]
        if prof:
            t_prof = _gdn_prof_end("gdn_proj", t_prof)

        if ctx.gdn_state_mode == "row":
            # DFlash verify 逐行落槽（阶段2）：slots=写基址、carry_slots=行 0 读槽
            # （has_initial 不消费，见 _forward_rows docstring）。图捕获静态模式
            # （阶段3）：gdn_row_bases 非 None 时写基址/段界由引擎以 host 常量注入
            # （省 tolist host 同步——捕获期禁止 D2H），此时不要求 gdn_state_slots。
            assert ctx.gdn_carry_slots is not None and (
                ctx.gdn_state_slots is not None or ctx.gdn_row_bases is not None), (
                "'row' 模式需注入 context.gdn_carry_slots（行 0 读槽）与 "
                "context.gdn_state_slots（eager 写基址）或 gdn_row_bases（图捕获 "
                "host 静态写基址）之一")
            core = self._forward_rows(mixed_qkv, b, a, ctx)
        else:
            # GDN 状态槽元数据由引擎注入 context（阶段 1b 契约字段）
            slots = ctx.gdn_state_slots
            has_initial = ctx.gdn_has_initial
            assert slots is not None and has_initial is not None, (
                "引擎未注入 GDN 状态槽元数据（context.gdn_state_slots / gdn_has_initial，阶段 1b 契约）")
            if ctx.is_prefill:
                core = self._forward_prefill(mixed_qkv, b, a, slots, has_initial, ctx)
            else:
                core = self._forward_decode(
                    mixed_qkv, b, a, slots, has_initial, ctx.gdn_host_slots)
        if prof:
            t_prof = _gdn_prof_end("gdn_core_total", t_prof)
        # 输出归一化：逐 (token, v-head) 的 RMSNormGated（norm(o) * silu(z)）→ out_proj
        core = self.norm(core, z)
        if prof:
            t_prof = _gdn_prof_end("gdn_norm_gate", t_prof)
        out = self.out_proj(core.flatten(1, -1))
        if prof:
            t_prof = _gdn_prof_end("gdn_out_proj", t_prof)
        return out

    def _forward_prefill(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        slots,
        has_initial,
        ctx,
    ) -> torch.Tensor:
        """prefill：按调度 chunk 推进各序列，保存末态供后续 chunk/decode 复用。"""
        # 复用引擎 host 元数据，不让 18 层分别将设备长度/槽号读回。
        if ctx.host_seq_lens_q is not None:
            cu = [0]
            for length in ctx.host_seq_lens_q.tolist():
                cu.append(cu[-1] + length)
        else:
            cu = ctx.cu_seqlens_q.tolist()
        slots_l = ctx.gdn_host_slots if ctx.gdn_host_slots is not None else slots.tolist()
        init_l = ctx.gdn_host_initial if ctx.gdn_host_initial is not None else has_initial.tolist()
        n_seqs = len(cu) - 1
        core = torch.empty(
            mixed_qkv.size(0), self.num_v_heads, self.head_v_dim,
            dtype=mixed_qkv.dtype, device=mixed_qkv.device,
        )
        conv_w = self.conv1d.weight  # [conv_dim, 1, K]
        state_len = self.conv_kernel_size - 1
        for i in range(n_seqs):
            s0, s1 = cu[i], cu[i + 1]
            seq_len = s1 - s0
            t_prof = _gdn_prof_begin() if _GDN_PROF_ACTIVE else 0.0
            x_i = mixed_qkv[s0:s1].transpose(0, 1).unsqueeze(0)  # [1, conv_dim, L]
            slot = slots_l[i]
            # 因果卷积：零初始态 = 左补 state_len 个零后 valid 卷积
            #（等价 vllm causal_conv1d_fn 的 padding=K-1 取前 L；有初始态 = 左拼槽内
            # raw 窗口，spec verify 行经 gdn_has_initial 消费）。
            slot_range = slice(slot, slot + 1)
            if init_l[i]:
                x_ext = torch.cat([self.conv_cache[slot_range], x_i], dim=-1)
            else:
                x_ext = F.pad(x_i, (state_len, 0))
            conv_out = self.backend.gdn_causal_conv1d(x_ext, conv_w)[:, :, :seq_len]
            conv_out = self._act(conv_out)
            # conv 末态 = 未过卷积/激活的 raw 输入末 state_len 窗
            #（vllm causal_conv1d_fn / transformers causal_conv1d_update 均存 raw 窗口）
            self.conv_cache[slot_range].copy_(
                x_ext[:, :, -state_len:].to(self.conv_cache.dtype))
            if _GDN_PROF_ACTIVE:
                t_prof = _gdn_prof_end("gdn_conv", t_prof)

            # 拆 q/k/v（conv 后）并按头展开
            qkv_i = conv_out.squeeze(0).transpose(0, 1)  # [L, conv_dim]
            q, k, v = qkv_i.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.view(seq_len, self.num_k_heads, self.head_k_dim)
            k = k.view(seq_len, self.num_k_heads, self.head_k_dim)
            v = v.view(seq_len, self.num_v_heads, self.head_v_dim)
            if self.gqa_ratio > 1:
                # k 头按 GQA 组展开到 v 头数（transformers L500-502）
                q = q.repeat_interleave(self.gqa_ratio, dim=1)
                k = k.repeat_interleave(self.gqa_ratio, dim=1)

            g, beta = _gdn_gating(a[s0:s1], b[s0:s1], self.A_log, self._gdn_dt_bias,
                                  neg_exp_a=self._gdn_neg_exp_a)
            if _GDN_PROF_ACTIVE:
                t_prof = _gdn_prof_end("gdn_split_gating", t_prof)
            fused = getattr(self.backend, "supports_fused_gdn_prefill", False)
            if fused:
                q = (_l2norm(q).float() * self.head_k_dim ** -0.5).contiguous()
                k = _l2norm(k).float().contiguous()
            checkpoints = (ctx.gdn_prefix_checkpoints[i]
                           if ctx.gdn_prefix_checkpoints is not None else ())
            # 对齐的快照可在同一次 chunk rule 中截取。超长序列保留原有分段以限制工作区。
            inline_checkpoints = ()
            if (checkpoints and not fused and seq_len <= 8192
                    and all(offset % 64 == 0 for offset in checkpoints if offset < seq_len)):
                inline_checkpoints = tuple(offset for offset in checkpoints if offset < seq_len)

            def capture_state(offset, state):
                stored_state = state.to(self.ssm_cache.dtype)
                ctx.gdn_prefix_capture(
                    self.prefix_layer_index, i, offset,
                    x_ext[0, :, offset:offset + state_len], stored_state)
                # 与分段路径一致，下一段读回缓存 dtype 舍入后的状态。
                return stored_state.to(state.dtype)

            ends = sorted(set((*checkpoints, seq_len)).difference(inline_checkpoints))
            begin = 0
            for end in ends:
                initial = init_l[i] or begin > 0
                if fused:
                    flags = (has_initial[i:i + 1] if begin == 0
                             else torch.ones_like(has_initial[i:i + 1]))
                    o_i = self.backend.gdn_recurrent(
                        q[begin:end], k[begin:end], v[begin:end].contiguous(),
                        g[begin:end], beta[begin:end], self.ssm_cache, slots[i:i + 1],
                        rows=end - begin, initial=flags)
                else:
                    o_i, final_state = chunk_gated_delta_rule(
                        q[begin:end].unsqueeze(0), k[begin:end].unsqueeze(0),
                        v[begin:end].unsqueeze(0), g[begin:end].unsqueeze(0),
                        beta[begin:end].unsqueeze(0),
                        initial_state=(self.ssm_cache[slot_range][0]
                                       if initial else None),
                        state_checkpoints=inline_checkpoints,
                        capture_state=capture_state)
                    self.ssm_cache[slot_range].copy_(
                        final_state.unsqueeze(0).to(self.ssm_cache.dtype))
                core[s0 + begin:s0 + end] = o_i.to(core.dtype)
                if end in checkpoints:
                    ctx.gdn_prefix_capture(
                        self.prefix_layer_index, i, end,
                        x_ext[0, :, end:end + state_len],
                        self.ssm_cache[slot_range][0])
                begin = end
            if _GDN_PROF_ACTIVE:
                t_prof = _gdn_prof_end("gdn_chunk_rule", t_prof)
        return core

    def _forward_decode(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        slots,
        has_initial,
        host_slots=None,
    ) -> torch.Tensor:
        """decode：单行/序列，全批向量化（无 python 循环、无 host 同步，图捕获友好）。"""
        n = mixed_qkv.size(0)
        idx = slots.to(torch.long)  # 高级索引需 long（int32 契约 → 视图收窄转换）
        conv_w = self.conv1d.weight
        # ---- conv 单步：窗口 = [槽内 raw 末 K-1 输入, 新输入]，valid 卷积取末位
        #（= transformers causal_conv1d_update 的 seq_len=1 分支）----
        if getattr(self.backend, "supports_fused_gdn", False):
            conv_out = self.backend.gdn_conv(mixed_qkv, conv_w, self.conv_cache,
                                             slots, initial=has_initial)
        else:
            # 310P: 张量下标读/写（cache[idx]）在 aclnn 上走慢路径（实测写 2MB 约 605us
            # vs index_copy_ 51us；48KB conv 槽写 277us vs 切片写 15us），统一换
            # index_select / index_copy_。
            conv_state = torch.index_select(self.conv_cache, 0, idx)  # [n, conv_dim, K-1]
            conv_state = torch.where(has_initial[:, None, None], conv_state, torch.zeros_like(conv_state))
            window = torch.cat([conv_state, mixed_qkv.unsqueeze(-1)], dim=-1)  # [n, conv_dim, K]
            conv_out = self._act(self.backend.gdn_causal_conv1d(window, conv_w)[:, :, 0])
            self._write_decode_state(self.conv_cache, idx, window[:, :, 1:], host_slots)

        q, k, v = conv_out.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.view(n, self.num_k_heads, self.head_k_dim)
        k = k.view(n, self.num_k_heads, self.head_k_dim)
        v = v.view(n, self.num_v_heads, self.head_v_dim)
        if self.gqa_ratio > 1:
            q = q.repeat_interleave(self.gqa_ratio, dim=1)
            k = k.repeat_interleave(self.gqa_ratio, dim=1)

        g, beta = _gdn_gating(a, b, self.A_log, self._gdn_dt_bias,
                              neg_exp_a=self._gdn_neg_exp_a)  # [n, H]（g fp32）
        # q/k 逐头 L2 归一化（输入 dtype 内）→ fp32；q 另乘 1/sqrt(head_k)
        #（transformers torch_recurrent_gated_delta_rule L343-353 同序）
        q = _l2norm(q).float() * self.head_k_dim ** -0.5
        k = _l2norm(k).float()
        if getattr(self.backend, "supports_fused_gdn", False):
            return self.backend.gdn_recurrent(q, k, v, g, beta, self.ssm_cache,
                                              slots, initial=has_initial)
        beta = beta.float()
        # v 来自非连续 QKV 切片；float() 会保留跨步布局，逐行减法退化 StridedSlice。
        v = v.float().contiguous()
        # 状态读入 + 无初始态行清零（torch.where 无 host 同步，图安全；零张量
        # 预分配复用，省掉每层 zeros_like 的 2MB 物化写，位等）
        state = torch.index_select(self.ssm_cache, 0, idx)  # [n, H, K, V] fp32
        zero = getattr(self, "_gdn_zero_state", None)
        if zero is None or zero.device != state.device:
            zero = torch.zeros(1, self.num_v_heads, self.head_k_dim, self.head_v_dim,
                               dtype=torch.float32, device=state.device)
            self._gdn_zero_state = zero
        state = torch.where(has_initial.view(-1, 1, 1, 1), state, zero)
        # 单步递归（transformers torch_recurrent_gated_delta_rule 循环体 L364-375 逐行移植，
        # 全批向量化；q 已含 1/sqrt(K) 缩放）：
        #   S̃ = exp(g)·S；kv_mem = kᵀS̃；S = S̃ + k⊗(beta·(v − kv_mem))；o = Sᵀq
        state = state * g.exp().unsqueeze(-1).unsqueeze(-1)
        kv_mem = (state * k.unsqueeze(-1)).sum(dim=-2)
        delta = (v - kv_mem) * beta.unsqueeze(-1)
        # 就地 rank-1 更新（state 为本层新张量；与 out-of-place 位等，省一次分配）
        state = state.add_(k.unsqueeze(-1) * delta.unsqueeze(-2))
        out = (state * q.unsqueeze(-1)).sum(dim=-2)  # [n, H, V]
        self._write_decode_state(self.ssm_cache, idx, state, host_slots)
        return out.to(mixed_qkv.dtype)

    @staticmethod
    def _write_decode_state(cache, indices, states, host_slots):
        if host_slots is None:
            # 状态递推在 fp32 上做，而状态池按 config 的 mamba_ssm_dtype 分配（9B 是
            # fp16）。index_copy_ 要求 source 与目标同 dtype，直接传会让 310P 报
            # 161001「executor is nullptr」；显式转换与旧 setitem 的隐式转换同语义。
            cache.index_copy_(0, indices, states.to(dtype=cache.dtype, device=cache.device).contiguous())
            return
        # 窗口边界的 eager 单步已知主槽，直接切片写回可避开 NPU IndexCopy。
        for slot, state in zip(host_slots, states.unbind(0)):
            cache[slot].copy_(state)

    def _forward_rows(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        ctx,
    ) -> torch.Tensor:
        """DFlash verify 按固定段逐行推进，并保存每个 token 的终态。

        gdn_carry_slots 指请求主槽；gdn_row_bases 是独立验证行槽的静态基址。
        RecurrentStateRuntime 在验证后将接受行的终态复制回主槽。所有 carry 在
        写验证行之前先 gather，避免跨序列读写干扰。递归公式与单步 decode 相同，
        conv 状态保存未激活的历史窗口。

        段界与基址是 host 常量，Graph 内不调用 tolist；carry 槽号通过固定地址
        的设备缓冲传入。eager 与 Graph 使用相同的行递推实现。
        """
        if (getattr(self.backend, "supports_fused_gdn", False)
                and ctx.gdn_row_bases is not None):
            return self._forward_rows_fused(mixed_qkv, b, a, ctx)
        if ctx.gdn_row_bases is not None:
            seg = ctx.gdn_row_seg
            base_l = ctx.gdn_row_bases
            n_seqs = len(base_l)
            cu = [i * seg for i in range(n_seqs + 1)]
        else:
            cu = ctx.cu_seqlens_q.tolist()
            base_l = ctx.gdn_state_slots.tolist()
            n_seqs = len(cu) - 1
        core = torch.empty(
            mixed_qkv.size(0), self.num_v_heads, self.head_v_dim,
            dtype=mixed_qkv.dtype, device=mixed_qkv.device,
        )
        conv_w = self.conv1d.weight  # [conv_dim, 1, K]
        state_len = self.conv_kernel_size - 1
        # ---- 全批 carry 先 gather（关键次序①：写槽前完成全部读）----
        carry_idx = ctx.gdn_carry_slots.to(torch.long)  # int32 契约 → long 高级索引
        ssm_carry = torch.index_select(self.ssm_cache, 0, carry_idx)    # [n, H, K, V] fp32
        conv_carry = torch.index_select(self.conv_cache, 0, carry_idx)  # [n, conv_dim, K-1]
        for i in range(n_seqs):
            s0, s1 = cu[i], cu[i + 1]
            seg = s1 - s0
            # ---- conv：cat(carry raw 窗口, 段输入) 一次 valid 卷积 ----
            x_ext = torch.cat([conv_carry[i], mixed_qkv[s0:s1].transpose(0, 1)],
                              dim=-1).unsqueeze(0)  # [1, conv_dim, K-1+seg]
            conv_out = self.backend.gdn_causal_conv1d(x_ext, conv_w)
            conv_out = self._act(conv_out).squeeze(0).transpose(0, 1)  # [seg, conv_dim]
            # 每 token 的 conv 终态（raw 窗口右移，与 decode 同语义）批量写槽
            conv_states = torch.stack(
                [x_ext[0, :, j + 1:j + 1 + state_len] for j in range(seg)])
            self.conv_cache[base_l[i]:base_l[i] + seg] = conv_states.to(self.conv_cache.dtype)
            # ---- 拆 q/k/v 并按头展开（与 prefill 同构）----
            q, k, v = conv_out.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
            q = q.view(seg, self.num_k_heads, self.head_k_dim)
            k = k.view(seg, self.num_k_heads, self.head_k_dim)
            v = v.view(seg, self.num_v_heads, self.head_v_dim)
            # L2 归一化逐头独立，先在 key 头上算再展开 GQA，删去一半 head 上的归约与逐元素 kernel。
            q = _l2norm(q)
            k = _l2norm(k)
            if self.gqa_ratio > 1:
                q = q.unsqueeze(2).expand(
                    seg, self.num_k_heads, self.gqa_ratio, self.head_k_dim
                ).reshape(seg, self.num_v_heads, self.head_k_dim)
                k = k.unsqueeze(2).expand(
                    seg, self.num_k_heads, self.gqa_ratio, self.head_k_dim
                ).reshape(seg, self.num_v_heads, self.head_k_dim)
            g, beta = _gdn_gating(a[s0:s1], b[s0:s1], self.A_log, self._gdn_dt_bias,
                                  neg_exp_a=self._gdn_neg_exp_a)
            # ---- 逐行递归（单步公式 = _forward_decode 循环体，fp32）----
            q = q.float() * self.head_k_dim ** -0.5  # [seg, H, K]
            k = k.float()
            beta = beta.float()  # 循环内 beta[j] 直接与 fp32 delta 相乘，避免逐行 Cast
            v = v.float().contiguous()  # 去掉 QKV 跨步切片，避免逐行 Sub 走 StridedSlice
            # g 的 exp 整段一次（逐行 g[j].exp() 与 g.exp()[j] 位等，省 seg-1 次小算子）
            g_exp = g.exp()
            state = ssm_carry[i]  # [H, K, V] fp32（读槽①已 gather）
            outs = []
            for j in range(seg):
                sg = state * g_exp[j].unsqueeze(-1).unsqueeze(-1)
                kv_mem = (sg * k[j].unsqueeze(-1)).sum(dim=-2)
                delta = (v[j] - kv_mem) * beta[j].unsqueeze(-1)
                # 就地 rank-1 更新（sg 为本行新张量；与 out-of-place 位等，省一次分配）
                state = sg.add_(k[j].unsqueeze(-1) * delta.unsqueeze(-2))
                # 逐行直写验证槽：省掉 stack(seg×2MB) 与整段切片写的二次搬运
                self.ssm_cache[base_l[i] + j] = state
                outs.append((state * q[j].unsqueeze(-1)).sum(dim=-2))
                if self.ssm_cache.dtype != torch.float32:
                    # 单步 decode 每 token 都经状态池 dtype 舍入后再读回；
                    # fp16/bf16 状态池下 verify 逐行也必须保持同一舍入，避免 base↔spec 漂移。
                    state = state.to(self.ssm_cache.dtype)
            core[s0:s1] = torch.stack(outs).to(core.dtype)
        return core

    def _forward_rows_fused(self, mixed_qkv, b, a, ctx):
        """静态等长验证段：批量短卷积，递推融合且逐行落槽，无 host 同步。"""
        rows = ctx.gdn_row_seg
        batch = len(ctx.gdn_row_bases)
        base = ctx.gdn_row_bases[0]
        assert ctx.gdn_row_bases == tuple(base + i * rows for i in range(batch))
        conv_out = self.backend.gdn_conv(mixed_qkv, self.conv1d.weight, self.conv_cache,
                                         ctx.gdn_carry_slots, rows=rows, base=base)
        q, k, v = conv_out.split([self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(-1, self.num_k_heads, self.head_k_dim)
        k = k.reshape(-1, self.num_k_heads, self.head_k_dim)
        v = v.reshape(-1, self.num_v_heads, self.head_v_dim)
        if self.gqa_ratio > 1:
            q = q.repeat_interleave(self.gqa_ratio, dim=1)
            k = k.repeat_interleave(self.gqa_ratio, dim=1)
        g, beta = _gdn_gating(a, b, self.A_log, self._gdn_dt_bias,
                              neg_exp_a=self._gdn_neg_exp_a)
        q = _l2norm(q).float() * self.head_k_dim ** -0.5
        k = _l2norm(k).float()
        return self.backend.gdn_recurrent(q, k, v, g, beta, self.ssm_cache,
                                          ctx.gdn_carry_slots, rows=rows, base=base)


class Qwen3_5SparseMoeBlock(Qwen3MoeSparseMoeBlock):
    """复用三后端路由专家前向，再加入 Qwen3.5 的门控共享专家。"""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        # Qwen3.5 的 top-k 路由始终归一化，不继承 Qwen3 可关闭的配置语义。
        self.renormalize = True
        self.shared_expert = Qwen3MLP(config.hidden_size, config.shared_expert_intermediate_size, config.hidden_act)
        self.shared_expert_gate = ReplicatedLinear(config.hidden_size, 1, bias=False)

    def forward(self, hidden_states):
        routed = super().forward(hidden_states)
        return routed + self.shared_expert(hidden_states) * torch.sigmoid(self.shared_expert_gate(hidden_states))


class Qwen3_5DecoderLayer(nn.Module):

    def __init__(self, config, layer_type: str, layer_idx: int) -> None:
        super().__init__()
        self.layer_type = layer_type
        if layer_type == "linear_attention":
            self.linear_attn = Qwen3_5GatedDeltaNet(config)
        elif layer_type == "full_attention":
            self.self_attn = Qwen3_5Attention(config)
        else:
            raise ValueError(f"无效 layer_type: {layer_type}")
        # MLP 与 Qwen3 dense 同构（gate/up 6144 + silu），直接复用
        self.mlp = (Qwen3_5SparseMoeBlock(config, layer_idx) if getattr(config, "num_experts", 0) > 0
                    else Qwen3MLP(config.hidden_size, config.intermediate_size, config.hidden_act))
        self.input_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        if self.layer_type == "full_attention":
            hidden_states = self.self_attn(positions, hidden_states)
        else:
            hidden_states = self.linear_attn(hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class Qwen3_5Model(nn.Module):

    is_hybrid = True  # 混合架构契约（阶段 1b 引擎判定用）

    def __init__(self, config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [Qwen3_5DecoderLayer(config, layer_type, idx) for idx, layer_type in enumerate(config.layer_types)]
        )
        self.norm = GemmaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        # EAGLE/DFlash aux 隐层捕获索引：语义 = 捕获指定 0-based 层的【输出】隐状态
        # （区别于 qwen3.py 的层输入口径），由引擎在启用 spec 时设置；
        # 空元组 = 普通路径，forward 返回单个 hidden。
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        # ---- 混合架构契约（阶段 1b 引擎接线用）----
        # 全注意力层的全局层号 / 数量（KV 池按此分配与 wiring，修复模块序号错位）
        self.attention_layer_ids = tuple(
            i for i, lt in enumerate(config.layer_types) if lt == "full_attention"
        )
        self.num_attention_layers = len(self.attention_layer_ids)
        # GDN 层全局层号 + 按序模块引用（引擎按 GDN 层序注入 conv/ssm 状态池切片）
        self.linear_attn_layer_indices = tuple(
            i for i, lt in enumerate(config.layer_types) if lt == "linear_attention"
        )
        self.gdn_layers = [self.layers[i].linear_attn for i in self.linear_attn_layer_indices]

    def get_gdn_state_spec(self) -> dict:
        """GDN 状态池规格（形状从 text_config 计算，不硬编码；每槽）。

        conv 状态 [conv_dim, kernel-1]（vllm causal_conv1d 的 raw 窗口约定），
        ssm 状态 [v_heads, head_k, head_v]（transformers 递归状态 [B, H, K, V]）；
        conv 用模型 dtype，ssm 用 config mamba_ssm_dtype（Qwen3.5-2B = float32）。
        """
        cfg = self.config
        if self.gdn_layers:
            # TP 下各 rank 的状态池只保存本 rank 的头分片，形状必须取自
            # 实际层模块（本地分片后），不能直接用完整 checkpoint 配置。
            layer = self.gdn_layers[0]
            conv_dim = layer.conv_dim
            num_v_heads = layer.num_v_heads
            head_k_dim = layer.head_k_dim
            head_v_dim = layer.head_v_dim
        else:
            conv_dim = (
                2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
                + cfg.linear_num_value_heads * cfg.linear_value_head_dim
            )
            num_v_heads = cfg.linear_num_value_heads
            head_k_dim = cfg.linear_key_head_dim
            head_v_dim = cfg.linear_value_head_dim
        ssm_dtype_name = getattr(cfg, "mamba_ssm_dtype", "float32")
        return {
            "conv_shape": (conv_dim, cfg.linear_conv_kernel_dim - 1),
            "ssm_shape": (num_v_heads, head_k_dim, head_v_dim),
            "conv_dtype": self.embed_tokens.weight.dtype,
            "ssm_dtype": {
                "float32": torch.float32,
                "float16": torch.float16,
                "bfloat16": torch.bfloat16,
            }.get(ssm_dtype_name, torch.float32),
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        global _GDN_PROF_ACTIVE
        capture = bool(self.aux_hidden_state_layers)
        aux_states = {} if capture else None
        prof = (_GDN_PROF and bool(get_context().is_prefill)
                and (not _GDN_PROF_MAX_TOKENS
                     or int(input_ids.numel()) <= _GDN_PROF_MAX_TOKENS))
        _GDN_PROF_ACTIVE = prof
        if prof:
            _GDN_PROF_STATS.clear()
            t_prof = _gdn_prof_begin()
        hidden_states = self.embed_tokens(input_ids)
        if prof:
            t_prof = _gdn_prof_end("model_embed", t_prof)
        residual = None
        for idx, layer in enumerate(self.layers):
            t_layer = _gdn_prof_begin() if prof else 0.0
            hidden_states, residual = layer(positions, hidden_states, residual)
            if prof:
                t_prof = _gdn_prof_end("layer_" + layer.layer_type, t_layer)
            # 层输出口径（区别于 qwen3.py 的层输入口径）：记录该层完整输出（含残差），
            # 对齐 vllm EagleModelMixin._maybe_add_hidden_state = hidden_states + residual
            #（models/interfaces.py L1349-1359）。
            if capture and idx in self.aux_hidden_state_layers:
                aux_states[idx] = hidden_states if residual is None else hidden_states + residual
        if prof:
            t_prof = _gdn_prof_begin()
        hidden_states, _ = self.norm(hidden_states, residual)
        if capture:
            # 按 draft/配置声明的顺序拼接，不把任意显式层列表擅自排序。
            ret = hidden_states, torch.cat([aux_states[idx] for idx in self.aux_hidden_state_layers], dim=-1)
        else:
            ret = hidden_states
        if prof:
            _gdn_prof_end("model_final_norm", t_prof)
            summary = " ".join(f"{k}={v[1] / max(v[0], 1):.2f}ms" for k, v in _GDN_PROF_STATS.items())
            print(f"[gdn_prof] {summary}", flush=True)
        return ret


class Qwen3_5ForCausalLM(nn.Module):

    is_hybrid = True
    packed_modules_mapping = PACKED_MODULES_MAPPING
    _EXPERT_FIELDS = Qwen3MoeForCausalLM._EXPERT_FIELDS

    def __init__(self, hf_config) -> None:
        super().__init__()
        # 多模态壳（Qwen3_5ForConditionalGeneration）取 text_config；纯 text config 原样
        config = getattr(hf_config, "text_config", hf_config)
        self.config = config
        self.model = Qwen3_5Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.model(input_ids, positions)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def _weight_shards(self):
        """列出必须装载的参数分片，防止缺失专家或 packed 分片留下未初始化内存。"""
        expected = {name: {None} for name, _ in self.named_parameters()}
        if self.config.tie_word_embeddings:
            expected.pop("lm_head.weight", None)
        for name, module in self.named_modules():
            if isinstance(module, QKVParallelLinear):
                shards = {"q", "k", "v"}
            elif isinstance(module, MergedColumnParallelLinear):
                shards = set(range(len(module.output_sizes)))
            else:
                shards = None
            if shards is not None:
                for field in ("weight", "bias"):
                    key = name + "." + field
                    if key in expected:
                        expected[key] = shards.copy()
            if getattr(module, "is_moe_experts", False):
                expected[name + ".w13_weight"] = {
                    (i, proj) for i in range(module.num_experts) for proj in ("gate_proj", "up_proj")}
                expected[name + ".w2_weight"] = {(i, "down_proj") for i in range(module.num_experts)}
        return expected

    def load_weights(self, weights) -> None:
        """vllm 式权重装载（阶段 1b 由引擎对本类调用，替代 utils.loader.load_model，
        原因见模块 docstring）。weights: Iterable[(name, tensor)]。

        映射逻辑（对齐 vllm Qwen3_5Model.hf_to_vllm_mapper + Qwen3_5ForCausalLMBase
        .packed_modules_mapping 的最小子集）：
        - 跳过 mtp.* / model.visual.*；仅绑词嵌入时跳过独立 lm_head；
        - 剥离 model.language_model. 前缀 → 本模型 model.* 参数路径；
        - q/k/v → qkv_proj 分片、gate/up → gate_up_proj 分片、in_proj_z → in_proj_qkvz
          第 4 分片、in_proj_b/a → in_proj_ba 第 1/2 分片；
        - in_proj_qkv 单张量 [q|k|v] 拆三份装 in_proj_qkvz 前 3 分片；
        - conv1d（检查点 [dim,1,K] 3D / 兼容 [dim,K] 2D）→ narrow 成 [dim_local,1,K]；
          A_log/dt_bias 逐头 narrow。
        """
        key_dim = self.config.linear_num_key_heads * self.config.linear_key_head_dim
        value_dim = self.config.linear_num_value_heads * self.config.linear_value_head_dim
        tp_rank = self.model.embed_tokens.tp_rank
        missing = self._weight_shards()

        def record(key, shard=None):
            if key in missing:
                missing[key].discard(shard)

        for name, loaded_weight in weights:
            if name.startswith(_SKIP_PREFIXES):
                continue
            if name.startswith(_TEXT_PREFIX):
                name = name[len(_TEXT_PREFIX):]
            elif name.startswith("language_model."):
                name = name[len("language_model."):]
            elif name.startswith("model."):
                name = name[len("model."):]
            if name.startswith("lm_head."):
                if not self.config.tie_word_embeddings:
                    param = self.get_parameter(name)
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    loader(param, loaded_weight)
                    record(name)
                continue
            if ".mlp.experts." in name:
                if not name.endswith((".weight", ".weight_scale", ".weight_offset")):
                    name += ".weight"
                Qwen3MoeForCausalLM._load_expert_weight(self, "model." + name, loaded_weight)
                prefix, suffix = name.split(".experts.", 1)
                parts = suffix.split(".")
                proj = parts[-2]
                key = "model." + prefix + ".experts." + (
                    "w2_weight" if proj == "down_proj" else "w13_weight")
                if parts[0].isdigit():
                    record(key, (int(parts[0]), proj))
                else:
                    missing[key].clear()
                continue
            # ---- GDN 特例（packed_modules_mapping 一格一 shard 表达不了的三类）----
            if name.endswith("linear_attn.in_proj_qkv.weight"):
                # 检查点单张量 [q|k|v]（key_dim*2+value_dim 行）→ qkvz 分片 0/1/2
                param = self.get_parameter("model." + name.replace("in_proj_qkv", "in_proj_qkvz"))
                offset = 0
                for shard_id, size in enumerate((key_dim, key_dim, value_dim)):
                    param.weight_loader(param, loaded_weight[offset:offset + size], shard_id)
                    record("model." + name.replace("in_proj_qkv", "in_proj_qkvz"), shard_id)
                    offset += size
                continue
            if name.endswith("linear_attn.conv1d.weight"):
                param = self.get_parameter("model." + name)
                param.weight_loader(param, loaded_weight)
                record("model." + name)
                continue
            if name.endswith("linear_attn.A_log") or name.endswith("linear_attn.dt_bias"):
                param = self.get_parameter("model." + name)
                shard = param.data.size(0)
                param.data.copy_(loaded_weight.narrow(0, tp_rank * shard, shard))
                record("model." + name)
                continue
            # ---- 常规：packed 映射或默认装载（与 utils.loader.load_model 同构）----
            for ckpt_sub, (param_sub, shard_id) in PACKED_MODULES_MAPPING.items():
                if ckpt_sub in name:
                    param = self.get_parameter("model." + name.replace(ckpt_sub, param_sub))
                    param.weight_loader(param, loaded_weight, shard_id)
                    record("model." + name.replace(ckpt_sub, param_sub), shard_id)
                    break
            else:
                param = self.get_parameter("model." + name)
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
                record("model." + name)
        absent = {name: len(shards) for name, shards in missing.items() if shards}
        if absent:
            raise ValueError(f"Qwen3.5 检查点缺少参数/分片（每项为缺失数）: {absent}")
