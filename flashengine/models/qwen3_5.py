'Qwen3.5 dense/MoE 文本模型：Gated DeltaNet + 门控全注意力。'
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
from flashengine.layers import gdn_ops as _gdn_ops
from flashengine.layers.gdn_ops import (
    _GDN_PROF,
    _GDN_PROF_MAX_TOKENS,
    _gdn_expand_gqa,
    _gdn_gating,
    _gdn_norm_qk,
    _gdn_prof_begin,
    _gdn_prof_end,
    _gdn_recurrent_step,
    _gdn_split_heads,
    chunk_gated_delta_rule,
)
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
_TEXT_PREFIX = "model.language_model."




class Qwen3_5Attention(nn.Module):
    '门控全注意力（full_attention 层）。'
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
        # 兼容旧式顶层字段；mrope_section / mrope_interleaved 仅多模态有效（text-only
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
        # 本层有逐头 gate 必须显式归形）。
        o = o.view(-1, self.num_heads, self.head_dim)
        o = o * torch.sigmoid(gate)
        return self.o_proj(o.flatten(1, -1))


class Qwen3_5GatedDeltaNet(nn.Module):
    'Gated DeltaNet 线性注意力（linear_attention 层，纯 torch 实现）。'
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
        self.gqa_ratio = self.total_num_v_heads // self.total_num_k_heads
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
        # 310P 注意：nn.Conv1d 默认 reset_parameters（kaiming uniform）会以
        # StatelessRandomUniformV2 走 AICPU，在 310P 旧驱动上直接报错（aicpu exception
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
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads, dtype=torch.float32))
        self.A_log = nn.Parameter(torch.empty(self.num_v_heads, dtype=torch.float32))
        self.dt_bias.weight_loader = self._head_param_weight_loader
        self.A_log.weight_loader = self._head_param_weight_loader
        output_gate_type = getattr(config, "output_gate_type", "silu")
        if output_gate_type == "swish":
            output_gate_type = "silu"  # vllm L453-454 同款别名归一
        self.norm = RMSNormGated(self.head_v_dim, eps=self.rms_norm_eps, activation=output_gate_type)
        self.out_proj = RowParallelLinear(
            self.total_num_v_heads * self.head_v_dim, self.hidden_size, bias=False)
        self.backend = get_backend()
        self.conv_cache = torch.tensor([])
        self.ssm_cache = torch.tensor([])
    def _conv_weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor) -> None:
        # 兼容 2D [conv_dim_full, K]（vllm 检查点口径）——统一到 3D 后按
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
        shard = param.data.size(0)
        param.data.copy_(loaded_weight.narrow(0, self.tp_rank * shard, shard))
    def _act(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)
    # prefill 逐序列执行；decode 与 verify 行段在设备图中保持静态形状。
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        ctx = get_context()
        prof = _gdn_ops._GDN_PROF_ACTIVE and ctx.is_prefill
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
        qkvz = self.in_proj_qkvz(hidden_states)
        ba = self.in_proj_ba(hidden_states)
        qkv_size = self.key_dim * 2 + self.value_dim
        mixed_qkv, z = qkvz.split([qkv_size, self.value_dim], dim=-1)
        z = z.view(-1, self.num_v_heads, self.head_v_dim)
        b, a = ba.chunk(2, dim=-1)  # [n, H]，检查点顺序 [b, a]
        if prof:
            t_prof = _gdn_prof_end("gdn_proj", t_prof)
        if ctx.gdn_state_mode == "row":
            # DFlash verify 逐行落槽（阶段2）：slots=写基址、carry_slots=行 0 读槽
            # （has_initial 不消费，见 _forward_rows docstring）。图捕获静态模式
            # （省 tolist host 同步——捕获期禁止 D2H），此时不要求 gdn_state_slots。
            assert ctx.gdn_carry_slots is not None and (
                ctx.gdn_state_slots is not None or ctx.gdn_row_bases is not None), (
                "'row' 模式需注入 context.gdn_carry_slots（行 0 读槽）与 "
                "context.gdn_state_slots（eager 写基址）或 gdn_row_bases（图捕获 "
                "host 静态写基址）之一")
            core = self._forward_rows(mixed_qkv, b, a, ctx)
        else:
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
            t_prof = _gdn_prof_begin() if _gdn_ops._GDN_PROF_ACTIVE else 0.0
            x_i = mixed_qkv[s0:s1].transpose(0, 1).unsqueeze(0)  # [1, conv_dim, L]
            slot = slots_l[i]
            slot_range = slice(slot, slot + 1)
            if init_l[i]:
                x_ext = torch.cat([self.conv_cache[slot_range], x_i], dim=-1)
            else:
                x_ext = F.pad(x_i, (state_len, 0))
            conv_out = self.backend.gdn_causal_conv1d(x_ext, conv_w)[:, :, :seq_len]
            conv_out = self._act(conv_out)
            self.conv_cache[slot_range].copy_(
                x_ext[:, :, -state_len:].to(self.conv_cache.dtype))
            if _gdn_ops._GDN_PROF_ACTIVE:
                t_prof = _gdn_prof_end("gdn_conv", t_prof)
            qkv_i = conv_out.squeeze(0).transpose(0, 1)  # [L, conv_dim]
            q, k, v = _gdn_split_heads(
                qkv_i, self.num_k_heads, self.num_v_heads,
                self.head_k_dim, self.head_v_dim)
            q, k = _gdn_expand_gqa(q, k, self.gqa_ratio)
            g, beta = _gdn_gating(a[s0:s1], b[s0:s1], self.A_log, self._gdn_dt_bias,
                                  neg_exp_a=self._gdn_neg_exp_a)
            if _gdn_ops._GDN_PROF_ACTIVE:
                t_prof = _gdn_prof_end("gdn_split_gating", t_prof)
            fused = getattr(self.backend, "supports_fused_gdn_prefill", False)
            if fused:
                q, k = _gdn_norm_qk(q, k, self.head_k_dim ** -0.5)
                q = q.contiguous()
                k = k.contiguous()
            checkpoints = (ctx.gdn_prefix_checkpoints[i]
                           if ctx.gdn_prefix_checkpoints is not None else ())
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
            if _gdn_ops._GDN_PROF_ACTIVE:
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
        idx = slots.to(torch.long)  # 高级索引需 long（int32 契约 → 视图收窄转换）
        conv_w = self.conv1d.weight
        if getattr(self.backend, "supports_fused_gdn", False):
            conv_out = self.backend.gdn_conv(mixed_qkv, conv_w, self.conv_cache,
                                             slots, initial=has_initial)
        else:
            # 310P: 张量下标读/写（cache[idx]）在 aclnn 上走慢路径（实测写 2MB 约 605us
            conv_state = torch.index_select(self.conv_cache, 0, idx)  # [n, conv_dim, K-1]
            conv_state = torch.where(has_initial[:, None, None], conv_state, torch.zeros_like(conv_state))
            window = torch.cat([conv_state, mixed_qkv.unsqueeze(-1)], dim=-1)  # [n, conv_dim, K]
            conv_out = self._act(self.backend.gdn_causal_conv1d(window, conv_w)[:, :, 0])
            self._write_decode_state(self.conv_cache, idx, window[:, :, 1:], host_slots)
        q, k, v = _gdn_split_heads(
            conv_out, self.num_k_heads, self.num_v_heads,
            self.head_k_dim, self.head_v_dim)
        q, k = _gdn_expand_gqa(q, k, self.gqa_ratio)
        g, beta = _gdn_gating(a, b, self.A_log, self._gdn_dt_bias,
                              neg_exp_a=self._gdn_neg_exp_a)  # [n, H]（g fp32）
        q, k = _gdn_norm_qk(q, k, self.head_k_dim ** -0.5)
        if getattr(self.backend, "supports_fused_gdn", False):
            return self.backend.gdn_recurrent(q, k, v, g, beta, self.ssm_cache,
                                              slots, initial=has_initial)
        beta = beta.float()
        # v 来自非连续 QKV 切片；float() 会保留跨步布局，逐行减法退化 StridedSlice。
        v = v.float().contiguous()
        # 状态读入 + 无初始态行清零（torch.where 无 host 同步，图安全；零张量
        state = torch.index_select(self.ssm_cache, 0, idx)  # [n, H, K, V] fp32
        zero = getattr(self, "_gdn_zero_state", None)
        if zero is None or zero.device != state.device:
            zero = torch.zeros(1, self.num_v_heads, self.head_k_dim, self.head_v_dim,
                               dtype=torch.float32, device=state.device)
            self._gdn_zero_state = zero
        state = torch.where(has_initial.view(-1, 1, 1, 1), state, zero)
        # 全批向量化；q 已含 1/sqrt(K) 缩放）：
        state, out = _gdn_recurrent_step(state, q, k, v, g.exp(), beta)
        self._write_decode_state(self.ssm_cache, idx, state, host_slots)
        return out.to(mixed_qkv.dtype)
    @staticmethod
    def _write_decode_state(cache, indices, states, host_slots):
        if host_slots is None:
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
        'DFlash verify 按固定段逐行推进，并保存每个 token 的终态。'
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
        carry_idx = ctx.gdn_carry_slots.to(torch.long)  # int32 契约 → long 高级索引
        ssm_carry = torch.index_select(self.ssm_cache, 0, carry_idx)    # [n, H, K, V] fp32
        conv_carry = torch.index_select(self.conv_cache, 0, carry_idx)  # [n, conv_dim, K-1]
        for i in range(n_seqs):
            s0, s1 = cu[i], cu[i + 1]
            seg = s1 - s0
            x_ext = torch.cat([conv_carry[i], mixed_qkv[s0:s1].transpose(0, 1)],
                              dim=-1).unsqueeze(0)  # [1, conv_dim, K-1+seg]
            conv_out = self.backend.gdn_causal_conv1d(x_ext, conv_w)
            conv_out = self._act(conv_out).squeeze(0).transpose(0, 1)  # [seg, conv_dim]
            conv_states = torch.stack(
                [x_ext[0, :, j + 1:j + 1 + state_len] for j in range(seg)])
            self.conv_cache[base_l[i]:base_l[i] + seg] = conv_states.to(self.conv_cache.dtype)
            q, k, v = _gdn_split_heads(
                conv_out, self.num_k_heads, self.num_v_heads,
                self.head_k_dim, self.head_v_dim)
            q, k = _gdn_norm_qk(q, k, self.head_k_dim ** -0.5)
            if self.gqa_ratio > 1:
                q = q.unsqueeze(2).expand(
                    seg, self.num_k_heads, self.gqa_ratio, self.head_k_dim
                ).reshape(seg, self.num_v_heads, self.head_k_dim)
                k = k.unsqueeze(2).expand(
                    seg, self.num_k_heads, self.gqa_ratio, self.head_k_dim
                ).reshape(seg, self.num_v_heads, self.head_k_dim)
            g, beta = _gdn_gating(a[s0:s1], b[s0:s1], self.A_log, self._gdn_dt_bias,
                                  neg_exp_a=self._gdn_neg_exp_a)
            beta = beta.float()  # 循环内 beta[j] 直接与 fp32 delta 相乘，避免逐行 Cast
            v = v.float().contiguous()  # 去掉 QKV 跨步切片，避免逐行 Sub 走 StridedSlice
            g_exp = g.exp()
            state = ssm_carry[i]  # [H, K, V] fp32（读槽①已 gather）
            outs = []
            for j in range(seg):
                state, out = _gdn_recurrent_step(
                    state, q[j], k[j], v[j], g_exp[j], beta[j])
                self.ssm_cache[base_l[i] + j] = state
                outs.append(out)
                if self.ssm_cache.dtype != torch.float32:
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
        q, k, v = _gdn_split_heads(
            conv_out, self.num_k_heads, self.num_v_heads,
            self.head_k_dim, self.head_v_dim)
        q, k = _gdn_expand_gqa(q, k, self.gqa_ratio)
        g, beta = _gdn_gating(a, b, self.A_log, self._gdn_dt_bias,
                              neg_exp_a=self._gdn_neg_exp_a)
        q, k = _gdn_norm_qk(q, k, self.head_k_dim ** -0.5)
        return self.backend.gdn_recurrent(q, k, v, g, beta, self.ssm_cache,
                                          ctx.gdn_carry_slots, rows=rows, base=base)


class Qwen3_5SparseMoeBlock(Qwen3MoeSparseMoeBlock):
    """复用三后端路由专家前向，再加入 Qwen3.5 的门控共享专家。"""
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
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
        self.aux_hidden_state_layers: tuple[int, ...] = ()
        # 全注意力层的全局层号 / 数量（KV 池按此分配与 wiring，修复模块序号错位）
        self.attention_layer_ids = tuple(
            i for i, lt in enumerate(config.layer_types) if lt == "full_attention"
        )
        self.num_attention_layers = len(self.attention_layer_ids)
        self.linear_attn_layer_indices = tuple(
            i for i, lt in enumerate(config.layer_types) if lt == "linear_attention"
        )
        self.gdn_layers = [self.layers[i].linear_attn for i in self.linear_attn_layer_indices]
    def get_gdn_state_spec(self) -> dict:
        'GDN 状态池规格（形状从 text_config 计算，不硬编码；每槽）。'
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
        capture = bool(self.aux_hidden_state_layers)
        aux_states = {} if capture else None
        prof = (_GDN_PROF and bool(get_context().is_prefill)
                and (not _GDN_PROF_MAX_TOKENS
                     or int(input_ids.numel()) <= _GDN_PROF_MAX_TOKENS))
        _gdn_ops._GDN_PROF_ACTIVE = prof
        if prof:
            _gdn_ops._GDN_PROF_STATS.clear()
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
            if capture and idx in self.aux_hidden_state_layers:
                aux_states[idx] = hidden_states if residual is None else hidden_states + residual
        if prof:
            t_prof = _gdn_prof_begin()
        hidden_states, _ = self.norm(hidden_states, residual)
        if capture:
            ret = hidden_states, torch.cat([aux_states[idx] for idx in self.aux_hidden_state_layers], dim=-1)
        else:
            ret = hidden_states
        if prof:
            _gdn_prof_end("model_final_norm", t_prof)
            summary = " ".join(f"{k}={v[1] / max(v[0], 1):.2f}ms" for k, v in _gdn_ops._GDN_PROF_STATS.items())
            print(f"[gdn_prof] {summary}", flush=True)
        return ret


class Qwen3_5ForCausalLM(nn.Module):
    is_hybrid = True
    packed_modules_mapping = PACKED_MODULES_MAPPING
    _EXPERT_FIELDS = Qwen3MoeForCausalLM._EXPERT_FIELDS
    def __init__(self, hf_config) -> None:
        super().__init__()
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
        'vllm 式权重装载（阶段 1b 由引擎对本类调用，替代 utils.loader.load_model，'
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
            if name.endswith("linear_attn.in_proj_qkv.weight"):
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
