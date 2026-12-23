"""Ascend 310P MoE 算子：路由、分组矩阵乘与专家权重后处理。"""

import torch

from flashengine.backends.ascend310p.common import (
    _acl_format_nd, _acl_format_nz, _torch_npu,
)


class Ascend310PMoEMixin:
    _MOE_GATING_MAX_TOKENS = 1024

    def _require_moe_ops(self):
        if getattr(self, "_moe_ops_ok", False):
            return
        tn = _torch_npu()
        required = (
            "npu_moe_gating_top_k_softmax",
            "npu_moe_init_routing_v2",
            "npu_grouped_matmul",
            "npu_moe_token_unpermute",
        )
        missing = [op for op in required if not hasattr(tn, op)]
        if missing:
            raise RuntimeError(
                "ascend310p MoE requires torch_npu ops: " + ", ".join(missing)
                + " (upgrade torch_npu/CANN)."
            )
        self._moe_ops_ok = True
    def moe_router(self, router_logits, top_k: int, renormalize: bool):
        self._require_moe_ops()
        tn = _torch_npu()
        # npu_moe_gating_top_k_softmax 仅支持 fp16 + ND（gate 输出可能是 NZ）。
        logits = router_logits.to(torch.float16).contiguous()
        if logits.shape[0] > self._MOE_GATING_MAX_TOKENS:
            chunks = logits.split(self._MOE_GATING_MAX_TOKENS, dim=0)
            results = [tn.npu_moe_gating_top_k_softmax(c, k=top_k) for c in chunks]
            topk_weights = torch.cat([r[0] for r in results], dim=0)
            topk_ids = torch.cat([r[1] for r in results], dim=0)
        else:
            topk_weights, topk_ids, _ = tn.npu_moe_gating_top_k_softmax(logits, k=top_k)
        if renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        return topk_weights.to(router_logits.dtype), topk_ids.to(torch.int32)
    def fused_moe(self, hidden_states, w13_weight, w2_weight, topk_weights, topk_ids,
                  w13_scale=None, w2_scale=None):
        self._require_moe_ops()
        if w13_scale is not None:
            return self._fused_moe_w8a8(
                hidden_states, w13_weight, w2_weight, topk_weights, topk_ids,
                w13_scale, w2_scale,
            )
        tn = _torch_npu()
        hidden_states = hidden_states.contiguous()
        num_tokens = hidden_states.shape[0]
        num_experts = w13_weight.shape[0]
        top_k = topk_ids.shape[-1]
        topk_weights = topk_weights.to(hidden_states.dtype)
        topk_ids = topk_ids.to(torch.int32)
        # 专家权重已在 optimize_moe_weights 里预转置为 [E, H, N] + NZ，故 gmm 不再转置。
        sorted_hs, expanded_row_idx, expert_tokens, _ = tn.npu_moe_init_routing_v2(
            hidden_states,
            topk_ids,
            active_num=num_tokens * top_k,
            expert_num=num_experts,
            drop_pad_mode=0,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
            row_idx_type=0,
        )
        group_list = expert_tokens.to(torch.int64)
        gate_up = tn.npu_grouped_matmul(
            x=[sorted_hs], weight=[w13_weight], split_item=2,
            group_list_type=0, group_type=0, group_list=group_list)[0]
        gate_up = tn.npu_swiglu(gate_up)
        projected = tn.npu_grouped_matmul(
            x=[gate_up], weight=[w2_weight], split_item=2,
            group_list_type=0, group_type=0, group_list=group_list)[0]
        return tn.npu_moe_token_unpermute(
            permuted_tokens=projected,
            sorted_indices=expanded_row_idx.abs(),
            probs=topk_weights,
        )
    def _fused_moe_w8a8(self, hidden_states, w13_weight, w2_weight,
                        topk_weights, topk_ids, w13_scale, w2_scale):
        """W8A8_DYNAMIC 专家前向：量化 grouped matmul + dequant（pertoken 激活量化）。"""
        tn = _torch_npu()
        if not hasattr(tn, "npu_quant_grouped_matmul_dequant"):
            raise RuntimeError(
                "W8A8 MoE requires torch_npu.npu_quant_grouped_matmul_dequant "
                "(upgrade torch_npu/CANN)."
            )
        hidden_states = hidden_states.contiguous()
        num_tokens = hidden_states.shape[0]
        num_experts = w13_weight.shape[0]
        top_k = topk_ids.shape[-1]
        topk_weights = topk_weights.to(hidden_states.dtype)
        topk_ids = topk_ids.to(torch.int32)
        sorted_hs, expanded_row_idx, expert_tokens, _ = tn.npu_moe_init_routing_v2(
            hidden_states,
            topk_ids,
            active_num=num_tokens * top_k,
            expert_num=num_experts,
            drop_pad_mode=0,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
            row_idx_type=0,
        )
        # init_routing / swiglu 可能输出 FRACTAL_NZ 内部格式；分组量化矩阵乘
        # （内部 lower 到 QuantBatchMatmulV3）要求激活为 ND——否则 token 数 >1
        # 时 tiling 直接 aicore 异常（507015）。已是 ND 时为元数据操作。
        sorted_hs = tn.npu_format_cast(sorted_hs, _acl_format_nd())
        group_list = expert_tokens.to(torch.int64)
        gate_up = tn.npu_quant_grouped_matmul_dequant(
            x=sorted_hs, quantized_weight=w13_weight, weight_scale=w13_scale,
            group_list=group_list, quant_mode="pertoken")
        gate_up = tn.npu_swiglu(gate_up)
        gate_up = tn.npu_format_cast(gate_up, _acl_format_nd())
        projected = tn.npu_quant_grouped_matmul_dequant(
            x=gate_up, quantized_weight=w2_weight, weight_scale=w2_scale,
            group_list=group_list, quant_mode="pertoken")
        return tn.npu_moe_token_unpermute(
            permuted_tokens=projected,
            sorted_indices=expanded_row_idx.abs(),
            probs=topk_weights,
        )
    def optimize_moe_weights(self, model) -> int:
        """专家权重的 310P 后处理：fp16 = transpose+NZ；W8A8 = NZ 权重 + 尺度展平。"""
        tn = _torch_npu()
        acl_format = _acl_format_nz()
        converted = 0
        for module in model.modules():
            if not getattr(module, "is_moe_experts", False):
                continue
            if getattr(module, "quantized", False):
                module.w13_weight.data = tn.npu_format_cast(module.w13_weight.data, acl_format)
                module.w2_weight.data = tn.npu_format_cast(module.w2_weight.data, acl_format)
                module.w13_weight_scale.data = module.w13_weight_scale.data.reshape(
                    module.w13_weight_scale.shape[0], -1)
                module.w2_weight_scale.data = module.w2_weight_scale.data.reshape(
                    module.w2_weight_scale.shape[0], -1)
                module.w13_weight_offset.data = module.w13_weight_offset.data.reshape(
                    module.w13_weight_offset.shape[0], -1)
                module.w2_weight_offset.data = module.w2_weight_offset.data.reshape(
                    module.w2_weight_offset.shape[0], -1)
            else:
                w13 = module.w13_weight.data.transpose(1, 2).contiguous()
                module.w13_weight.data = tn.npu_format_cast(w13, acl_format)
                w2 = module.w2_weight.data.transpose(1, 2).contiguous()
                module.w2_weight.data = tn.npu_format_cast(w2, acl_format)
            converted += 2
        return converted
