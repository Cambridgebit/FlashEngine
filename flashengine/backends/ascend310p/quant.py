"""Ascend 310P 权重布局与 W8A8 量化线性算子。"""

import torch

from flashengine.backends.ascend310p.common import (
    _acl_format_nd, _acl_format_nz, _torch_npu,
)

_LINEAR_ROLE_BY_SUFFIX = {
    "qkv_proj": "qkv",
    "o_proj": "o",
    "down_proj": "down",
    "gate_up_proj": "gate_up",
}


class Ascend310PQuantMixin:

    def optimize_model_weights(self, model, decode_roles: bool = False) -> int:
        from flashengine.layers.embed_head import ParallelLMHead
        from flashengine.layers.linear import LinearBase

        tn = _torch_npu()
        acl_format = _acl_format_nz()
        converted = 0
        for name, module in model.named_modules():
            if isinstance(module, ParallelLMHead):
                weight = module.weight.detach()
                if weight.ndim >= 2 and min(weight.shape[-2:]) > 1:
                    module.weight_nz = tn.npu_format_cast(weight, acl_format)
                    converted += 1
                continue
            scheme = getattr(module, "quant_scheme_name", None)
            if scheme is not None:
                # W8A8 量化线性：int8 权重转置 + NZ、尺度展开、激活尺度预计算。
                self.prepare_quant_linear(module, scheme)
                converted += 1
                continue
            if isinstance(module, LinearBase):
                # 按模块名后缀打用途标签，供 linear_for_role 的 selective 分派；
                # 未开 decode_roles 时统一 generic（= 落后端默认路径）。
                module.linear_role = (
                    _LINEAR_ROLE_BY_SUFFIX.get(name.rsplit(".", 1)[-1], "generic")
                    if decode_roles else "generic"
                )
                weight = module.weight.data
                if (weight.dtype != torch.float32 and weight.ndim >= 2
                        and min(weight.shape[-2:]) > 1):
                    module.weight.data = tn.npu_format_cast(weight, acl_format)
                    converted += 1
        return converted
    def optimize_block_draft_weights(self, draft_model, target_lm_head) -> int:
        tn = _torch_npu()
        acl_format = _acl_format_nz()
        converted = 0
        fused = getattr(draft_model, "_fused_kv_weight", None)
        if fused is not None and fused.ndim == 2:
            draft_model._fused_kv_weight = tn.npu_format_cast(fused, acl_format)
            converted += 1
        markov = getattr(draft_model, "markov_head", None)
        if markov is not None:
            markov.markov_w2.weight_nz = tn.npu_format_cast(
                markov.markov_w2.weight, acl_format)
            converted += 1
        lm_weight = getattr(target_lm_head, "weight_nz", None)
        if draft_model.lm_head_weight is not target_lm_head.weight:
            draft_model.lm_head_weight_nz = tn.npu_format_cast(
                draft_model.lm_head_weight, acl_format)
            converted += 1
        elif lm_weight is not None:
            draft_model.lm_head_weight_nz = lm_weight
        return converted
    def prepare_quant_linear(self, module, scheme: str) -> None:
        tn = _torch_npu()
        acl_format = _acl_format_nz()
        if scheme == "W8A8":
            expanding = module.weight.data.shape[1]
            module.aclnn_input_scale = module.input_scale.data.repeat(expanding)
            module.aclnn_input_scale_reciprocal = 1.0 / module.aclnn_input_scale
            module.aclnn_input_offset = module.input_offset.data.repeat(expanding).to(
                module.aclnn_input_scale.dtype)
            module.weight.data = tn.npu_format_cast(
                module.weight.data, acl_format).transpose(0, 1)
            module.weight_scale.data = module.weight_scale.data.flatten()
            module.weight_offset.data = module.weight_offset.data.flatten()
            # npu_quant_matmul 的 int64 尺度必须由 npu_trans_quant_param 生成；
            # 直接位拼 float32 会引入偏差（长上下文会退化成重复 token）。
            module.aclnn_deq_scale = tn.npu_trans_quant_param(
                module.deq_scale.data.to(torch.float32))
        else:
            module.weight.data = tn.npu_format_cast(
                module.weight.data, acl_format).transpose(0, 1)
            module.weight_scale.data = module.weight_scale.data.flatten()
            module.weight_offset.data = module.weight_offset.data.flatten()
    def quant_linear_static(self, x, weight, deq_scale, quant_bias,
                            input_scale, input_scale_reciprocal, input_offset,
                            out_dtype, bias):
        tn = _torch_npu()
        # 前置融合算子（rms_norm/add_rms_norm 等）可能输出 FRACTAL_NZ 内部格式，
        # 而 npu_quant_matmul 的 x1 必须是 ND——否则图捕获/多批解码时
        # QuantBatchMatmulV3 tiling 直接 aicore 异常（507015，异步不可恢复）。
        # 已是 ND 时 npu_format_cast 为元数据操作。
        x = tn.npu_format_cast(x, _acl_format_nd())
        if x.dtype != torch.int8:
            x = tn.npu_quantize(
                x.contiguous(), input_scale_reciprocal, input_offset,
                torch.qint8, -1, False)
            # npu_quantize 的输出格式在图捕获期可能被判为 NZ 内部格式，而
            # npu_quant_matmul 的 x1 必须 ND（QuantBatchMatmulV3 tiling 拒绝）。
            x = tn.npu_format_cast(x, _acl_format_nd())
        return tn.npu_quant_matmul(
            x, weight, deq_scale, bias=quant_bias, output_dtype=out_dtype)
    def quant_linear_dynamic(self, x, weight, weight_scale, out_dtype, bias):
        tn = _torch_npu()
        # 同上：动态量化路径的激活同样须为 ND。
        x = tn.npu_format_cast(x, _acl_format_nd())
        quantized_x, pertoken_scale = tn.npu_dynamic_quant(x.contiguous())
        quantized_x = tn.npu_format_cast(quantized_x, _acl_format_nd())
        squeeze = False
        if pertoken_scale.dim() == 2:
            squeeze = True
            quantized_x = quantized_x.squeeze(dim=1)
            pertoken_scale = pertoken_scale.squeeze(dim=1)
        out = tn.npu_quant_matmul(
            quantized_x, weight, weight_scale,
            pertoken_scale=pertoken_scale, bias=bias, output_dtype=out_dtype)
        if squeeze:
            out = out.unsqueeze(dim=1)
        return out
