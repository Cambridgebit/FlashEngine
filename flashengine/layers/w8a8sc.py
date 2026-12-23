"""Compressed 310P ModelSlim linear for vLLM sharded-state checkpoints.

ABI: vllm-ascend v0.23.0rc1, _310p/quantization/methods/w8a8sc.py;
compressed bytes occupy the prefix of the flat, padded int8 weight.
"""
from math import ceil

import torch
from torch import nn

from flashengine.backends.ascend310p.common import _acl_format_nd, _torch_npu


class W8A8SCLinear(nn.Module):
    def __init__(self, inputs, outputs, *, bias=False):
        super().__init__()
        if bias:
            raise NotImplementedError("W8A8SC compressed linear requires no floating bias")
        npu = _torch_npu()
        if not callable(getattr(npu, "npu_matmul_compress_dequant", None)):
            raise RuntimeError("W8A8SC requires a 310P torch_npu/CANN build with npu_matmul_compress_dequant")
        if not callable(getattr(npu, "npu_quantize", None)) or not hasattr(torch, "uint64"):
            raise RuntimeError("W8A8SC requires torch_npu.npu_quantize and torch.uint64")
        self.inputs = inputs
        self.outputs = outputs
        self.loaded = set()
        self.bias = None
        shapes = {
            "weight": ((inputs * outputs,), torch.int8),
            "index": ((ceil(inputs / 256) * ceil(outputs / 128) * 8,), torch.int8),
            "info": ((5,), torch.int64),
            "quant_bias": ((outputs,), torch.int32),
            "deq_scale": ((outputs,), torch.int64),
            "input_scale": ((1,), torch.float16),
            "input_offset": ((1,), torch.int8),
        }
        self.fields = frozenset(shapes)
        for name, (shape, dtype) in shapes.items():
            param = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            self.register_parameter(name, param)
            param.weight_loader = self._loader(name)

    def _loader(self, name):
        def load(param, tensor):
            if name in self.loaded:
                raise ValueError(f"Duplicate W8A8SC tensor: {name}")
            if tensor.dtype != param.dtype:
                raise ValueError(f"W8A8SC {name}: expected {param.dtype}, got {tensor.dtype}")
            if name == "weight":
                if tensor.ndim != 1 or not 0 < tensor.numel() <= param.numel():
                    raise ValueError("W8A8SC weight must be one-dimensional compressed int8")
                param.data.zero_()
                param.data[:tensor.numel()].copy_(tensor)
            else:
                if tensor.shape != param.shape:
                    raise ValueError(f"W8A8SC {name}: expected {tuple(param.shape)}, got {tuple(tensor.shape)}")
                if name == "input_scale" and not 0 < float(tensor.item()) < float("inf"):
                    raise ValueError("W8A8SC input scale must be positive and finite")
                param.data.copy_(tensor)
            self.loaded.add(name)
        return load

    def prepare(self, prefix):
        missing = self.fields - self.loaded
        if missing:
            raise ValueError(f"Incomplete W8A8SC projection {prefix}: {sorted(missing)}")
        scale = self.input_scale.detach().repeat(self.inputs)
        self.register_buffer("input_scale_reciprocal", scale.reciprocal(), persistent=False)
        self.register_buffer("offset_fp16", self.input_offset.detach().repeat(self.inputs).to(scale.dtype), persistent=False)
        self.register_buffer("kernel_deq_scale", self.deq_scale.detach().to(torch.uint64).unsqueeze(0), persistent=False)

    def forward(self, x):
        npu = _torch_npu()
        shape = x.shape
        x = npu.npu_format_cast(x.reshape(-1, self.inputs), _acl_format_nd())
        if x.dtype != torch.int8:
            x = npu.npu_quantize(x, self.input_scale_reciprocal, self.offset_fp16, torch.qint8, -1, False)
            x = npu.npu_format_cast(x, _acl_format_nd())
        out = npu.npu_matmul_compress_dequant(
            x, self.weight, self.index, self.quant_bias.unsqueeze(0), self.kernel_deq_scale,
        )
        return out.reshape(*shape[:-1], self.outputs)



def load_sharded_target(model, weights):
    """Load the TP1 export by its already-packed parameter names."""
    import re
    loaded = set()
    params = dict(model.named_parameters())
    aux = re.compile(r"model\.layers\.(\d+)\.self_attn\.attn\._(?:q|k|v|prob)_scale")
    for name, tensor in weights:
        if name in loaded:
            raise ValueError(f"Duplicate W8A8SC target tensor: {name}")
        loaded.add(name)
        if name not in params:
            scale = aux.fullmatch(name)
            if (scale and int(scale[1]) < len(model.model.layers)
                    and tensor.shape == torch.Size([]) and tensor.dtype == torch.float32
                    and float(tensor.item()) == 1.0):
                # vLLM exports neutral KV/probability scales; this runtime uses FP16 attention.
                continue
            raise ValueError(f"Unexpected W8A8SC target tensor or unsupported attention scale: {name}")
        param = params[name]
        if tensor.dtype != param.dtype:
            raise ValueError(f"Wrong dtype for W8A8SC target {name}: {tensor.dtype} != {param.dtype}")
        if not name.endswith(".weight") and tensor.shape != param.shape:
            raise ValueError(f"Wrong shape for W8A8SC target {name}: {tensor.shape} != {param.shape}")
        if name.endswith(".weight") and param.dtype != torch.int8 and tensor.shape != param.shape:
            raise ValueError(f"Wrong shape for floating W8A8SC target {name}: {tensor.shape} != {param.shape}")
        owner, _, _ = name.rpartition(".")
        module = model.get_submodule(owner)
        if isinstance(module, W8A8SCLinear):
            param.weight_loader(param, tensor)
        else:
            # These names already denote fused TP1 tensors; the ordinary
            # QKV/gate-up weight loaders require an unpacked shard id.
            if not tensor.is_floating_point() or tensor.shape != param.shape:
                raise ValueError(f"Expected an exact floating W8A8SC companion tensor: {name}")
            param.data.copy_(tensor)
    missing = params.keys() - loaded
    if missing:
        raise ValueError(f"Missing W8A8SC target tensors: {sorted(missing)[:12]}")
    for prefix, module in model.named_modules():
        if isinstance(module, W8A8SCLinear):
            module.prepare(prefix)
