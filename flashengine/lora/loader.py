'PEFT 适配器读取与「适配器模块名 → 引擎 Linear 子分片」解析。'
import json
import os
import torch
# 与 flashengine/models/qwen3_5.py:PACKED_MODULES_MAPPING 保持一致的子集；
# 这里只描述「适配器里的名字 → 引擎融合模块的哪个分片」。
FUSED_SUBMODULES = {
    "q_proj": ("qkv_proj", 0),
    "k_proj": ("qkv_proj", 1),
    "v_proj": ("qkv_proj", 2),
    "gate_proj": ("gate_up_proj", 0),
    "up_proj": ("gate_up_proj", 1),
    "in_proj_z": ("in_proj_qkvz", 3),
    "in_proj_b": ("in_proj_ba", 0),
    "in_proj_a": ("in_proj_ba", 1),
}
SPLIT_SUBMODULES = {
    "in_proj_qkv": ("in_proj_qkvz", (0, 1, 2)),
}
_SKIP_SUFFIXES = ("visual.", "mtp.", "conv1d", "lm_head", "embed_tokens")


def _engine_path(hf_name: str) -> str:
    """HF state_dict 路径 → 引擎模块路径。"""
    name = hf_name
    if name.startswith("base_model.model."):
        name = name[len("base_model.model."):]
    if name.startswith("model.language_model."):
        name = "model." + name[len("model.language_model."):]
    elif name.startswith("language_model."):
        name = "model." + name[len("language_model."):]
    elif name.startswith("model."):
        pass  # Qwen3 dense：model.layers.*，原样
    else:
        name = "model." + name
    return name


def read_adapter_config(path: str) -> dict:
    """读 adapter_config.json，返回 (rank, alpha, scaling_factor)。"""
    cfg_path = os.path.join(path, "adapter_config.json")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"LoRA 适配器缺少 adapter_config.json: {path}")
    with open(cfg_path, "r", encoding="utf-8") as handle:
        cfg = json.load(handle)
    rank = int(cfg.get("r", 8))
    alpha = int(cfg.get("lora_alpha", rank))
    use_rslora = bool(cfg.get("use_rslora", False))
    scaling = alpha / (rank ** 0.5) if use_rslora else alpha / rank
    return {
        "rank": rank,
        "alpha": alpha,
        "scaling": scaling,
        "use_rslora": use_rslora,
        "target_modules": cfg.get("target_modules"),
        "path": path,
    }


def load_adapter_tensors(path: str) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    '读 adapter_model.safetensors，返回 {引擎模块路径: (A[r,in], B[out,r])}。'
    from safetensors import safe_open
    from flashengine.utils.loader import get_cpu_tensor
    model_file = os.path.join(path, "adapter_model.safetensors")
    if not os.path.isfile(model_file):
        raise FileNotFoundError(f"LoRA 适配器缺少 adapter_model.safetensors: {path}")
    a_map: dict[str, torch.Tensor] = {}
    b_map: dict[str, torch.Tensor] = {}
    with safe_open(model_file, "pt") as handle:
        for key in handle.keys():
            if key.endswith(".lora_A.weight"):
                a_map[_engine_path(key[: -len(".lora_A.weight")])] = get_cpu_tensor(handle, key).float()
            elif key.endswith(".lora_B.weight"):
                b_map[_engine_path(key[: -len(".lora_B.weight")])] = get_cpu_tensor(handle, key).float()
    out: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for module in a_map:
        if module not in b_map:
            raise ValueError(f"LoRA 适配器 {path} 中 {module} 只有 A 没有 B")
        if any(tag in module for tag in _SKIP_SUFFIXES):
            continue
        out[module] = (a_map[module], b_map[module])
    return out
