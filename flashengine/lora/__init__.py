'多 LoRA 适配（1 基座 + N 适配器同时在线，按请求路由）。'
from flashengine.lora.config import LoRAConfig, LoRARequest
from flashengine.lora.context import (
    clear_active_mask,
    get_active_mask,
    set_active_mask,
)


def __getattr__(name):
    # LoRAManager 依赖 torch/模型层；配置与路由掩码保持无 torch 可导入，
    if name == "LoRAManager":
        from flashengine.lora.manager import LoRAManager
        return LoRAManager
    raise AttributeError(name)
__all__ = [
    "LoRAConfig",
    "LoRARequest",
    "LoRAManager",
    "set_active_mask",
    "get_active_mask",
    "clear_active_mask",
]
