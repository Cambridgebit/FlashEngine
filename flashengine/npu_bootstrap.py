'NPU 设备预初始化（必须在 transformers 之前，且只做一次）。'
import os
_DISABLED = os.environ.get("FLASHENGINE_NPU_BOOTSTRAP", "1").strip().lower() in (
    "0", "false", "no", "off",
)
_done = False
_device = -1


def npu_device_initialized() -> int:
    """返回已被本模块初始化的设备号，未初始化返回 -1。"""
    return _device if _done else -1


def ensure_npu_device_before_transformers() -> bool:
    global _done, _device
    if _done or _DISABLED:
        return _done
    try:
        # 顺序必须是 torch → torch_npu（与板上实测可用的裸序列逐字节一致）；
        import torch
        import torch_npu  # noqa: F401  仅 Ascend 环境存在
    except Exception:
        return False
    try:
        device = int(os.environ.get("LOCAL_RANK", "0") or 0)
        torch.npu.set_device(device)
        _done = True
        _device = device
        print(f"[FlashEngine] NPU device {device} 预初始化完成", flush=True)
        return True
    except Exception as exc:  # 非 NPU 机器或驱动不可用：不阻断后续流程
        print(f"[FlashEngine] NPU 预初始化失败：{str(exc)[:160]}", flush=True)
        return False
