"""Ascend 310P 运行时公共辅助：算子能力、NZ/ND 格式与有界 LRU。"""

from collections import OrderedDict
import os
import threading

import torch


_npu = None
_vllm_import_thread = None

_COMPRESSED_MASK_SEQ_LEN = 2048
_MASK_TYPE_NORM_COMPRESS_SELF_ATTENTION = 3
_MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION = 5
_PAGED_ATTENTION_COMPRESSED_MASK_VALUE = -10000.0

# ---- 按长度缓存的掩码/缓冲上限（防止长测中随“见过的序列长度”无限累积） ----
# 310P 上每个新长度都会生成一份 O(L²) 因果掩码（L=20k、fp16 单份约 762MiB），
# 旧实现只增不减：长测里出现几十~几百个不同长度后可累积到数十 GB，把统存
# 池推到 90%+（停止/重启才归还）。策略：
#   1) 掩码长度按 _MASK_LEN_BUCKET 向上取整做键——因果掩码的左上角子矩阵性质
#      保证“更大的掩码”对更短序列完全等价（批量内多序列本就共用按最大长度
#      构造的掩码），取整只提高同桶复用、不改变数值；
#   2) 每个缓存池按字节做 LRU 上限，仅当超预算时淘汰最久未用项。
# 稳态命中率不受影响（同一批内 36 层复用同一份掩码），内存封顶为常量级。
_MASK_LEN_BUCKET = 1024
_MASK_CACHE_BYTES = 2 << 30            # _nd_mask / _nz_mask 每池上限 2 GiB
_DFLASH_MASK_CACHE_BYTES = 64 << 20    # 草稿 non-causal 掩码池上限
_ROPE_BUFFER_CACHE_BYTES = 64 << 20    # RoPE cos/sin 复用缓冲池上限


def _bucket_mask_len(max_seq_len: int) -> int:
    step = _MASK_LEN_BUCKET
    return max(step, ((max_seq_len + step - 1) // step) * step)


def _tensor_bytes(value) -> int:
    if isinstance(value, tuple):
        return sum(_tensor_bytes(item) for item in value)
    numel = getattr(value, "numel", None)
    if numel is None:
        return 0
    return value.numel() * value.element_size()


def _lru_get(cache: "OrderedDict", key):
    value = cache.get(key)
    if value is not None:
        cache.move_to_end(key)
    return value


def _is_capturing() -> bool:
    """当前是否处于图捕获（NPU 或 CUDA）。"""
    for mod in (getattr(torch, "npu", None), getattr(torch, "cuda", None)):
        fn = getattr(mod, "is_current_stream_capturing", None) if mod is not None else None
        if fn is None:
            continue
        try:
            if fn():
                return True
        except Exception:
            continue
    return False


def _lru_put(cache: "OrderedDict", key, value, max_bytes: int,
             pinned=None) -> None:
    cache[key] = value
    cache.move_to_end(key)
    # 捕获期不能同步设备，也不做淘汰：桶数有限，捕获结束后的正常调用再收缩。
    if _is_capturing():
        return
    total = sum(_tensor_bytes(item) for item in cache.values())
    dropped = []
    while total > max_bytes and len(cache) > 1:
        # 图捕获引用过的 buffer 地址已被烧进 NPUGraph，淘汰会让回放读写
        # 已释放/复用的显存（表现为固定 canary 从 OK 变成 !OK，随后整段
        # 乱码）。这类 key 永久钉住，只淘汰未参与捕获的 prefill 临时项。
        victim = next((k for k in cache if pinned is None or k not in pinned), None)
        if victim is None:
            break
        item = cache.pop(victim)
        total -= _tensor_bytes(item)
        dropped.append(item)
    if not dropped:
        return
    # 被淘汰的张量可能仍被尚未完成的异步算子引用。先保活到同步点，再释放；
    # 直接丢弃会让 NPU 缓存的显存被下一次分配复用。
    try:
        synchronize = getattr(getattr(torch, "npu", None), "synchronize", None)
        if synchronize is not None:
            synchronize()
    except Exception:
        pass
    dropped.clear()

_REQUIRED_OPS = (
    "_npu_reshape_and_cache",
    "_npu_paged_attention",
    "_npu_flash_attention",
    "npu_rms_norm",
    "npu_add_rms_norm",
    "npu_swiglu",
)


def _start_vllm_gemm_import():
    """后台线程导入 vllm_ascend，注册 torch.ops.vllm.unquantized_gemm。

    导入 vllm/vllm_ascend 全套在 310P 板上实测约 6s，同步执行会直接阻塞启动；
    放到后台与权重加载（20s 量级）重叠，GEMM 算子在首次使用时惰性解析。
    未安装 / 导入失败时静默回退 torch（与旧行为一致）；环境变量
    FLASHENGINE_VLLM_GEMM=0 可完全跳过该导入。
    """
    global _vllm_import_thread
    if _vllm_import_thread is not None:
        return _vllm_import_thread
    if os.environ.get("FLASHENGINE_VLLM_GEMM", "auto").strip().lower() in (
            "0", "off", "false"):
        return None

    def _load():
        try:
            __import__("vllm_ascend.ops.linear")
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001 -- 仅是可选 GEMM，失败不影响引擎
            print("[FlashEngine] vllm_ascend GEMM import failed "
                  f"(falling back to torch): {exc}", flush=True)

    _vllm_import_thread = threading.Thread(
        target=_load, name="flashengine-vllm-gemm-import", daemon=True)
    _vllm_import_thread.start()
    return _vllm_import_thread


def _torch_npu():
    global _npu
    if _npu is None:
        try:
            import torch_npu
        except ImportError as e:
            raise RuntimeError(
                "missing torch_npu: ascend310p needs torch_npu/CANN "
                "(torch-npu==2.10.0.post4 / CANN 9.1.0)"
            ) from e
        missing = [op for op in _REQUIRED_OPS if not hasattr(torch_npu, op)]
        if missing:
            raise RuntimeError(
                "torch_npu missing required ops: " + ", ".join(missing)
                + " -- upgrade torch_npu/CANN (torch-npu==2.10.0.post4 / CANN 9.1.0)"
            )
        _start_vllm_gemm_import()
        _npu = torch_npu
    return _npu


def _acl_format_nz():
    tn = _torch_npu()
    acl_format = getattr(tn, "ACL_FORMAT_FRACTAL_NZ", 29)
    try:
        from torch_npu.utils import ACL_FORMAT_FRACTAL_NZ as acl_format
    except Exception:
        pass
    return acl_format


def _acl_format_nd():
    tn = _torch_npu()
    acl_format = getattr(tn, "ACL_FORMAT_ND", 2)
    try:
        from torch_npu.utils import ACL_FORMAT_ND as acl_format
    except Exception:
        pass
    return acl_format


def _host_positions_kwarg(host_positions):
    """host_positions 的 set_context 关键字（Context 尚未提供该字段时降级为空）。"""
    try:
        from dataclasses import fields

        from flashengine.utils.context import Context

        if any(field.name == "host_positions" for field in fields(Context)):
            return {"host_positions": host_positions}
    except Exception:
        pass
    return {}

