import json
import os
import struct
import time
from glob import glob
import torch
from torch import nn
from safetensors import safe_open
from tqdm import tqdm
# Quark 加载期反量化，默认路径上逐张量校验会直接打断它们。
_REQUIRE_FLOAT_WEIGHTS = False


def set_require_float_weights(enabled: bool) -> None:
    """fp16_only 模式打开加载期浮点校验；默认关闭，避免影响 W8A8/int8 反量化。"""
    global _REQUIRE_FLOAT_WEIGHTS
    _REQUIRE_FLOAT_WEIGHTS = bool(enabled)


def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


def require_float_weight(tensor: torch.Tensor) -> None:
    'fp16_only 加载期守卫：参与计算的权重必须来自浮点检查点。'
    if not tensor.is_floating_point():
        raise ValueError(
            f"fp16_only 拒绝整数或量化计算权重：dtype={tensor.dtype}"
        )


def get_cpu_tensor(handle, name: str):
    'Read a safetensors tensor as a lazy CPU/mmap view.'
    if torch.get_default_device().type == "cpu":
        return handle.get_tensor(name)
    with torch.device("cpu"):
        return handle.get_tensor(name)


def iter_safetensors(path: str):
    for file in sorted(glob(os.path.join(path, "*.safetensors"))):
        with safe_open(file, "pt", "cpu") as f:
            for name in f.keys():
                tensor = get_cpu_tensor(f, name)
                if _REQUIRE_FLOAT_WEIGHTS:
                    require_float_weight(tensor)
                yield name, tensor


def safetensors_total_bytes(path: str, skip=None) -> int | None:
    '只读 safetensors 头部，统计权重字节总数（用作加载进度条总量）。'
    files = sorted(glob(os.path.join(path, "*.safetensors")))
    if not files:
        return None
    total = 0
    for filepath in files:
        try:
            with open(filepath, "rb") as stream:
                header_len = struct.unpack("<Q", stream.read(8))[0]
                header = json.loads(stream.read(header_len))
        except (OSError, ValueError, struct.error):
            return None
        for name, info in header.items():
            if name == "__metadata__":
                continue
            if skip is not None and skip(name):
                continue
            begin, end = info["data_offsets"]
            total += end - begin
    return total


class TimedWeights:
    """Measure iterator-next time vs consumer time for --startup-profile."""
    def __init__(self, iterator):
        self._it = iter(iterator)
        self._last = time.perf_counter()
        self.next_s = 0.0
        self.consume_s = 0.0
        self.count = 0
    def __iter__(self):
        return self
    def __next__(self):
        now = time.perf_counter()
        self.consume_s += now - self._last
        try:
            item = next(self._it)
        except StopIteration:
            self.next_s += time.perf_counter() - now
            self._last = time.perf_counter()
            raise
        self.next_s += time.perf_counter() - now
        self.count += 1
        self._last = time.perf_counter()
        return item


def iter_with_progress(weights, label: str, total_bytes: int | None = None):
    '包装权重迭代器，用 tqdm 进度条显示加载进度。'
    if total_bytes:
        pbar = tqdm(total=total_bytes, desc=label, unit="B", unit_scale=True,
                    unit_divisor=1024, dynamic_ncols=True)
    else:
        pbar = tqdm(desc=label, unit="tensor", dynamic_ncols=True)
    count = 0
    nbytes = 0
    try:
        for name, tensor in weights:
            count += 1
            nbytes += tensor.numel() * tensor.element_size()
            pbar.update(tensor.numel() * tensor.element_size() if total_bytes else 1)
            pbar.set_postfix_str(f"{count} tensors, {nbytes / 2**30:.2f} GiB",
                                 refresh=False)
            yield name, tensor
    finally:
        if total_bytes and pbar.n >= total_bytes:
            pbar.n = total_bytes
        if not total_bytes:
            pbar.total = count
        pbar.refresh()
        pbar.close()


def dequantize_int8_weight(
    qweight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_zero_point: torch.Tensor | None,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    'Quark W8A8 `real_quantized` 权重的 per-channel 反量化。'
    w = qweight.to(torch.float32)
    if weight_zero_point is not None:
        w = w - weight_zero_point.to(torch.float32).reshape(-1, 1)
    w = w * weight_scale.to(torch.float32).reshape(-1, 1)
    return w if dtype is None else w.to(dtype)


def iter_safetensors_dequant(path: str, dtype: torch.dtype | None = None):
    '流式读取，把 Quark int8 权重与其 scale/zero_point 合并为反量化权重。'
    for file in sorted(glob(os.path.join(path, "*.safetensors"))):
        with safe_open(file, "pt", "cpu") as f:
            names = set(f.keys())
            for name in f.keys():
                if name.endswith((".weight_scale", ".weight_zero_point")):
                    continue
                if name.endswith(".weight"):
                    base = name[: -len(".weight")]
                    scale_name = base + ".weight_scale"
                    if scale_name in names:
                        weight = get_cpu_tensor(f, name)
                        if weight.dtype == torch.int8:
                            zero_point_name = base + ".weight_zero_point"
                            zero_point = (
                                get_cpu_tensor(f, zero_point_name)
                                if zero_point_name in names
                                else None
                            )
                            yield name, dequantize_int8_weight(
                                weight, get_cpu_tensor(f, scale_name), zero_point, dtype
                            )
                            continue
                yield name, get_cpu_tensor(f, name)


def load_model(model: nn.Module, path: str, weights=None):
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    source = weights if weights is not None else iter_safetensors(path)
    profile = os.environ.get("FLASHENGINE_STARTUP_PROFILE", "0") == "1"
    iterator = iter(source)
    t_start = time.perf_counter()
    next_s = loader_s = 0.0
    n_tensors = n_bytes = 0
    while True:
        t0 = time.perf_counter() if profile else 0.0
        try:
            weight_name, tensor = next(iterator)
        except StopIteration:
            break
        if profile:
            t1 = time.perf_counter()
            next_s += t1 - t0
        # 默认关闭，故 W8A8 int8 与 Quark 反量化路径不受影响。
        if _REQUIRE_FLOAT_WEIGHTS:
            require_float_weight(tensor)
        for k in packed_modules_mapping:
            if k in weight_name:
                v, shard_id = packed_modules_mapping[k]
                param_name = weight_name.replace(k, v)
                param = model.get_parameter(param_name)
                weight_loader = getattr(param, "weight_loader")
                weight_loader(param, tensor, shard_id)
                break
        else:
            param = model.get_parameter(weight_name)
            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, tensor)
        if profile:
            loader_s += time.perf_counter() - t1
            n_tensors += 1
            n_bytes += tensor.numel() * tensor.element_size()
    if profile:
        print(
            "[FlashEngine] load_model profile: "
            f"tensors={n_tensors} GiB={n_bytes / 2**30:.2f} "
            f"total={time.perf_counter() - t_start:.2f}s "
            f"next={next_s:.2f}s loader={loader_s:.2f}s",
            flush=True,
        )
