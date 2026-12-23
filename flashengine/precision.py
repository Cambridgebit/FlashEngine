'统一 FP16 发布入口的检查点精度守卫。'
import json
from pathlib import Path
# msmodelslim 导出会在模型目录留下逐权重的量化方案表；存在即视为量化检查点。
QUANT_METADATA_FILE = "quant_model_description.json"
# config.json（或 HF config 对象）里可能出现的量化/压缩配置键。Quark 的
QUANT_CONFIG_KEYS = (
    "quantization_config",
    "quant_config",
    "compression_config",
    "quant_scheme",
)


def _config_metadata(root: Path, config) -> dict:
    '把调用方传入的 config 归一化成 dict；None 表示读目录下的 config.json。'
    if config is not None:
        if isinstance(config, dict):
            return config
        data = getattr(config, "to_dict", None)
        if callable(data):
            try:
                mapping = data()
            except (AttributeError, TypeError, ValueError):
                mapping = None
            if isinstance(mapping, dict):
                return mapping
        try:
            mapping = vars(config)
        except TypeError:
            mapping = None
        return mapping if isinstance(mapping, dict) else {}
    config_path = root / "config.json"
    if not config_path.is_file():
        return {}
    with config_path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    return data if isinstance(data, dict) else {}


def quantized_metadata_reason(path, config=None) -> str | None:
    '返回量化痕迹的说明串；未发现痕迹返回 None。'
    root = Path(path)
    if (root / QUANT_METADATA_FILE).exists():
        return f"存在量化方案表 {QUANT_METADATA_FILE}"
    data = _config_metadata(root, config)
    for key in QUANT_CONFIG_KEYS:
        value = data.get(key)
        if value:
            return f"config 含 {key}"
    return None


def is_quantized_checkpoint(path, config=None) -> bool:
    """检查点是否带量化/反量化痕迹（不抛异常，供预检与日志使用）。"""
    return quantized_metadata_reason(path, config) is not None


def require_unquantized_checkpoint(path, config=None) -> Path:
    '允许原始 FP16/BF16/FP32 权重，拒绝量化及反量化检查点。'
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"检查点目录不存在：{root}")
    reason = quantized_metadata_reason(root, config)
    if reason is not None:
        raise ValueError(f"FP16 统一版禁止加载量化检查点：{root}（{reason}）")
    return root
