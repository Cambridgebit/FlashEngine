"""vLLM AsyncEngineArgs facade translated into FlashEngine options."""

import json
import os
from typing import Any, Optional

from vllm.config import ModelConfig, ParallelConfig, VllmConfig
from vllm.usage.usage_lib import UsageContext


_DTYPE_MAP = {
    "float16": "float16",
    "half": "float16",
    "fp16": "float16",
    "bfloat16": "bfloat16",
    "bf16": "bfloat16",
}


def _map_dtype(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("", "auto", "none"):
            return None
        if text in _DTYPE_MAP:
            return _DTYPE_MAP[text]
    raise ValueError(
        f"FlashEngine vLLM compat only supports float16/bfloat16/auto dtype, got {value!r}"
    )


def _as_bool(value: Any) -> bool:
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("1", "true", "yes", "on"):
            return True
        if text in ("0", "false", "no", "off", ""):
            return False
        raise ValueError(f"Invalid boolean value: {value!r}")
    return bool(value)


def _read_model_max_len(model_path: str) -> Optional[int]:
    config_path = os.path.join(model_path, "config.json")
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            cfg = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(cfg, dict):
        return None
    for candidate in (
        cfg.get("max_position_embeddings"),
        (cfg.get("text_config") or {}).get("max_position_embeddings")
        if isinstance(cfg.get("text_config"), dict)
        else None,
    ):
        if isinstance(candidate, int) and not isinstance(candidate, bool) and candidate > 0:
            return candidate
    return None


class AsyncEngineArgs:
    """Accepts vLLM ``AsyncEngineArgs`` fields and retains the raw mapping.

    Unknown / vLLM-only fields are accepted so model.json files written for
    Triton's vLLM backend do not need to be rewritten.
    """

    def __init__(self, model: Optional[str] = None, **kwargs):
        raw = dict(kwargs)
        if model is not None:
            raw["model"] = model
        self._raw_config = raw

        # vLLM-compatible defaults (only the ones used by the Triton backend
        # or needed for vLLM config creation are materialized here).
        self.model = ""
        self.tokenizer = None
        self.tokenizer_mode = "auto"
        self.skip_tokenizer_init = False
        self.trust_remote_code = False
        self.allowed_local_media_path = ""
        self.revision = None
        self.code_revision = None
        self.tokenizer_revision = None
        self.seed = 0
        self.gpu_memory_utilization = 0.9
        self.max_num_seqs = 256
        self.max_num_batched_tokens = None
        self.enable_chunked_prefill = None
        self.max_num_partial_prefills = 1
        self.max_long_partial_prefills = 1
        self.long_prefill_token_threshold = 0
        self.max_model_len = None
        self.dtype = "auto"
        self.enforce_eager = False
        self.disable_log_stats = False
        self.enable_log_requests = False
        self.aggregate_engine_logging = False
        self.enable_lora = False
        self.max_loras = 1
        self.max_lora_rank = 16
        self.tensor_parallel_size = 1
        self.pipeline_parallel_size = 1
        self.quantization = None
        self.load_format = "auto"
        self.enable_prefix_caching = None
        self.disable_sliding_window = False
        self.max_logprobs = 20
        self.enable_sleep_mode = False
        self.calculate_kv_scales = False
        self.kv_cache_dtype = "auto"
        self.mm_processor_kwargs = None
        self.limit_mm_per_prompt = None

        for key, value in raw.items():
            setattr(self, key, value)
        if self.model is None:
            self.model = ""

    def create_engine_config(
        self, usage_context: Optional[UsageContext] = None
    ) -> VllmConfig:
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("AsyncEngineArgs.model must be a non-empty local path")

        max_model_len = self.max_model_len
        if max_model_len is None or int(max_model_len) <= 0:
            max_model_len = _read_model_max_len(self.model)
        if max_model_len is None:
            raise ValueError(
                f"Cannot resolve max_model_len: set max_model_len or provide {self.model}/config.json"
            )

        tp_size = int(self.tensor_parallel_size or 1)
        pp_size = int(self.pipeline_parallel_size or 1)
        if tp_size < 1 or pp_size < 1:
            raise ValueError("tensor_parallel_size and pipeline_parallel_size must be >= 1")
        if pp_size != 1:
            raise ValueError("FlashEngine vLLM compat does not support pipeline parallelism")

        model_config = ModelConfig(
            model=self.model,
            max_model_len=int(max_model_len),
            dtype=_map_dtype(self.dtype) or self.dtype,
            tokenizer=self.tokenizer,
            tokenizer_mode=self.tokenizer_mode,
            trust_remote_code=bool(self.trust_remote_code),
        )
        return VllmConfig(
            model_config=model_config,
            engine_args=self,
            parallel_config=ParallelConfig(
                tensor_parallel_size=tp_size,
                pipeline_parallel_size=pp_size,
                world_size=tp_size * pp_size,
            ),
            usage_context=usage_context,
            raw_config=dict(self._raw_config),
        )


def build_flash_engine_options(vllm_config: VllmConfig):
    """Translate a vLLM config into ``(model, LLM kwargs, EngineService kwargs)``."""
    from dataclasses import fields

    from flashengine.config_schema import EngineConfigFields

    raw = dict(getattr(vllm_config, "raw_config", {}) or {})
    engine_args = getattr(vllm_config, "engine_args", None)
    model = vllm_config.model_config.model
    allowed = {f.name for f in fields(EngineConfigFields)} - {"model"}
    options: dict[str, Any] = {}

    # Fields whose vLLM defaults are meaningful even when model.json omits them.
    for name in (
        "max_num_seqs",
        "max_num_batched_tokens",
        "enable_chunked_prefill",
        "max_num_partial_prefills",
        "gpu_memory_utilization",
        "enforce_eager",
        "tensor_parallel_size",
    ):
        if name not in allowed:
            continue
        if name in raw:
            value = raw[name]
        elif engine_args is not None:
            value = getattr(engine_args, name, None)
        else:
            value = None
        if value is not None:
            options[name] = value

    # Pass through remaining FlashEngine-native options if present in model.json.
    special = {
        "dtype",
        "max_model_len",
        "device_ids",
        "enable_prefix_cache",
        "lora_modules",
        "enable_lora",
    }
    for key in allowed:
        if key in special or key in options:
            continue
        if key in raw and raw[key] is not None:
            options[key] = raw[key]

    options["max_model_len"] = int(vllm_config.model_config.max_model_len)

    dtype = raw.get("dtype", getattr(engine_args, "dtype", None))
    mapped_dtype = _map_dtype(dtype)
    if mapped_dtype is not None:
        options["dtype"] = mapped_dtype

    if "enable_prefix_cache" in raw:
        options["enable_prefix_cache"] = _as_bool(raw["enable_prefix_cache"])
    elif raw.get("enable_prefix_caching") is not None:
        options["enable_prefix_cache"] = _as_bool(raw["enable_prefix_caching"])

    if "enable_lora" in raw:
        options["enable_lora"] = _as_bool(raw["enable_lora"])
    elif engine_args is not None and getattr(engine_args, "enable_lora", False):
        options["enable_lora"] = True

    if raw.get("lora_modules"):
        modules = raw["lora_modules"]
        items = modules.items() if isinstance(modules, dict) else modules
        options["lora_modules"] = tuple(
            (str(name), str(path)) for name, path in items
        )

    if raw.get("device_ids") not in (None, ""):
        device_ids = raw["device_ids"]
        if isinstance(device_ids, str):
            device_ids = [int(x) for x in device_ids.split(",") if x.strip()]
        options["device_ids"] = tuple(int(x) for x in device_ids)

    max_pending = raw.get("max_pending_requests")
    request_timeout = raw.get("request_timeout")
    startup_timeout = raw.get("startup_timeout")
    shutdown_timeout = raw.get("shutdown_timeout")
    service_options = {
        "max_pending": int(1024 if max_pending is None else max_pending),
        "request_timeout": float(300.0 if request_timeout is None else request_timeout),
        "startup_timeout": float(1800.0 if startup_timeout is None else startup_timeout),
        "shutdown_timeout": float(60.0 if shutdown_timeout is None else shutdown_timeout),
    }
    return model, options, service_options
