"""Minimal vLLM config types exposed to the Triton vLLM backend."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ModelConfig:
    model: str
    max_model_len: int
    dtype: Optional[str] = None
    tokenizer: Optional[str] = None
    tokenizer_mode: str = "auto"
    trust_remote_code: bool = False
    hf_config: Any = None


@dataclass
class ParallelConfig:
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    world_size: int = 1


@dataclass
class VllmConfig:
    model_config: ModelConfig
    engine_args: Any = None
    parallel_config: ParallelConfig = field(default_factory=ParallelConfig)
    usage_context: Any = None
    raw_config: dict = field(default_factory=dict)
