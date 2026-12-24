"""vLLM V1 metrics stat types used by Triton's custom metrics logger."""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class FinishedRequestStats:
    e2e_latency: float = 0.0
    num_prompt_tokens: int = 0
    num_generation_tokens: int = 0
    max_tokens_param: Optional[int] = None
    kwargs: dict = field(default_factory=dict)
    request_id: Optional[str] = None


@dataclass
class IterationStats:
    num_generation_tokens: int = 0
    num_prompt_tokens: int = 0
    num_preempted_reqs: int = 0
    time_to_first_tokens_iter: list[float] = field(default_factory=list)
    inter_token_latencies_iter: list[float] = field(default_factory=list)
    finished_requests: list[FinishedRequestStats] = field(default_factory=list)
    n_params_iter: list[int] = field(default_factory=list)
    spec_decode_stats: Any = None
    num_corrupted_reqs: int = 0


@dataclass
class SchedulerStats:
    num_running_reqs: Optional[int] = None
    num_waiting_reqs: Optional[int] = None
    num_waiting: Optional[int] = None
    num_running: Optional[int] = None
    num_waiting_sys: Optional[int] = None
    num_running_sys: Optional[int] = None
    kv_cache_usage: Optional[float] = None
    prefix_cache_stats: Any = None
    spec_decoding_stats: Any = None
    lora_stats: Any = None


@dataclass
class MultiModalCacheStats:
    num_cached_tokens: int = 0
    num_uncached_tokens: int = 0
    cache_hit_rate: float = 0.0
