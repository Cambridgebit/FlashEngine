"""vLLM V1 stat logger interfaces required by Triton custom metrics."""

from typing import Any, Callable, Optional


class StatLoggerBase:
    def __init__(self, vllm_config: Any = None, engine_index: int = 0):
        self.vllm_config = vllm_config
        self.engine_index = engine_index

    def record(
        self,
        scheduler_stats: Any = None,
        iteration_stats: Any = None,
        mm_cache_stats: Any = None,
        engine_idx: int = 0,
    ) -> None:
        pass

    def log_engine_initialized(self) -> None:
        pass

    def finalize(self) -> None:
        pass


StatLoggerFactory = Callable[[Any, int], StatLoggerBase]


def build_1_2_5_buckets(max_value: int) -> list[int]:
    """Build histogram bucket boundaries matching vLLM's 1/2/5 ladder."""
    max_value = int(max_value)
    if max_value <= 0:
        raise ValueError("max_value must be positive")
    buckets: list[int] = []
    power = 1
    while power <= max_value:
        for base in (1, 2, 5):
            bucket = base * power
            if bucket <= max_value:
                buckets.append(bucket)
        power *= 10
    if not buckets or buckets[-1] != max_value:
        buckets.append(max_value)
    return buckets
