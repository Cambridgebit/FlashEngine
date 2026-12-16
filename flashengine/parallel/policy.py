from dataclasses import dataclass

@dataclass(frozen=True)
class ParallelPolicy:
    transport: str = "shared_memory"
    logits_on_all_ranks: bool = False
    group_timeout_s: int | None = None
    experimental_spec: bool = False
    require_leading_device_zero: bool = False
    validate_registered_plan: bool = False
    max_spec_graph_batch: int | None = None
    max_spec_graph_batch_large_k: int | None = None
    allow_lora: bool = True
    allow_quantized: bool = True
    canonical_prefix_prefill: bool = False
    allow_explicit_spec_bucket: bool = False

    def spec_graph_batch_limit(self, requested: int, k: int, world_size: int) -> int:
        if requested < 1 or k < 1 or world_size < 1:
            raise ValueError("Invalid speculative graph dimensions")
        if world_size == 1:
            return requested
        limit = self.max_spec_graph_batch if k <= 7 else self.max_spec_graph_batch_large_k
        return min(requested, limit) if limit is not None else requested

DEFAULT_PARALLEL_POLICY = ParallelPolicy()
ASCEND_PARALLEL_POLICY = ParallelPolicy(
    transport="socket", logits_on_all_ranks=True, group_timeout_s=180,
    experimental_spec=True, require_leading_device_zero=True,
    validate_registered_plan=True, max_spec_graph_batch=4,
    max_spec_graph_batch_large_k=1, allow_lora=False, allow_quantized=False,
    canonical_prefix_prefill=True, allow_explicit_spec_bucket=True,
)
