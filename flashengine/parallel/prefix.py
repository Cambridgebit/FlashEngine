"""Canonical block prefill policy; does not promise batch-invariant decode."""
import os

def canonical_prefix_enabled(config):
    if os.getenv("FLASHENGINE_CANONICAL_PREFIX", "0") != "1":
        return False
    if not config.backend_impl.parallel_policy.canonical_prefix_prefill:
        raise NotImplementedError("Backend has no canonical prefix policy")
    if (config.target_adapter.name != "qwen3" or config.quant_method
            or config.enable_lora or config.enable_constraints or config.enable_path_constraints
            or (config.spec_model and (config.spec_method != "dflash" or not config.use_paged_draft))):
        raise NotImplementedError("Canonical prefix currently requires dense unquantized Qwen3, optionally paged DFlash")
    if not config.enable_chunked_prefill or config.max_num_batched_tokens < config.kvcache_block_size:
        raise ValueError("Canonical prefix requires chunked prefill and budget >= one block")
    return True

def canonical_query_tokens(start, remaining, budget, block_size):
    if start < 0 or min(remaining,budget,block_size) < 1:
        raise ValueError("Invalid canonical prefill dimensions")
    return min(remaining, budget, block_size - start % block_size)
