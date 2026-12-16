"""Host-side graph planning and cross-rank decisions."""
from flashengine.parallel.collectives import all_ranks_ok

def select_spec_capture_buckets(policy, capacity, k, size, bucket_builder):
    # Capture capacity is independent of scheduler/eager scratch capacity.
    import os
    explicit = os.getenv("FLASHENGINE_SPEC_GRAPH_SINGLE_BUCKET")
    if explicit is not None:
        if not policy.allow_explicit_spec_bucket:
            raise ValueError("Backend does not support explicit speculative graph bucket")
        bucket = int(explicit)
        if not 1 <= bucket <= capacity:
            raise ValueError("Explicit speculative graph bucket exceeds scheduler capacity")
        return [bucket]
    limit = policy.spec_graph_batch_limit(capacity, k, size)
    return bucket_builder(limit)

def graph_consensus(ok, device, size):
    return all_ranks_ok(ok, device, size)
