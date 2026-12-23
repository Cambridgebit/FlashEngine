"""Distinguish registered TP implementations from unverified candidates."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ParallelSupport:
    state: str
    reason: str

def evaluate_parallel(target, spec, policy, size):
    if type(size) is not int or size<1:
        return ParallelSupport("unsupported","Invalid TP size")
    if size==1:
        return ParallelSupport("single_rank","Normal model support matrix applies")
    if not policy.validate_registered_plan:
        return ParallelSupport("legacy","Legacy backend; no new certification")
    if getattr(target,"tp_shard_plan",None) is None:
        return ParallelSupport("candidate","Model plan unverified") if getattr(target,"tp_candidate_plan",None) else ParallelSupport("unsupported","No target TP plan")
    if spec is None:
        return ParallelSupport("implemented","Registered target plan; runtime checks apply")
    if not policy.experimental_spec:
        return ParallelSupport("unsupported","Backend speculative TP not enabled")
    if getattr(spec,"tp_shard_plan",None):
        return ParallelSupport("experimental","Registered speculative TP plan; runtime checks apply")
    return ParallelSupport("candidate","Speculative runtime incomplete") if getattr(spec,"tp_candidate_plan",None) else ParallelSupport("unsupported","No speculative TP plan")
