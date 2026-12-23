from dataclasses import dataclass

@dataclass(frozen=True)
class ShardPlan:
    name: str
    divisible_fields: tuple[str, ...]
    replicated_fields: tuple[str, ...] = ()
    def validate(self, config, size: int):
        if not isinstance(size, int) or size < 1:
            raise ValueError("TP size must be a positive integer")
        for field in self.divisible_fields:
            value = getattr(config, field, None)
            if type(value) is not int or value <= 0 or value % size:
                raise ValueError(f"{self.name}: {field}={value!r} is not divisible by TP={size}")

DENSE_ATTENTION_PLAN = ShardPlan(
    "dense_attention", ("num_attention_heads", "num_key_value_heads", "intermediate_size", "vocab_size"),
    ("hidden_size", "head_dim"),
)

@dataclass(frozen=True)
class SpecShardPlan:
    weights: ShardPlan
    requires_full_vocab: bool = True
    supports_prefix_cache: bool = False
    supports_constraints: bool = False
    supports_draft_ring: bool = False
    supports_random_sampling: bool = False

BLOCK_DRAFT_PLAN = SpecShardPlan(DENSE_ATTENTION_PLAN, supports_prefix_cache=True)

def shard_range(total: int, size: int, rank: int):
    if type(total) is not int or type(size) is not int or type(rank) is not int or total <= 0 or size <= 0 or total % size or not 0 <= rank < size:
        raise ValueError("Invalid TP shard")
    width = total // size
    return rank * width, width

def validate_registered_tp(config, policy):
    size = config.tensor_parallel_size
    if size == 1 or not policy.validate_registered_plan:
        return
    plan = getattr(config.target_adapter, "tp_shard_plan", None)
    if plan is None:
        raise NotImplementedError("Target adapter has no registered TP sharding implementation")
    if config.quant_method and not policy.allow_quantized:
        raise NotImplementedError("Backend TP quantized sharding not enabled")
    if config.enable_lora and not policy.allow_lora:
        raise NotImplementedError("Backend TP LoRA sharding not enabled")
    plan.validate(config.model_config, size)
    if policy.require_leading_device_zero and config.device_ids[0] != 0:
        raise ValueError("Backend TP requires device 0 as the leading device")
    if config.spec_model:
        spec = getattr(config.spec_adapter, "tp_shard_plan", None)
        if spec is None:
            raise NotImplementedError("Spec adapter has no registered TP implementation")
        if config.enable_prefix_cache:
            import os
            if not spec.supports_prefix_cache or not getattr(config, "use_paged_draft", False):
                raise NotImplementedError("TP speculative prefix cache requires a registered paged draft")
            if os.getenv("FLASHENGINE_EXPERIMENTAL_TP_PREFIX") != "1":
                raise NotImplementedError("TP speculative prefix cache requires FLASHENGINE_EXPERIMENTAL_TP_PREFIX=1; cold/warm greedy equality is not certified")
        if (config.enable_constraints or config.enable_path_constraints) and not spec.supports_constraints:
            raise NotImplementedError("TP speculative constraints not enabled")
        if config.draft_window_size and not spec.supports_draft_ring:
            raise NotImplementedError("TP speculative draft ring not enabled")
        draft = config.draft_config
        if spec.requires_full_vocab and int(getattr(draft, "draft_vocab_size", None) or draft.vocab_size) != config.model_config.vocab_size:
            raise NotImplementedError("TP speculative decoding requires full target vocabulary")
        spec.weights.validate(draft, size)


def shard_packed_tensor(tensor, widths, size, rank, dim=0):
    """Split a packed tensor by logical fields before partitioning each field."""
    import torch
    widths=tuple(widths)
    if sum(widths) != tensor.shape[dim]:
        raise ValueError("Packed tensor shape does not match logical fields")
    slices=[]
    offset=0
    for width in widths:
        start, count=shard_range(width,size,rank)
        slices.append(tensor.narrow(dim,offset+start,count))
        offset+=width
    return torch.cat(slices,dim=dim).contiguous()

def shard_expert_weight(tensor, projection, size, rank):
    """Float MoE: shard expert intermediate axis, not expert identity."""
    if size == 1:
        return tensor
    if projection == "gate_up_proj":
        dim=tensor.ndim-2
        width=tensor.shape[dim]
        if width%2:
            raise ValueError("Packed gate/up axis must be even")
        return shard_packed_tensor(tensor,(width//2,width//2),size,rank,dim)
    if projection in ("gate_proj","up_proj"):
        dim=tensor.ndim-2
    elif projection == "down_proj":
        dim=tensor.ndim-1
    else:
        raise ValueError(f"Unknown expert projection: {projection}")
    start,count=shard_range(tensor.shape[dim],size,rank)
    return tensor.narrow(dim,start,count).contiguous()


RECURRENT_DENSE_PLAN = ShardPlan(
    "recurrent_dense", DENSE_ATTENTION_PLAN.divisible_fields+("linear_num_key_heads","linear_num_value_heads"),
    ("hidden_size","head_dim","linear_key_head_dim","linear_value_head_dim"),
)
MOE_PLAN = ShardPlan(
    "moe_intermediate", DENSE_ATTENTION_PLAN.divisible_fields+("moe_intermediate_size",),
    ("num_experts","num_experts_per_tok"),
)


RECURRENT_MOE_PLAN = ShardPlan(
    "recurrent_moe_intermediate", MOE_PLAN.divisible_fields+("linear_num_key_heads","linear_num_value_heads"),
    ("hidden_size","num_experts","linear_key_head_dim","linear_value_head_dim"),
)
EAGLE_DRAFT_PLAN = SpecShardPlan(DENSE_ATTENTION_PLAN, requires_full_vocab=False)
