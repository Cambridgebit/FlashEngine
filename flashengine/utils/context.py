from dataclasses import dataclass
import torch


@dataclass(slots=True)
class Context:
    is_prefill: bool = False
    cu_seqlens_q: torch.Tensor | None = None
    cu_seqlens_k: torch.Tensor | None = None
    max_seqlen_q: int = 0
    max_seqlen_k: int = 0
    slot_mapping: torch.Tensor | None = None
    context_lens: torch.Tensor | None = None
    block_tables: torch.Tensor | None = None
    max_context_len: int | None = None
    use_cuda_graph: bool = False
    block_size: int = 0
    spec_verify_rows: int = 0
    spec_verify_kernel: str = ""
    spec_verify_graph: bool = False
    rope_cache_key: object | None = None
    rope_cos: torch.Tensor | None = None
    rope_sin: torch.Tensor | None = None
    host_seq_lens_q: torch.Tensor | None = None
    # decode 单步的主机侧位置（每序列的最后一个 token 位置）。310P 的 rope 单 token
    # eager 路径用它直接取主机已知位置的 cos/sin 表视图，避免设备读回；
    # 图模式仍由每桶的 positions 设备张量 gather（见 backends/ascend310p/graph.py）。
    host_positions: tuple[int, ...] | None = None
    # qlens/mask、展开后的 per-query PA 表）。这些量只由 set_context 传入的
    attn_scratch: dict | None = None
    prefill_cache_hit: bool = False
    prefix_cache_hit_blocks: int = 0
    prefill_query_tokens: int = 0
    prefix_reused_tokens: int = 0
    splitfuse_used: bool = False
    prefix_recomputed: bool = False
    gdn_state_slots: torch.Tensor | None = None
    gdn_has_initial: torch.Tensor | None = None
    gdn_state_mode: str = "final"
    gdn_carry_slots: torch.Tensor | None = None
    gdn_row_bases: tuple[int, ...] | None = None
    gdn_row_seg: int = 0
    gdn_host_slots: tuple[int, ...] | None = None
    gdn_host_initial: tuple[bool, ...] | None = None
    gdn_prefix_checkpoints: tuple[tuple[int, ...], ...] | None = None
    gdn_prefix_capture: object | None = None

_CONTEXT = Context()

def get_context():
    return _CONTEXT

def set_context(
    is_prefill,
    *,
    max_seqlen_q=0,
    max_seqlen_k=0,
    slot_mapping=None,
    context_lens=None,
    block_tables=None,
    cu_seqlens_q=None,
    cu_seqlens_k=None,
    max_context_len=None,
    use_cuda_graph=False,
    block_size=0,
    spec_verify_rows=0,
    spec_verify_kernel="",
    spec_verify_graph=False,
    host_seq_lens_q=None,
    host_positions=None,
    prefill_cache_hit=False,
    prefix_cache_hit_blocks=0,
    prefill_query_tokens=0,
    prefix_reused_tokens=0,
    prefix_recomputed=False,
):
    global _CONTEXT
    _CONTEXT = Context(
        is_prefill=is_prefill,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        slot_mapping=slot_mapping,
        context_lens=context_lens,
        block_tables=block_tables,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_context_len=max_context_len,
        use_cuda_graph=use_cuda_graph,
        block_size=block_size,
        spec_verify_rows=spec_verify_rows,
        spec_verify_kernel=spec_verify_kernel,
        spec_verify_graph=spec_verify_graph,
        host_seq_lens_q=host_seq_lens_q,
        host_positions=host_positions,
        prefill_cache_hit=prefill_cache_hit,
        prefix_cache_hit_blocks=prefix_cache_hit_blocks,
        prefill_query_tokens=prefill_query_tokens,
        prefix_reused_tokens=prefix_reused_tokens,
        prefix_recomputed=prefix_recomputed,
    )

def reset_context():
    global _CONTEXT
    _CONTEXT = Context()
