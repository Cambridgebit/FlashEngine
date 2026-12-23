import os

import triton
import triton.language as tl

from .base import BackendBase, VerifyAttentionPolicy


@triton.jit
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    idx = tl.program_id(0)

    slot = tl.load(slot_mapping_ptr + idx)

    if slot == -1:
        return

    key_offsets = idx * key_stride + tl.arange(0, D)
    value_offsets = idx * value_stride + tl.arange(0, D)

    key = tl.load(key_ptr + key_offsets)
    value = tl.load(value_ptr + value_offsets)

    cache_offsets = slot * D + tl.arange(0, D)

    tl.store(k_cache_ptr + cache_offsets, key)
    tl.store(v_cache_ptr + cache_offsets, value)


class CUDABackend(BackendBase):

    name = "cuda"
    supports_spec_graph = True
    supports_device_sampling_rng = True
    supports_greedy_graph_variants = True
    supports_async_prefix_snapshots = True
    supports_flashinfer_verify_sampler = True
    supports_graph_timing = True
    supports_moe = True  # 专家前向用 BackendBase 的纯 torch 实现（可被 CUDA Graph 捕获）。
    supports_int8_dequant = True  # Quark int8 检查点加载期反量化（无 int8 算子）。

    def __init__(self):
        self.gdn_backend = os.getenv("FLASHENGINE_CUDA_GDN", "auto").lower()
        if self.gdn_backend not in ("auto", "torch", "triton"):
            raise ValueError("FLASHENGINE_CUDA_GDN 必须为 auto、torch 或 triton")
        self.supports_fused_gdn = self.gdn_backend != "torch"
        self.supports_fused_qwen35_norm = self.supports_fused_gdn
        self.supports_device_state_commit = self.supports_fused_gdn
        self.supports_fused_gdn_prefill = self.supports_fused_gdn and os.getenv("FLASHENGINE_CUDA_GDN_PREFILL", "1") != "0"
        self.attention_backend = os.getenv("FLASHENGINE_CUDA_ATTENTION", "flash_attn").lower()
        if self.attention_backend not in ("flash_attn", "flashinfer"):
            raise ValueError("FLASHENGINE_CUDA_ATTENTION 必须为 flash_attn 或 flashinfer")
        self.flashinfer = None
        if self.attention_backend == "flashinfer":
            from .flashinfer import FlashInferAttention

            self.flashinfer = FlashInferAttention()
            # 投机图在图内改变上下文；FlashInfer 的 CPU plan 尚未接入整轮图。
            self.supports_spec_graph = False
            # FlashInfer + 新 prefill 累加顺序的 BF16 位等尚未全过，auto 保留参考式。
            if os.getenv("FLASHENGINE_CUDA_GDN_PREFILL") is None:
                self.supports_fused_gdn_prefill = False
        else:
            from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

            self._varlen = flash_attn_varlen_func
            self._with_kvcache = flash_attn_with_kvcache
        self.decode_kernel = os.getenv("FLASHENGINE_CUDA_DECODE_ATTENTION", "varlen")
        if self.decode_kernel not in ("cached", "varlen"):
            raise ValueError("FLASHENGINE_CUDA_DECODE_ATTENTION must be cached/varlen")
        self.fused_ops = os.getenv("FLASHENGINE_CUDA_FUSED_OPS", "compiled")
        if self.fused_ops not in ("compiled", "flashinfer"):
            raise ValueError("FLASHENGINE_CUDA_FUSED_OPS must be compiled/flashinfer")
        if self.fused_ops == "flashinfer":
            from flashinfer.activation import silu_and_mul
            from flashinfer.norm import rmsnorm
            self._native_silu = silu_and_mul
            self._native_rms = rmsnorm
        self.spec_verify_attention = os.getenv("FLASHENGINE_CUDA_VERIFY_ATTENTION", "splitkv")
        if self.spec_verify_attention not in ("splitkv", "varlen"):
            raise ValueError("FLASHENGINE_CUDA_VERIFY_ATTENTION must be splitkv/varlen")
        self.supports_spec_multiquery_verify = (
            self.flashinfer is None and self.spec_verify_attention == "splitkv")
        self.spec_verify_split_threshold = 2048
        draft_attn = os.getenv("FLASHENGINE_CUDA_DFLASH_ATTENTION", "auto")
        if draft_attn not in ("auto", "sdpa", "flash_attn"):
            raise ValueError("FLASHENGINE_CUDA_DFLASH_ATTENTION 必须为 auto、sdpa 或 flash_attn")
        self.supports_dflash_dense_varlen = self.flashinfer is None and draft_attn != "sdpa"
        self.supports_dflash_ring_attention = self.supports_dflash_dense_varlen
        self.dflash_ring_kernel = os.getenv("FLASHENGINE_CUDA_DFLASH_RING_KERNEL", "pack")
        if self.dflash_ring_kernel not in ("pack", "direct", "gather"):
            raise ValueError("FLASHENGINE_CUDA_DFLASH_RING_KERNEL must be pack/direct/gather")
        if self.dflash_ring_kernel == "gather":
            self.supports_dflash_ring_attention = False
        if draft_attn == "flash_attn" and self.flashinfer is not None:
            raise ValueError("FlashInfer 模式当前不能强制使用 FlashAttention 草稿内核")

    def runtime_info(self):
        info = super().runtime_info()
        info["attention_backend"] = self.attention_backend
        info["decode_kernel"] = self.decode_kernel if self.flashinfer is None else "flashinfer"
        info["fused_ops"] = self.fused_ops
        info["spec_verify_attention"] = (
            "paged split-KV (long context)" if self.supports_spec_multiquery_verify
            else self.attention_backend)
        info["gdn_backend"] = "triton recurrent" if self.supports_fused_gdn else "torch reference"
        info["gdn_prefill"] = "triton recurrent" if self.supports_fused_gdn_prefill else "torch chunk reference"
        info["dflash_backend"] = "dense-KV/FlashAttention GQA" if self.supports_dflash_dense_varlen else "dense-KV/SDPA"
        if self.flashinfer is not None:
            info["attention_kernel"] = "FlashInfer fa2 (NHD, tensor cores)"
            info["spec_graph"] = "disabled: eager spec with CPU plan"
        return info

    def gdn_recurrent(self, *args, **kwargs):
        from .cuda_gdn import recurrent
        return recurrent(*args, **kwargs)

    def qwen35_norm(self, *args, **kwargs):
        from .cuda_gdn import norm
        return norm(*args, **kwargs)

    def gdn_conv(self, *args, **kwargs):
        from .cuda_gdn import conv
        return conv(*args, **kwargs)

    def gdn_commit(self, *args, **kwargs):
        from .cuda_gdn import commit
        return commit(*args, **kwargs)

    def dflash_dense_attention(self, *args, **kwargs):
        if kwargs.get("ring_slots") is not None and self.dflash_ring_kernel == "direct":
            from .cuda_dflash_ring import attention
            return attention(*args, **kwargs)
        from .cuda_dflash import attention
        return attention(self._varlen, *args, **kwargs)

    def create_decode_graph_executor(self, plan):
        if self.flashinfer is not None:
            from .flashinfer import FlashInferDecodeGraphRunner

            return FlashInferDecodeGraphRunner(plan, self.flashinfer)
        return None

    def shutdown(self):
        if self.flashinfer is not None:
            self.flashinfer.close()
        super().shutdown()

    def validate_config(self, config) -> None:
        if self.flashinfer is not None:
            if config.tensor_parallel_size != 1:
                raise NotImplementedError("FlashInfer 注意力适配当前要求 tensor_parallel_size=1")
            if config.spec_model and not config.enforce_eager:
                print("[FlashEngine] FlashInfer 投机解码使用 eager；整轮投机图尚未接入。", flush=True)
        elif config.kvcache_block_size % 256:
            raise ValueError(
                "CUDA flash-attn paged KV requires block_size to be a power "
                "of two and a multiple of 256 (256, 512, 1024, ...)."
            )

    def graph_capture_block(self, num_blocks: int) -> int:
        return 0

    def graph_capture_context_len(self) -> int:
        return 1

    def store_kvcache(
        self,
        key,
        value,
        k_cache,
        v_cache,
        slot_mapping,
    ):
        N, num_heads, head_dim = key.shape
        D = num_heads * head_dim
        assert key.stride(-1) == 1 and value.stride(-1) == 1
        assert key.stride(1) == head_dim and value.stride(1) == head_dim
        assert k_cache.stride(1) == D and v_cache.stride(1) == D
        assert slot_mapping.numel() == N
        store_kvcache_kernel[(N,)](
            key,
            key.stride(0),
            value,
            value.stride(0),
            k_cache,
            v_cache,
            slot_mapping,
            D,
        )

    def verify_policy(self, config):
        split = self.supports_spec_multiquery_verify and config.spec_is_block_draft
        return VerifyAttentionPolicy(
            kernel="splitkv" if split else ("flashinfer" if self.flashinfer is not None else "varlen"),
            context_ladder=str(self.spec_verify_split_threshold) if split else None,
            greedy_buckets=split,
        )

    def verify_attention(self, q, k, v, context, scale):
        if (context.spec_verify_kernel == "splitkv" and context.spec_verify_rows
                and context.max_seqlen_k > self.spec_verify_split_threshold):
            # The current verification rows were already written to paged KV.
            # FA2's cache API uses bottom-right causal alignment, identical
            # to varlen. Split the long KV axis rather than launching a
            # low-occupancy prefill kernel for a handful of query rows.
            rows = context.spec_verify_rows
            batch = context.context_lens.numel()
            out = self._with_kvcache(
                q.reshape(batch, rows, *q.shape[1:]), k, v,
                cache_seqlens=context.context_lens,
                block_table=context.block_tables, softmax_scale=scale,
                causal=True, num_splits=8)
            return out.reshape_as(q)
        return self.prefill_attention(q, k, v, context, scale)

    def prefill_attention(
        self,
        q,
        k,
        v,
        context,
        scale,
    ):
        if self.flashinfer is not None:
            return self.flashinfer.prefill(q, k, v, context, scale)
        return self._varlen(
            q,
            k,
            v,
            max_seqlen_q=context.max_seqlen_q,
            cu_seqlens_q=context.cu_seqlens_q,
            max_seqlen_k=context.max_seqlen_k,
            cu_seqlens_k=context.cu_seqlens_k,
            softmax_scale=scale,
            causal=True,
            block_table=context.block_tables,
        )

    def rms_norm(self, x, weight, eps):
        if self.fused_ops == "flashinfer":
            return self._native_rms(x.contiguous(), weight, eps=eps)
        return super().rms_norm(x, weight, eps)

    def silu_and_mul(self, x):
        if self.fused_ops == "flashinfer":
            return self._native_silu(x.contiguous())
        return super().silu_and_mul(x)

    def decode_attention(
        self,
        q,
        k_cache,
        v_cache,
        context,
        scale,
    ):
        if self.flashinfer is not None:
            return self.flashinfer.decode(q, k_cache, v_cache, context, scale)
        if context.use_cuda_graph and self.decode_kernel == "varlen":
            if context.cu_seqlens_q is None or context.cu_seqlens_k is None:
                raise RuntimeError(
                    "CUDA Graph decode requires cumulative KV-length metadata"
                )
            return self._varlen(
                q,
                k_cache,
                v_cache,
                cu_seqlens_q=context.cu_seqlens_q,
                cu_seqlens_k=context.cu_seqlens_k,
                max_seqlen_q=1,
                max_seqlen_k=context.max_context_len,
                softmax_scale=scale,
                causal=True,
                block_table=context.block_tables,
            )
        return self._with_kvcache(
            q.unsqueeze(1),
            k_cache,
            v_cache,
            cache_seqlens=context.context_lens,
            block_table=context.block_tables,
            softmax_scale=scale,
            causal=True,
        )
