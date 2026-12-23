import os
import torch

import ixformer.inference.functions as ixf_ops

from ixformer.contrib.vllm_flash_attn import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)

from .base import BackendBase, VerifyAttentionPolicy


class CoreXBackend(BackendBase):

    name = "corex"
    dist_name = "nccl"
    supports_spec_graph = True
    supports_device_sampling_rng = True  # CUDA 兼容设备 RNG；Graph 不复用 CPU 噪声。
    supports_moe = True  # 专家前向用 BackendBase 的纯 torch 实现（可被 CUDA Graph 捕获）。
    supports_int8_dequant = True  # Quark int8 检查点加载期反量化（无 int8 算子）。
    # CoreX 4.4.0 实测未初始化 KV 池时 decode 输出出现 NaN；零初始化后恢复正常。
    # 具体是哪个未写入区域影响内核尚未定位，块复用和投机路径仍需进一步验证。
    zero_init_kv_cache = True

    def __init__(self):
        self.fused_ops = os.getenv("FLASHENGINE_COREX_FUSED_OPS", "compiled")
        if self.fused_ops not in ("compiled", "ixformer"):
            raise ValueError("FLASHENGINE_COREX_FUSED_OPS must be compiled/ixformer")
        if self.fused_ops == "ixformer":
            self._native_silu = ixf_ops.silu_and_mul
            self._native_rms = ixf_ops.rms_norm
        self.spec_verify_attention = os.getenv("FLASHENGINE_COREX_VERIFY_ATTENTION", "varlen")
        if self.spec_verify_attention not in ("varlen", "paged", "splitkv"):
            raise ValueError("FLASHENGINE_COREX_VERIFY_ATTENTION must be varlen/paged/splitkv")

    def normalize_config(self, config):
        # The IXFormer cached-attention ABI requires 16-token HND pages.
        if config.kvcache_block_size != 16:
            print(f"[FlashEngine] CoreX KV page adjusted: {config.kvcache_block_size} -> 16", flush=True)
            config.kvcache_block_size = 16

    def rms_norm(self, x, weight, eps):
        if self.fused_ops == "ixformer":
            out = torch.empty_like(x)
            self._native_rms(x.contiguous(), weight, output=out, eps=eps)
            return out
        return super().rms_norm(x, weight, eps)

    def silu_and_mul(self, x):
        if self.fused_ops == "ixformer":
            out = torch.empty((*x.shape[:-1], x.shape[-1]//2), dtype=x.dtype, device=x.device)
            self._native_silu(x.contiguous(), output=out)
            return out
        return super().silu_and_mul(x)

    def verify_policy(self, config):
        mode = self.spec_verify_attention
        if mode == "paged":
            # IXFormer flattens Q internally; the native PA kernel consumes
            # one length/table per query, and requires 16-token pages.
            if config.kvcache_block_size != 16:
                raise ValueError("IXFormer paged verify requires --block-size 16")
            return VerifyAttentionPolicy(
                kernel="ixformer_paged", per_query=True, device_expand=True,
                graph_pages=(config.max_model_len + 15) // 16,
                compact_eager_tables=True)
        if mode == "splitkv":
            return VerifyAttentionPolicy(kernel="corex_splitkv", context_ladder="2048,8192,32768")
        return VerifyAttentionPolicy(kernel="varlen")

    def verify_attention(self, q, k_cache, v_cache, context, scale):
        if context.spec_verify_kernel == "ixformer_paged":
            if (context.context_lens.numel() != q.shape[0]
                    or context.block_tables.shape[0] != q.shape[0]
                    or k_cache.shape[2] != 16):
                raise ValueError("IXFormer PA needs per-query metadata and 16-token HND pages")
            # The native wrapper chooses its own partition strategy.
            # Do not pass num_splits or broadcast request lengths to Q rows.
            out = flash_attn_with_kvcache(
                q.unsqueeze(1), k_cache, v_cache,
                cache_seqlens=context.context_lens,
                block_table=context.block_tables,
                max_context_len=context.max_seqlen_k,
                softmax_scale=scale, causal=True,
                use_cuda_graph=context.spec_verify_graph,
            )
            return out.reshape_as(q)
        if context.spec_verify_kernel == "corex_splitkv":
            from .paged_verify_triton import attention
            return attention(q, k_cache, v_cache, context, scale, hnd=True)
        return self.prefill_attention(q, k_cache, v_cache, context, scale)

    def runtime_info(self) -> dict[str, str]:
        return {
            "attention_backend": "IXFormer",
            "spec_verify_attention": self.spec_verify_attention,
            "graph_backend": "CUDA Graph compatibility layer",
            "kv_cache_layout": "HND",
            "fused_ops": f"IXFormer attention/KV + {self.fused_ops}",
        }

    def store_kvcache(
        self,
        key,
        value,
        k_cache,
        v_cache,
        slot_mapping,
    ):
        assert key.is_cuda
        assert value.is_cuda
        assert k_cache.is_cuda
        assert v_cache.is_cuda

        if slot_mapping.dtype != torch.long:
            slot_mapping = slot_mapping.to(torch.long)

        ixf_ops.reshape_and_cache_flash(
            key,
            value,
            k_cache,
            v_cache,
            slot_mapping,
            "auto",
            1.0,
            1.0,
        )

    def prefill_attention(
        self,
        q,
        k,
        v,
        context,
        scale,
    ):
        return flash_attn_varlen_func(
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

    def graph_slot_mapping_dtype(self):
        return torch.long

    def decode_attention(
        self,
        q,
        k_cache,
        v_cache,
        context,
        scale,
    ):
        return flash_attn_with_kvcache(
            q.unsqueeze(1),
            k_cache,
            v_cache,
            cache_seqlens=context.context_lens,
            block_table=context.block_tables,
            max_context_len=context.max_context_len,
            softmax_scale=scale,
            causal=True,
            use_cuda_graph=context.use_cuda_graph,
        )

    def get_kv_cache_shape(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
    ):
        return (
            2,
            num_layers,
            num_blocks,
            num_kv_heads,
            block_size,
            head_dim,
        )
