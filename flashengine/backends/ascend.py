"""Ascend 310P（Atlas 300I / 200I）后端装配、设备生命周期与 RoPE。"""

import os
import time
from collections import OrderedDict
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from flashengine.backends.ascend310p import common as _ascend_common
from flashengine.backends.ascend310p.attention import Ascend310PAttentionMixin
from flashengine.backends.ascend310p.common import (
    _ROPE_BUFFER_CACHE_BYTES, _acl_format_nz, _host_positions_kwarg,
    _is_capturing, _lru_get, _lru_put, _tensor_bytes, _torch_npu,
)
from flashengine.backends.ascend310p.moe import Ascend310PMoEMixin
from flashengine.backends.ascend310p.quant import Ascend310PQuantMixin
from flashengine.backends.base import BackendBase


class Ascend310PBackend(
    Ascend310PAttentionMixin, Ascend310PMoEMixin, Ascend310PQuantMixin, BackendBase,
):

    name = "ascend310p"
    dist_name = "hccl"
    from flashengine.parallel.policy import ASCEND_PARALLEL_POLICY as parallel_policy
    supports_spec = True
    supports_spec_graph = True
    supports_prefix_cache_attn = False
    supports_native_decode_graph = True
    supports_early_tp_workers = True
    supports_early_target_optimize = True
    supports_decode_linear_tuning = True
    supports_w8a8sc = True
    supports_paged_context_attn = True
    supports_splitfuse = False
    supports_moe = True
    supports_w8a8 = True
    device_name = "npu"
    default_dtype = torch.float16
    graph_sample_default = False
    spec_graph_try_default = True
    # Different speculative batch buckets can replay in any order. Sharing the
    # 310P graph pool can invalidate paged-attention buffers across buckets.
    share_spec_graph_pool = False
    # 310P 的 D2H 同步拷贝在块边界上会拖慢 prefill；快照留在设备侧做 D2D。
    prefix_snapshots_on_device = True

    def gdn_causal_conv1d(self, inputs, weight):
        # 310P 用静态短卷积展开，避免数千组 depthwise Conv1d 的算子约束。
        # fp16→fp32 转换一次做整张（逐抽头 cast 位等，省 kernel-1 次小算子）；
        # 权重同样一次转 fp32 再逐抽头取列。长 prefill 用 addcmul_ 合并乘加，
        # 短 decode 序列保持原表达式（图内实测更快）；两者数值逐位一致。
        kernel = weight.shape[-1]
        length = inputs.shape[-1] - kernel + 1
        x = inputs.float()
        w = weight[:, 0, :].float()  # [C, K]
        out = x[:, :, :length] * w[:, 0][None, :, None]
        if length >= 128:
            for offset in range(1, kernel):
                out.addcmul_(x[:, :, offset:offset + length], w[:, offset][None, :, None])
        else:
            for offset in range(1, kernel):
                out = out + x[:, :, offset:offset + length] * w[:, offset][None, :, None]
        return out.to(inputs.dtype)

    def normalize_config(self, config) -> None:
        model = config.model_config
        head_dim = getattr(model, "head_dim", model.hidden_size // model.num_attention_heads)
        size = int(config.kvcache_block_size)
        # 硬约束只有两条：16 的整数倍（分页算子按 16 行对齐）与
        # block_size * head_dim <= 16384（NZ 页大小上限）。都满足就尊重调用方
        # 的显式取值——BS=1 的 Agent 负载把页调小（16）能显著减少尾块碎片；
        # 不满足（例如默认 256）才回落到与 head_dim 匹配的 preferred。
        max_size = min(128, 16384 // head_dim) if head_dim else 0
        if size % 16 == 0 and size <= max_size:
            if size not in (64, 128):
                print(
                    "[FlashEngine] Ascend 310P KV-cache block size = "
                    f"{size} (explicit; head_dim={head_dim}, max {max_size}).",
                    flush=True,
                )
        else:
            preferred = 64 if head_dim > 128 else 128
            print(
                "[FlashEngine] Ascend 310P KV-cache block size adjusted: "
                f"{size} -> {preferred}; head_dim={head_dim}.",
                flush=True,
            )
            config.kvcache_block_size = preferred
        # Legacy attention indexes at most 4096 KV pages. Keep the requested
        # page size when it covers the window and grow it only when necessary.
        if self._splitfuse_v2 is None and self._splitfuse_legacy is not None:
            size = config.kvcache_block_size
            required = (config.max_model_len + 4096 * 16 - 1) // (4096 * 16) * 16
            if required > max_size:
                raise ValueError(
                    f"Ascend 310P legacy attention cannot cover {config.max_model_len} tokens "
                    f"with head_dim={head_dim} and at most 4096 KV pages.")
            if size < required:
                print(f"[FlashEngine] Ascend 310P legacy attention: KV page size "
                      f"{size} -> {required} for {config.max_model_len} tokens.", flush=True)
                config.kvcache_block_size = required
        # prefill 输出缓冲只保留一张「最大预算」的，避免按 token 数累积。
        self._prefill_out_rows = max(
            1, min(int(config.max_num_batched_tokens), int(config.max_model_len)))

    def validate_config(self, config) -> None:
        model = config.model_config
        from flashengine.parallel.sharding import validate_registered_tp
        validate_registered_tp(config, self.parallel_policy)
        head_dim = getattr(model, "head_dim", None)
        if head_dim is None:
            head_dim = model.hidden_size // model.num_attention_heads
        if config.kvcache_block_size > 128 or config.kvcache_block_size * head_dim > 128 * 128:
            raise ValueError(
                "Ascend 310P paged attention requires block_size in 16..128 and "
                f"block_size * head_dim <= 16384; got {config.kvcache_block_size} * {head_dim}."
            )
        if config.is_moe and model.hidden_size % 16:
            # npu_moe_init_routing_v2 要求激活末维 16 对齐（对齐 vLLM-Ascend 310P
            # token_dispatcher 的断言），否则运行期报错难定位——启动即拒绝。
            raise ValueError(
                "Ascend 310P MoE requires hidden_size aligned to 16 for "
                f"npu_moe_init_routing_v2; got hidden_size={model.hidden_size}."
            )

    def __init__(self):
        tn = _torch_npu()
        self._setup_runtime()
        self._nz_mask = OrderedDict()
        self._nd_mask = OrderedDict()
        self._dflash_mask = OrderedDict()
        self._splitfuse_mask = {}
        self._decode_out = OrderedDict()
        # prefill 输出用一张最大预算缓冲；decode 输出按桶固定，均不淘汰。
        self._prefill_out = {}
        self._prefill_out_rows = 0
        self._prefill_out_retired = []
        # 图捕获期引用过的 buffer key：地址已固化进 NPUGraph，永不淘汰。
        self._nz_mask_pinned = set()
        self._nd_mask_pinned = set()
        self._dflash_mask_pinned = set()
        self._rope_apply_pinned = set()
        self._rope_cache = {}
        self._rope_apply_cache = OrderedDict()
        # cos|sin 半分配对的预展开表（按 (data_ptr, device, dtype) 复用）。
        self._rope_full_tables = {}
        # ---- 单行 decode 线性算子与 greedy 归约位置（默认值 = 主项目原行为）----
        self.linear_backend = os.getenv(
            "LITEQ_DECODE_LINEAR_BACKEND", "functional").strip().lower()
        if self.linear_backend not in {"selective", "functional"}:
            raise ValueError(
                "LITEQ_DECODE_LINEAR_BACKEND 必须是 selective 或 functional，"
                f"收到 {self.linear_backend!r}"
            )
        if (self.linear_backend == "selective"
                and not callable(getattr(tn, "npu_linear", None))):
            print(
                "[FlashEngine] torch_npu.npu_linear 不可用，selective Linear "
                "回退 functional。",
                flush=True,
            )
            self.linear_backend = "functional"
        self.greedy_backend = os.getenv(
            "LITEQ_GREEDY_BACKEND", "npu").strip().lower()
        if self.greedy_backend not in {"npu", "cpu"}:
            raise ValueError(
                "LITEQ_GREEDY_BACKEND 必须是 npu 或 cpu，"
                f"收到 {self.greedy_backend!r}"
            )
        # validate_model_decode 的结论（{"checked": False} = 未做候选算子切换）。
        self.linear_validation = {"checked": False}
        # vllm_ascend 的 unquantized_gemm 在后台线程导入（见 _start_vllm_gemm_import），
        # 这里只登记未解析状态，首次 linear()/runtime_info() 时再惰性取算子。
        self._unquantized_gemm = None
        self._gemm_op_resolved = False
        self._splitfuse_v2 = getattr(tn, "_npu_paged_attention_splitfuse_v2", None)
        self._splitfuse_legacy = getattr(tn, "_npu_paged_attention_splitfuse", None)
        self.supports_splitfuse = (
            self._splitfuse_v2 is not None or self._splitfuse_legacy is not None
        )
        verify_mode = os.getenv("FLASHENGINE_310P_VERIFY_ATTENTION", "auto").lower()
        if verify_mode not in ("auto", "splitfuse", "pa"):
            raise ValueError("FLASHENGINE_310P_VERIFY_ATTENTION must be auto/splitfuse/pa")
        if verify_mode == "splitfuse" and self._splitfuse_v2 is None:
            raise RuntimeError("Multi-query verify requires SplitFuse v2")
        self.spec_verify_attention = verify_mode
        self.supports_spec_multiquery_verify = (
            verify_mode != "pa" and self._splitfuse_v2 is not None)
        dflash_paged_flag = os.getenv(
            "FLASHENGINE_310P_DFLASH_PAGED", "auto").strip().lower()
        if dflash_paged_flag not in {"auto", "1", "true", "on", "0", "false", "off"}:
            raise ValueError(
                "FLASHENGINE_310P_DFLASH_PAGED must be auto/1/0, got "
                + dflash_paged_flag
            )
        force_paged = dflash_paged_flag in {"1", "true", "on"}
        disable_paged = dflash_paged_flag in {"0", "false", "off"}
        if force_paged and not self.supports_splitfuse:
            raise RuntimeError(
                "FLASHENGINE_310P_DFLASH_PAGED=1 requires "
                "_npu_paged_attention_splitfuse(_v2)"
            )
        self.supports_dflash_paged = self.supports_splitfuse and not disable_paged
        self.supports_dflash_paged_mask = (
            self.supports_dflash_paged and self._splitfuse_legacy is not None
        )
        self._compressed_mask_supported = (
            hasattr(tn, "_npu_flash_attention_v3")
            and hasattr(tn, "_npu_paged_attention_splitfuse_v2")
        )
        requested_flash = os.getenv("FLASHENGINE_310P_FLASH_OP", "auto").lower()
        if requested_flash not in ("auto", "v3", "legacy"):
            raise ValueError(
                "FLASHENGINE_310P_FLASH_OP must be auto/v3/legacy, got "
                + requested_flash)
        selected_flash = (
            "v3" if requested_flash == "auto" and self._compressed_mask_supported
            else "legacy" if requested_flash == "auto"
            else requested_flash
        )
        splitfuse = (
            "v2" if self._splitfuse_v2 is not None
            else "legacy" if self._splitfuse_legacy is not None
            else "off"
        )
        rope = (
            "apply_rotary" if hasattr(tn, "npu_apply_rotary_pos_emb")
            else "rotary_embedding" if hasattr(tn, "_npu_rotary_embedding")
            else "torch"
        )
        self._runtime_info = {
            "attention_backend": (
                f"torch-npu (flash={selected_flash}, splitfuse={splitfuse})"
            ),
            "graph_backend": "NPUGraph/ACLGraph",
            "kv_cache_layout": "FRACTAL_NZ",
            "fused_ops": (
                f"RMSNorm, AddRMSNorm, SwiGLU, RoPE={rope}, "
                "Linear/LM-head weights=FRACTAL_NZ, "
                "GEMM={gemm}"  # 首次 runtime_info() 时解析（vllm 在后台导入）
            ),
            "dflash_backend": (
                f"paged-KV/SplitFuse-{splitfuse}" if self.supports_dflash_paged
                else "dense-KV/SDPA-fallback"
            ),
        }

    def runtime_info(self) -> dict[str, str]:
        info = dict(self._runtime_info)
        gemm = ("vllm.unquantized_gemm" if self._gemm_op() is not None
                else "torch-fallback")
        info["fused_ops"] = info["fused_ops"].format(gemm=gemm)
        nd_bytes = sum(_tensor_bytes(v) for v in self._nd_mask.values())
        nz_bytes = sum(_tensor_bytes(v) for v in self._nz_mask.values())
        info["mask_cache"] = (
            f"nd={len(self._nd_mask)}({nd_bytes >> 20}MiB), "
            f"nz={len(self._nz_mask)}({nz_bytes >> 20}MiB)"
        )
        info["decode_linear_backend"] = self.linear_backend
        info["greedy_backend"] = self.greedy_backend
        info["linear_validation"] = self._linear_validation_text()
        return info

    def _linear_validation_text(self) -> str:
        """linear_validation 的单行摘要（运行摘要/日志用，明细见 self.linear_validation）。"""
        if not self.linear_validation.get("checked"):
            return "not_checked"
        return "passed" if self.linear_validation.get("passed") else "functional_fallback"

    def _gemm_op(self):
        """取 vllm_ascend 的 unquantized_gemm（后台导入完成后解析一次）。"""
        if not self._gemm_op_resolved:
            thread = _ascend_common._vllm_import_thread
            if thread is not None:
                thread.join(timeout=120)
            vllm_ops = getattr(torch.ops, "vllm", None)
            self._unquantized_gemm = (
                getattr(vllm_ops, "unquantized_gemm", None)
                if vllm_ops is not None else None
            )
            self._gemm_op_resolved = True
        return self._unquantized_gemm

    def linear(self, x, weight, bias=None):
        gemm = self._gemm_op()
        if gemm is not None:
            return gemm(x, weight, bias)
        return F.linear(x, weight, bias)

    def linear_for_role(self, x, weight, bias=None, role: str = "generic"):
        """selective：仅非 Prefill 的单行 QKV/O/Down 走 npu_linear。

        Gate-Up、LM Head、多行输入与草稿模型一律保留 functional，避免把 310P
        的私有格式边界（ND/NZ）扩散到别的形状；未开 selective 时与 linear()
        逐位等价。所有条件都必须是主机侧可知的静态量，才能在图内安全分叉。
        """
        from flashengine.utils.context import get_context

        if (self.linear_backend == "selective" and role in {"qkv", "o", "down"}
                and not get_context().is_prefill and x.ndim == 2
                and x.shape[0] == 1 and x.dtype == torch.float16):
            return _torch_npu().npu_linear(x, weight, bias)
        return self.linear(x, weight, bias)

    def greedy_tokens(self, logits) -> list[int]:
        """CPU 路径只搬运原 FP16 logits，省掉设备侧 argmax 与一次同步。"""
        if self.greedy_backend == "cpu":
            return logits.detach().cpu().argmax(dim=-1).tolist()
        return super().greedy_tokens(logits)

    def _prepare_rope_tables(self, cache):
        """把 cos|sin 半分配对的表一次展开成 full（供前后各层与各步复用）。

        apply_rotary_pos_emb 的 half 语义要求 full cos/sin（前半段重复一遍），
        旧实现每步 index_select 后再 chunk+cat；预展开后只剩一次 gather，
        eager 单 token 更能直接用主机位置取行视图、连 gather 都省掉。
        """
        key = (cache.data_ptr(), str(cache.device), cache.dtype)
        tables = self._rope_full_tables.get(key)
        if tables is None:
            half_cos, half_sin = cache.chunk(2, dim=-1)
            tables = (
                torch.cat((half_cos, half_cos), dim=-1),
                torch.cat((half_sin, half_sin), dim=-1),
            )
            self._rope_full_tables[key] = tables
        return tables

    @torch.inference_mode()
    def validate_model_decode(self, model, config) -> dict:
        """selective Linear 的数值守卫：dummy 块上跑单行 decode，与 functional 对比。

        只用 reserve_dummy_kv_block 保留的最后一块（不被任何序列使用）写 KV，
        因此可以在真实服务开始前安全执行。比较不通过就地回退 functional，把结论
        留在 self.linear_validation / runtime_info() 里，不把未验证的算子带进图。
        """
        self.linear_validation = {"checked": False, "backend": self.linear_backend}
        if self.linear_backend != "selective":
            return dict(self.linear_validation)
        try:
            from flashengine.validation import compare_logits
        except ImportError as exc:
            # 缺少数值比较模块时不冒险：selective 只在验证通过后才允许启用。
            self.linear_backend = "functional"
            self.linear_validation = {
                "checked": False, "backend": "functional",
                "fallback_reason": f"validation 模块不可用：{exc}",
            }
            print(
                "[FlashEngine] 无法导入 flashengine.validation，selective Linear "
                "回退 functional。",
                flush=True,
            )
            return dict(self.linear_validation)
        if not self.reserve_dummy_kv_block():
            self.linear_backend = "functional"
            self.linear_validation = {
                "checked": False, "backend": "functional",
                "fallback_reason": "没有保留的 dummy KV 块，拒绝在真实块上验算",
            }
            return dict(self.linear_validation)

        from flashengine.utils.context import reset_context, set_context

        device = self.device_name
        try:
            device = next(model.parameters()).device
        except Exception:
            pass
        block = int(config.num_kvcache_blocks) - 1
        block_size = int(config.kvcache_block_size)
        ids = torch.ones((1,), dtype=torch.int64, device=device)
        positions = torch.zeros((1,), dtype=torch.int64, device=device)
        slots = torch.full((1,), block * block_size, dtype=torch.int32, device=device)
        context_lens = torch.ones((1,), dtype=torch.int32, device=device)
        block_tables = torch.full((1, 1), block, dtype=torch.int32, device=device)
        extra = _host_positions_kwarg((0,))

        def forward():
            set_context(
                False,
                slot_mapping=slots,
                context_lens=context_lens,
                block_tables=block_tables,
                block_size=block_size,
                max_context_len=int(config.max_model_len),
                **extra,
            )
            hidden = model(ids, positions)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            return model.compute_logits(hidden)

        try:
            # compare_logits 内部统一转 CPU float32 再比，这里只传张量。
            self.linear_backend = "functional"
            reference = forward()
            self.linear_backend = "selective"
            candidate = forward()
            metrics = compare_logits(reference, candidate)
            self.linear_validation = {
                "checked": True, "backend": "selective", "passed": True,
                **metrics,
            }
        except Exception as exc:
            # 守卫是可选增强：无论是数值不达标还是 dummy 前向本身不可用，都回到
            # 主项目现状（functional）继续启动，绝不让候选算子把引擎拖崩。
            self.linear_backend = "functional"
            self.linear_validation = {
                "checked": True, "backend": "functional", "passed": False,
                "fallback_reason": f"{type(exc).__name__}: {exc}",
            }
            print(
                "[FlashEngine] selective Linear 数值守卫未通过（或 dummy 单行 decode "
                f"前向不可用），回退 functional：{exc}",
                flush=True,
            )
        finally:
            reset_context()
        print(f"[FlashEngine] FP16_LINEAR_VALIDATION {self.linear_validation}",
              flush=True)
        return dict(self.linear_validation)



    # ---- MoE（Qwen3-30B-A3B）算子 ----
    # 对齐 vLLM-Ascend _310p/fused_moe：gating_top_k_softmax（fp16 ND，单次 ≤1024
    # token 分块）→ mor_init_routing_v2 → grouped_matmul + swiglu → token_unpermute。
    _MOE_GATING_MAX_TOKENS = 1024






    # ---- W8A8 int8 量化（对齐 vLLM-Ascend 310P w8a8_static / w8a8_dynamic）----








    def _setup_runtime(self):
        _prof = os.environ.get("FLASHENGINE_STARTUP_PROFILE", "0") == "1"
        _t0 = time.perf_counter()
        npu_config = getattr(torch.npu, "config", None)
        if npu_config is not None and hasattr(npu_config, "allow_internal_format"):
            try:
                # FLASHENGINE_310P_INTERNAL_FORMAT=0 关闭内部格式传播（默认开）。
                # w8a8 MoE 在 310P 上曾因算子内部选 NZ 输入触发 QuantBatchMatmulV3
                # tiling 的 aicore 异常；该开关用于验证/规避。
                enabled = os.getenv("FLASHENGINE_310P_INTERNAL_FORMAT", "1") != "0"
                npu_config.allow_internal_format = enabled
            except Exception as exc:
                print(f"[FlashEngine] 310P: allow_internal_format failed: {exc}", flush=True)
        _t1 = time.perf_counter()
        set_compile_mode = getattr(torch.npu, "set_compile_mode", None)
        if set_compile_mode is not None:
            try:
                # 仍需调用 set_compile_mode(false) 下发 ACL_OP_JIT_COMPILE=disable。
                # 仅设 PTA 的 jitCompileInit 虽让 is_jit_compile_false() 返回 True，
                # 但 ACL 侧后续 npu_format_cast/算子仍会触发 TBE JIT 编译（卡死）。
                set_compile_mode(jit_compile=False)
            except Exception as exc:
                print(f"[FlashEngine] 310P: set_compile_mode failed: {exc}", flush=True)
        _t2 = time.perf_counter()
        # 不要改 torch.npu.conv/matmul.allow_hf32：310P 驱动（24.1.rc4）只在
        # 默认下发值 "10" 下接受 ACL_ALLOW_HF32，改成 "00"（关 HF32）反而让
        # _npu_init 返回 500001。本机实测：默认值 + 不在设备初始化前做
        # host-mapped（pinned）分配 = 可以正常 set_device；需要时用
        # FLASHENGINE_PIN_MEMORY=0 关掉锁页。
        set_option = getattr(torch.npu, "set_option", None)
        if set_option is not None:
            try:
                set_option({"NPU_FUZZY_COMPILE_BLACKLIST": "ReduceNansum"})
            except Exception as exc:
                print(f"[FlashEngine] 310P: set_option failed: {exc}", flush=True)
        _t3 = time.perf_counter()
        if _prof:
            print(
                "[FlashEngine] Ascend setup breakdown: "
                f"allow_internal_format={(_t1 - _t0) * 1000:.1f}ms "
                f"set_compile_mode={(_t2 - _t1) * 1000:.1f}ms "
                f"set_option={(_t3 - _t2) * 1000:.1f}ms",
                flush=True,
            )

    def set_device(self, rank):
        # 若 flashengine.npu_bootstrap 已在进程启动时做过一次干净初始化，
        # 这里就不要再调 set_device：第二次进入 torch_npu 的 _npu_init 会
        # 重新下发 ACL_ALLOW_HF32 并失败（详见该模块说明）。
        from flashengine.npu_bootstrap import npu_device_initialized

        if npu_device_initialized() == rank:
            return
        torch.npu.set_device(rank)

    def synchronize(self):
        torch.npu.synchronize()

    def empty_cache(self):
        torch.npu.empty_cache()

    def release_engine(self):
        """模型卸载不终止进程级 NPU 运行时，以便 Triton 再次加载。"""
        self.synchronize()
        for cache in (self._nz_mask, self._nd_mask, self._dflash_mask, self._splitfuse_mask,
                      self._decode_out, self._prefill_out, self._rope_cache,
                      self._rope_apply_cache, self._rope_full_tables):
            cache.clear()
        self._prefill_out_retired.clear()
        for name in ("_draft_window_mask_keys", "_spec_verify_qlens",
                     "_dflash_legacy_mask_templates"):
            cache = getattr(self, name, None)
            if cache is not None:
                cache.clear()
        for pinned in (self._nz_mask_pinned, self._nd_mask_pinned,
                       self._dflash_mask_pinned, self._rope_apply_pinned):
            pinned.clear()
        self.empty_cache()

    def shutdown(self):
        try:
            self.synchronize()
        finally:
            self.empty_cache()
        try:
            import torch_npu
            npu_shutdown = getattr(torch_npu, "_npu_shutdown", None)
            if callable(npu_shutdown):
                npu_shutdown()
            else:
                print(
                    "[FlashEngine] Warning: torch_npu._npu_shutdown is unavailable; "
                    "the NPU runtime will be released by its interpreter-exit hook.",
                    flush=True,
                )
        except Exception as exc:
            print(f"[FlashEngine] Warning: NPU runtime shutdown failed: {exc}", flush=True)

    def mem_get_info(self):
        mode = os.getenv("FLASHENGINE_310P_MEMORY_SOURCE", "auto")
        if mode not in ("auto", "device", "host"):
            raise ValueError("FLASHENGINE_310P_MEMORY_SOURCE must be auto/device/host")
        device_info = None
        if mode != "host":
            try:
                device_info = torch.npu.mem_get_info()
            except (RuntimeError, AttributeError, NotImplementedError):
                if mode == "device":
                    raise
        if mode == "device":
            return device_info
        try:
            info = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    k, v = line.split(":", 1)
                    info[k.strip()] = int(v.split()[0]) * 1024
            host_total = info["MemTotal"]
            # Unified memory reports a total comparable to MemTotal; reclaimable
            # file cache is usable there. Discrete HBM must use the device quota.
            if device_info is None or abs(device_info[1]-host_total) <= host_total//10:
                total = host_total if device_info is None else device_info[1]
                return min(info["MemAvailable"], total), total
        except (OSError, KeyError, ValueError):
            if device_info is None:
                raise
        return device_info

    def memory_stats(self):
        return torch.npu.memory_stats()

    def reset_peak_memory_stats(self):
        torch.npu.reset_peak_memory_stats()

    def new_readback_event(self):
        return torch.npu.Event()

    def new_graph(self):
        return torch.npu.NPUGraph()

    def create_decode_graph_executor(self, plan):
        from flashengine.backends.ascend310p.graph import NPUGraphDecodeRunner

        # greedy 归约放在 CPU 时，图内 argmax 的结果没人用，改为图内只出 logits，
        # 由 greedy_tokens() 在图外读回归约——两处口径必须同一个开关，否则
        # try_run 会把图内 argmax 当成结果返回。
        # 词库约束要把 logits 交回主机加偏置，图内 argmax 会绕过掩码，必须同时关闭。
        return NPUGraphDecodeRunner(plan, capture_greedy=(
            self.greedy_backend == "npu" and not plan.config.enable_constraints
            and not plan.config.enable_path_constraints))

    def prefix_cache_disable_reason(self) -> str | None:
        if not self.supports_splitfuse:
            return "the runtime lacks paged-attention SplitFuse"
        return None


    @contextmanager
    def graph_ctx(self, graph, pool=None):
        kwargs = {}
        if pool is not None:
            kwargs["pool"] = pool
        with torch.npu.graph(graph, **kwargs):
            yield

    def graph_pool(self, graph):
        pool = getattr(graph, "pool", None)
        return pool() if callable(pool) else None

    def graph_pad_block(self, num_blocks: int) -> int:
        return num_blocks - 1

    def graph_pad_context_len(self) -> int:
        return 1

    def reserve_dummy_kv_block(self) -> bool:
        return True

    def graph_warmup_iters(self) -> int:
        return 3

    def allocate_kv_layers(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype,
        device,
    ):
        tn = _torch_npu()
        hidden = num_kv_heads * head_dim
        assert dtype == torch.float16, f"310P KV fp16 only, got {dtype}"
        assert head_dim % 16 == 0, f"310P NZ needs head_dim % 16 == 0, got {head_dim}"
        assert hidden % 16 == 0, f"310P NZ needs hidden % 16 == 0, got {hidden}"
        assert block_size % 16 == 0 and block_size <= 128, (
            f"310P paged attention needs block_size in {{64,128}}, got {block_size}"
        )
        assert block_size * head_dim <= 128 * 128, (
            f"310P paged attention needs block_size * head_dim <= 128*128, "
            f"got {block_size} * {head_dim}"
        )
        acl_format = _acl_format_nz()
        nz_shape = (num_blocks, hidden // 16, block_size, 16)
        layers = []
        for _ in range(num_layers):
            k_cache = tn.empty_with_format(
                size=nz_shape, dtype=dtype, device=device, acl_format=acl_format
            )
            v_cache = tn.empty_with_format(
                size=nz_shape, dtype=dtype, device=device, acl_format=acl_format
            )
            k_cache.zero_()
            v_cache.zero_()
            layers.append((k_cache, v_cache))
        return layers

    def store_kvcache(self, key, value, k_cache, v_cache, slot_mapping):
        tn = _torch_npu()
        slots = slot_mapping.reshape(-1).to(dtype=torch.int32).contiguous()
        tn._npu_reshape_and_cache(
            key=key.contiguous(),
            value=value.contiguous(),
            key_cache=k_cache,
            value_cache=v_cache,
            slot_indices=slots,
        )























    @staticmethod
    def rms_norm(x, weight, eps):
        x, _ = _torch_npu().npu_rms_norm(x, weight, eps)
        return x

    @staticmethod
    def add_rms_norm(x, residual, weight, eps):
        x, _, residual = _torch_npu().npu_add_rms_norm(x, residual, weight, eps)
        return x, residual

    @staticmethod
    def silu_and_mul(x):
        if x.shape[-1] % 32 == 0:
            return _torch_npu().npu_swiglu(x)
        h = x.shape[-1] // 2
        return F.silu(x[..., :h]) * x[..., h:]

    def rope(self, positions, q, k, cos_sin_cache):
        tn = _torch_npu()
        apply_op = getattr(tn, "npu_apply_rotary_pos_emb", None)
        rope_op = getattr(tn, "_npu_rotary_embedding", None)
        if apply_op is None and rope_op is None:
            return BackendBase.rope(positions, q, k, cos_sin_cache)

        q_shape, k_shape = q.shape, k.shape
        rotary_dim = q_shape[-1]
        cache = cos_sin_cache
        if cache.device != q.device or cache.dtype != q.dtype:
            cache_key = (cache.data_ptr(), str(q.device), q.dtype)
            converted = self._rope_cache.get(cache_key)
            if converted is None:
                converted = cache.to(device=q.device, dtype=q.dtype)
                self._rope_cache[cache_key] = converted
            cache = converted

        if apply_op is not None and rotary_dim in (64, 128):
            from flashengine.utils.context import get_context

            context = get_context()
            num_tokens = q_shape[0]
            # 单 token eager：位置主机已知，直接取预展开表的行视图（省掉一次
            # gather + 两次 buffer 拷贝）；图模式必须让设备 positions 决定位号，
            # 不能把某个主机位置烧进图，故只在非图、非捕获时启用。
            host_position = None
            if (not context.use_cuda_graph and not _is_capturing()
                    and num_tokens == 1):
                host_positions = getattr(context, "host_positions", None)
                if host_positions is not None and len(host_positions) == 1:
                    host_position = int(host_positions[0])
            forward_key = (
                cache.data_ptr(), positions.data_ptr(), num_tokens,
                rotary_dim, str(q.device), q.dtype, host_position,
            )
            if context.rope_cache_key != forward_key:
                cos_table, sin_table = self._prepare_rope_tables(cache)
                if host_position is not None and host_position < cos_table.shape[0]:
                    context.rope_cos = cos_table[
                        host_position:host_position + 1
                    ].view(1, num_tokens, 1, rotary_dim)
                    context.rope_sin = sin_table[
                        host_position:host_position + 1
                    ].view(1, num_tokens, 1, rotary_dim)
                    context.rope_cache_key = forward_key
                else:
                    cos = cos_table.index_select(0, positions)
                    sin = sin_table.index_select(0, positions)
                    buffer_key = (
                        cache.data_ptr(), num_tokens, rotary_dim,
                        str(q.device), q.dtype,
                    )
                    if _is_capturing() or context.use_cuda_graph:
                        self._rope_apply_pinned.add(buffer_key)
                    buffers = _lru_get(self._rope_apply_cache, buffer_key)
                    if buffers is None:
                        buffers = (
                            torch.empty(
                                (1, num_tokens, 1, rotary_dim),
                                dtype=q.dtype, device=q.device,
                            ),
                            torch.empty(
                                (1, num_tokens, 1, rotary_dim),
                                dtype=q.dtype, device=q.device,
                            ),
                        )
                        _lru_put(self._rope_apply_cache, buffer_key, buffers,
                                 _ROPE_BUFFER_CACHE_BYTES,
                                 pinned=self._rope_apply_pinned)
                    context.rope_cos, context.rope_sin = buffers
                    context.rope_cos.copy_(cos.contiguous().view_as(context.rope_cos))
                    context.rope_sin.copy_(sin.contiguous().view_as(context.rope_sin))
                    context.rope_cache_key = forward_key
            q4 = q.contiguous().view(1, num_tokens, -1, rotary_dim)
            k4 = k.contiguous().view(1, num_tokens, -1, rotary_dim)
            q4, k4 = apply_op(
                q4, k4, context.rope_cos, context.rope_sin, rotary_mode="half"
            )
            return q4.view(q_shape), k4.view(k_shape)

        if rope_op is None:
            return BackendBase.rope(positions, q, k, cos_sin_cache)
        q = q.contiguous().view(q_shape[0], -1)
        k = k.contiguous().view(k_shape[0], -1)
        rope_op(
            positions.contiguous(),
            q,
            k,
            rotary_dim,
            cache,
            True,
        )
        return q.view(q_shape), k.view(k_shape)
