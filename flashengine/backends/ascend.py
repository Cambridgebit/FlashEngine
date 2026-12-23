
import os
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from .base import BackendBase, VerifyAttentionPolicy
from flashengine.utils.pinned import PIN_MEMORY as _PIN_MEMORY

_npu = None
_vllm_import_thread = None

_COMPRESSED_MASK_SEQ_LEN = 2048
_MASK_TYPE_NORM_COMPRESS_SELF_ATTENTION = 3
_MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION = 5
_PAGED_ATTENTION_COMPRESSED_MASK_VALUE = -10000.0

# ---- 按长度缓存的掩码/缓冲上限（防止长测中随“见过的序列长度”无限累积） ----
# 310P 上每个新长度都会生成一份 O(L²) 因果掩码（L=20k、fp16 单份约 762MiB），
# 旧实现只增不减：长测里出现几十~几百个不同长度后可累积到数十 GB，把统存
# 池推到 90%+（停止/重启才归还）。策略：
#   1) 掩码长度按 _MASK_LEN_BUCKET 向上取整做键——因果掩码的左上角子矩阵性质
#      保证“更大的掩码”对更短序列完全等价（批量内多序列本就共用按最大长度
#      构造的掩码），取整只提高同桶复用、不改变数值；
#   2) 每个缓存池按字节做 LRU 上限，仅当超预算时淘汰最久未用项。
# 稳态命中率不受影响（同一批内 36 层复用同一份掩码），内存封顶为常量级。
_MASK_LEN_BUCKET = 1024
_MASK_CACHE_BYTES = 2 << 30            # _nd_mask / _nz_mask 每池上限 2 GiB
_DFLASH_MASK_CACHE_BYTES = 64 << 20    # 草稿 non-causal 掩码池上限
_ROPE_BUFFER_CACHE_BYTES = 64 << 20    # RoPE cos/sin 复用缓冲池上限


def _bucket_mask_len(max_seq_len: int) -> int:
    step = _MASK_LEN_BUCKET
    return max(step, ((max_seq_len + step - 1) // step) * step)


def _tensor_bytes(value) -> int:
    if isinstance(value, tuple):
        return sum(_tensor_bytes(item) for item in value)
    numel = getattr(value, "numel", None)
    if numel is None:
        return 0
    return value.numel() * value.element_size()


def _lru_get(cache: "OrderedDict", key):
    value = cache.get(key)
    if value is not None:
        cache.move_to_end(key)
    return value


def _is_capturing() -> bool:
    """当前是否处于图捕获（NPU 或 CUDA）。"""
    for mod in (getattr(torch, "npu", None), getattr(torch, "cuda", None)):
        fn = getattr(mod, "is_current_stream_capturing", None) if mod is not None else None
        if fn is None:
            continue
        try:
            if fn():
                return True
        except Exception:
            continue
    return False


def _lru_put(cache: "OrderedDict", key, value, max_bytes: int,
             pinned=None) -> None:
    cache[key] = value
    cache.move_to_end(key)
    # 捕获期不能同步设备，也不做淘汰：桶数有限，捕获结束后的正常调用再收缩。
    if _is_capturing():
        return
    total = sum(_tensor_bytes(item) for item in cache.values())
    dropped = []
    while total > max_bytes and len(cache) > 1:
        # 图捕获引用过的 buffer 地址已被烧进 NPUGraph，淘汰会让回放读写
        # 已释放/复用的显存（表现为固定 canary 从 OK 变成 !OK，随后整段
        # 乱码）。这类 key 永久钉住，只淘汰未参与捕获的 prefill 临时项。
        victim = next((k for k in cache if pinned is None or k not in pinned), None)
        if victim is None:
            break
        item = cache.pop(victim)
        total -= _tensor_bytes(item)
        dropped.append(item)
    if not dropped:
        return
    # 被淘汰的张量可能仍被尚未完成的异步算子引用。先保活到同步点，再释放；
    # 直接丢弃会让 NPU 缓存的显存被下一次分配复用。
    try:
        synchronize = getattr(getattr(torch, "npu", None), "synchronize", None)
        if synchronize is not None:
            synchronize()
    except Exception:
        pass
    dropped.clear()

_REQUIRED_OPS = (
    "_npu_reshape_and_cache",
    "_npu_paged_attention",
    "_npu_flash_attention",
    "npu_rms_norm",
    "npu_add_rms_norm",
    "npu_swiglu",
)


def _start_vllm_gemm_import():
    """后台线程导入 vllm_ascend，注册 torch.ops.vllm.unquantized_gemm。

    导入 vllm/vllm_ascend 全套在 310P 板上实测约 6s，同步执行会直接阻塞启动；
    放到后台与权重加载（20s 量级）重叠，GEMM 算子在首次使用时惰性解析。
    未安装 / 导入失败时静默回退 torch（与旧行为一致）；环境变量
    FLASHENGINE_VLLM_GEMM=0 可完全跳过该导入。
    """
    global _vllm_import_thread
    if _vllm_import_thread is not None:
        return _vllm_import_thread
    if os.environ.get("FLASHENGINE_VLLM_GEMM", "auto").strip().lower() in (
            "0", "off", "false"):
        return None

    def _load():
        try:
            import vllm_ascend.ops.linear  # noqa: F401
        except ImportError:
            pass
        except Exception as exc:  # noqa: BLE001 -- 仅是可选 GEMM，失败不影响引擎
            print("[FlashEngine] vllm_ascend GEMM import failed "
                  f"(falling back to torch): {exc}", flush=True)

    _vllm_import_thread = threading.Thread(
        target=_load, name="flashengine-vllm-gemm-import", daemon=True)
    _vllm_import_thread.start()
    return _vllm_import_thread


def _torch_npu():
    global _npu
    if _npu is None:
        try:
            import torch_npu
        except ImportError as e:
            raise RuntimeError(
                "missing torch_npu: ascend310p needs torch_npu/CANN "
                "(torch-npu==2.10.0.post4 / CANN 9.1.0)"
            ) from e
        missing = [op for op in _REQUIRED_OPS if not hasattr(torch_npu, op)]
        if missing:
            raise RuntimeError(
                "torch_npu missing required ops: " + ", ".join(missing)
                + " -- upgrade torch_npu/CANN (torch-npu==2.10.0.post4 / CANN 9.1.0)"
            )
        _start_vllm_gemm_import()
        _npu = torch_npu
    return _npu


def _acl_format_nz():
    tn = _torch_npu()
    acl_format = getattr(tn, "ACL_FORMAT_FRACTAL_NZ", 29)
    try:
        from torch_npu.utils import ACL_FORMAT_FRACTAL_NZ as acl_format
    except Exception:
        pass
    return acl_format


def _acl_format_nd():
    tn = _torch_npu()
    acl_format = getattr(tn, "ACL_FORMAT_ND", 2)
    try:
        from torch_npu.utils import ACL_FORMAT_ND as acl_format
    except Exception:
        pass
    return acl_format


def _host_positions_kwarg(host_positions):
    """host_positions 的 set_context 关键字（Context 尚未提供该字段时降级为空）。"""
    try:
        from dataclasses import fields

        from flashengine.utils.context import Context

        if any(field.name == "host_positions" for field in fields(Context)):
            return {"host_positions": host_positions}
    except Exception:
        pass
    return {}


# 模块名后缀 → 线性层用途标签（linear_for_role 的 selective 分派依据）。
_LINEAR_ROLE_BY_SUFFIX = {
    "qkv_proj": "qkv",
    "o_proj": "o",
    "down_proj": "down",
    "gate_up_proj": "gate_up",
}


class Ascend310PBackend(BackendBase):

    name = "ascend310p"
    dist_name = "hccl"
    from flashengine.parallel.policy import ASCEND_PARALLEL_POLICY as parallel_policy
    supports_spec = True
    supports_spec_graph = True
    supports_prefix_cache_attn = False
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
        _prof = os.environ.get("FLASHENGINE_STARTUP_PROFILE", "0") == "1"
        _t0 = time.perf_counter()
        tn = _torch_npu()
        _t1 = time.perf_counter()
        self._setup_runtime()
        _t2 = time.perf_counter()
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
        if verify_mode not in ("auto", "splitfuse", "pa", "splitkv", "legacy_grouped"):
            raise ValueError("FLASHENGINE_310P_VERIFY_ATTENTION must be auto/splitfuse/pa/splitkv/legacy_grouped")
        if verify_mode == "splitfuse" and self._splitfuse_v2 is None:
            raise RuntimeError("Multi-query verify requires SplitFuse v2")
        self.spec_verify_attention = verify_mode
        self.supports_spec_multiquery_verify = (
            verify_mode == "splitkv" or
            (verify_mode != "pa" and self._splitfuse_v2 is not None))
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
            thread = _vllm_import_thread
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

    def optimize_model_weights(self, model, decode_roles: bool = False) -> int:
        from flashengine.layers.embed_head import ParallelLMHead
        from flashengine.layers.linear import LinearBase

        tn = _torch_npu()
        acl_format = _acl_format_nz()
        converted = 0
        for name, module in model.named_modules():
            if isinstance(module, ParallelLMHead):
                weight = module.weight.detach()
                if weight.ndim >= 2 and min(weight.shape[-2:]) > 1:
                    module.weight_nz = tn.npu_format_cast(weight, acl_format)
                    converted += 1
                continue
            scheme = getattr(module, "quant_scheme_name", None)
            if scheme is not None:
                # W8A8 量化线性：int8 权重转置 + NZ、尺度展开、激活尺度预计算。
                self.prepare_quant_linear(module, scheme)
                converted += 1
                continue
            if isinstance(module, LinearBase):
                # 按模块名后缀打用途标签，供 linear_for_role 的 selective 分派；
                # 未开 decode_roles 时统一 generic（= 落后端默认路径）。
                module.linear_role = (
                    _LINEAR_ROLE_BY_SUFFIX.get(name.rsplit(".", 1)[-1], "generic")
                    if decode_roles else "generic"
                )
                weight = module.weight.data
                if (weight.dtype != torch.float32 and weight.ndim >= 2
                        and min(weight.shape[-2:]) > 1):
                    module.weight.data = tn.npu_format_cast(weight, acl_format)
                    converted += 1
        return converted

    def optimize_block_draft_weights(self, draft_model, target_lm_head) -> int:
        tn = _torch_npu()
        acl_format = _acl_format_nz()
        converted = 0
        fused = getattr(draft_model, "_fused_kv_weight", None)
        if fused is not None and fused.ndim == 2:
            draft_model._fused_kv_weight = tn.npu_format_cast(fused, acl_format)
            converted += 1
        markov = getattr(draft_model, "markov_head", None)
        if markov is not None:
            markov.markov_w2.weight_nz = tn.npu_format_cast(
                markov.markov_w2.weight, acl_format)
            converted += 1
        lm_weight = getattr(target_lm_head, "weight_nz", None)
        if draft_model.lm_head_weight is not target_lm_head.weight:
            draft_model.lm_head_weight_nz = tn.npu_format_cast(
                draft_model.lm_head_weight, acl_format)
            converted += 1
        elif lm_weight is not None:
            draft_model.lm_head_weight_nz = lm_weight
        return converted

    # ---- MoE（Qwen3-30B-A3B）算子 ----
    # 对齐 vLLM-Ascend _310p/fused_moe：gating_top_k_softmax（fp16 ND，单次 ≤1024
    # token 分块）→ mor_init_routing_v2 → grouped_matmul + swiglu → token_unpermute。
    _MOE_GATING_MAX_TOKENS = 1024

    def _require_moe_ops(self):
        if getattr(self, "_moe_ops_ok", False):
            return
        tn = _torch_npu()
        required = (
            "npu_moe_gating_top_k_softmax",
            "npu_moe_init_routing_v2",
            "npu_grouped_matmul",
            "npu_moe_token_unpermute",
        )
        missing = [op for op in required if not hasattr(tn, op)]
        if missing:
            raise RuntimeError(
                "ascend310p MoE requires torch_npu ops: " + ", ".join(missing)
                + " (upgrade torch_npu/CANN)."
            )
        self._moe_ops_ok = True

    def moe_router(self, router_logits, top_k: int, renormalize: bool):
        self._require_moe_ops()
        tn = _torch_npu()
        # npu_moe_gating_top_k_softmax 仅支持 fp16 + ND（gate 输出可能是 NZ）。
        logits = router_logits.to(torch.float16).contiguous()
        if logits.shape[0] > self._MOE_GATING_MAX_TOKENS:
            chunks = logits.split(self._MOE_GATING_MAX_TOKENS, dim=0)
            results = [tn.npu_moe_gating_top_k_softmax(c, k=top_k) for c in chunks]
            topk_weights = torch.cat([r[0] for r in results], dim=0)
            topk_ids = torch.cat([r[1] for r in results], dim=0)
        else:
            topk_weights, topk_ids, _ = tn.npu_moe_gating_top_k_softmax(logits, k=top_k)
        if renormalize:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True)
        return topk_weights.to(router_logits.dtype), topk_ids.to(torch.int32)

    def fused_moe(self, hidden_states, w13_weight, w2_weight, topk_weights, topk_ids,
                  w13_scale=None, w2_scale=None):
        self._require_moe_ops()
        if w13_scale is not None:
            return self._fused_moe_w8a8(
                hidden_states, w13_weight, w2_weight, topk_weights, topk_ids,
                w13_scale, w2_scale,
            )
        tn = _torch_npu()
        hidden_states = hidden_states.contiguous()
        num_tokens = hidden_states.shape[0]
        num_experts = w13_weight.shape[0]
        top_k = topk_ids.shape[-1]
        topk_weights = topk_weights.to(hidden_states.dtype)
        topk_ids = topk_ids.to(torch.int32)
        # 专家权重已在 optimize_moe_weights 里预转置为 [E, H, N] + NZ，故 gmm 不再转置。
        sorted_hs, expanded_row_idx, expert_tokens, _ = tn.npu_moe_init_routing_v2(
            hidden_states,
            topk_ids,
            active_num=num_tokens * top_k,
            expert_num=num_experts,
            drop_pad_mode=0,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
            row_idx_type=0,
        )
        group_list = expert_tokens.to(torch.int64)
        gate_up = tn.npu_grouped_matmul(
            x=[sorted_hs], weight=[w13_weight], split_item=2,
            group_list_type=0, group_type=0, group_list=group_list)[0]
        gate_up = tn.npu_swiglu(gate_up)
        projected = tn.npu_grouped_matmul(
            x=[gate_up], weight=[w2_weight], split_item=2,
            group_list_type=0, group_type=0, group_list=group_list)[0]
        return tn.npu_moe_token_unpermute(
            permuted_tokens=projected,
            sorted_indices=expanded_row_idx.abs(),
            probs=topk_weights,
        )

    def _fused_moe_w8a8(self, hidden_states, w13_weight, w2_weight,
                        topk_weights, topk_ids, w13_scale, w2_scale):
        """W8A8_DYNAMIC 专家前向：量化 grouped matmul + dequant（pertoken 激活量化）。"""
        tn = _torch_npu()
        if not hasattr(tn, "npu_quant_grouped_matmul_dequant"):
            raise RuntimeError(
                "W8A8 MoE requires torch_npu.npu_quant_grouped_matmul_dequant "
                "(upgrade torch_npu/CANN)."
            )
        hidden_states = hidden_states.contiguous()
        num_tokens = hidden_states.shape[0]
        num_experts = w13_weight.shape[0]
        top_k = topk_ids.shape[-1]
        topk_weights = topk_weights.to(hidden_states.dtype)
        topk_ids = topk_ids.to(torch.int32)
        sorted_hs, expanded_row_idx, expert_tokens, _ = tn.npu_moe_init_routing_v2(
            hidden_states,
            topk_ids,
            active_num=num_tokens * top_k,
            expert_num=num_experts,
            drop_pad_mode=0,
            active_expert_range=[0, num_experts],
            quant_mode=-1,
            row_idx_type=0,
        )
        # init_routing / swiglu 可能输出 FRACTAL_NZ 内部格式；分组量化矩阵乘
        # （内部 lower 到 QuantBatchMatmulV3）要求激活为 ND——否则 token 数 >1
        # 时 tiling 直接 aicore 异常（507015）。已是 ND 时为元数据操作。
        sorted_hs = tn.npu_format_cast(sorted_hs, _acl_format_nd())
        group_list = expert_tokens.to(torch.int64)
        gate_up = tn.npu_quant_grouped_matmul_dequant(
            x=sorted_hs, quantized_weight=w13_weight, weight_scale=w13_scale,
            group_list=group_list, quant_mode="pertoken")
        gate_up = tn.npu_swiglu(gate_up)
        gate_up = tn.npu_format_cast(gate_up, _acl_format_nd())
        projected = tn.npu_quant_grouped_matmul_dequant(
            x=gate_up, quantized_weight=w2_weight, weight_scale=w2_scale,
            group_list=group_list, quant_mode="pertoken")
        return tn.npu_moe_token_unpermute(
            permuted_tokens=projected,
            sorted_indices=expanded_row_idx.abs(),
            probs=topk_weights,
        )

    def optimize_moe_weights(self, model) -> int:
        """专家权重的 310P 后处理：fp16 = transpose+NZ；W8A8 = NZ 权重 + 尺度展平。"""
        tn = _torch_npu()
        acl_format = _acl_format_nz()
        converted = 0
        for module in model.modules():
            if not getattr(module, "is_moe_experts", False):
                continue
            if getattr(module, "quantized", False):
                module.w13_weight.data = tn.npu_format_cast(module.w13_weight.data, acl_format)
                module.w2_weight.data = tn.npu_format_cast(module.w2_weight.data, acl_format)
                module.w13_weight_scale.data = module.w13_weight_scale.data.reshape(
                    module.w13_weight_scale.shape[0], -1)
                module.w2_weight_scale.data = module.w2_weight_scale.data.reshape(
                    module.w2_weight_scale.shape[0], -1)
                module.w13_weight_offset.data = module.w13_weight_offset.data.reshape(
                    module.w13_weight_offset.shape[0], -1)
                module.w2_weight_offset.data = module.w2_weight_offset.data.reshape(
                    module.w2_weight_offset.shape[0], -1)
            else:
                w13 = module.w13_weight.data.transpose(1, 2).contiguous()
                module.w13_weight.data = tn.npu_format_cast(w13, acl_format)
                w2 = module.w2_weight.data.transpose(1, 2).contiguous()
                module.w2_weight.data = tn.npu_format_cast(w2, acl_format)
            converted += 2
        return converted

    # ---- W8A8 int8 量化（对齐 vLLM-Ascend 310P w8a8_static / w8a8_dynamic）----
    def prepare_quant_linear(self, module, scheme: str) -> None:
        tn = _torch_npu()
        acl_format = _acl_format_nz()
        if scheme == "W8A8":
            expanding = module.weight.data.shape[1]
            module.aclnn_input_scale = module.input_scale.data.repeat(expanding)
            module.aclnn_input_scale_reciprocal = 1.0 / module.aclnn_input_scale
            module.aclnn_input_offset = module.input_offset.data.repeat(expanding).to(
                module.aclnn_input_scale.dtype)
            module.weight.data = tn.npu_format_cast(
                module.weight.data, acl_format).transpose(0, 1)
            module.weight_scale.data = module.weight_scale.data.flatten()
            module.weight_offset.data = module.weight_offset.data.flatten()
            # npu_quant_matmul 的 int64 尺度必须由 npu_trans_quant_param 生成；
            # 直接位拼 float32 会引入偏差（长上下文会退化成重复 token）。
            module.aclnn_deq_scale = tn.npu_trans_quant_param(
                module.deq_scale.data.to(torch.float32))
        else:
            module.weight.data = tn.npu_format_cast(
                module.weight.data, acl_format).transpose(0, 1)
            module.weight_scale.data = module.weight_scale.data.flatten()
            module.weight_offset.data = module.weight_offset.data.flatten()

    def quant_linear_static(self, x, weight, deq_scale, quant_bias,
                            input_scale, input_scale_reciprocal, input_offset,
                            out_dtype, bias):
        tn = _torch_npu()
        # 前置融合算子（rms_norm/add_rms_norm 等）可能输出 FRACTAL_NZ 内部格式，
        # 而 npu_quant_matmul 的 x1 必须是 ND——否则图捕获/多批解码时
        # QuantBatchMatmulV3 tiling 直接 aicore 异常（507015，异步不可恢复）。
        # 已是 ND 时 npu_format_cast 为元数据操作。
        x = tn.npu_format_cast(x, _acl_format_nd())
        if x.dtype != torch.int8:
            x = tn.npu_quantize(
                x.contiguous(), input_scale_reciprocal, input_offset,
                torch.qint8, -1, False)
            # npu_quantize 的输出格式在图捕获期可能被判为 NZ 内部格式，而
            # npu_quant_matmul 的 x1 必须 ND（QuantBatchMatmulV3 tiling 拒绝）。
            x = tn.npu_format_cast(x, _acl_format_nd())
        return tn.npu_quant_matmul(
            x, weight, deq_scale, bias=quant_bias, output_dtype=out_dtype)

    def quant_linear_dynamic(self, x, weight, weight_scale, out_dtype, bias):
        tn = _torch_npu()
        # 同上：动态量化路径的激活同样须为 ND。
        x = tn.npu_format_cast(x, _acl_format_nd())
        quantized_x, pertoken_scale = tn.npu_dynamic_quant(x.contiguous())
        quantized_x = tn.npu_format_cast(quantized_x, _acl_format_nd())
        squeeze = False
        if pertoken_scale.dim() == 2:
            squeeze = True
            quantized_x = quantized_x.squeeze(dim=1)
            pertoken_scale = pertoken_scale.squeeze(dim=1)
        out = tn.npu_quant_matmul(
            quantized_x, weight, weight_scale,
            pertoken_scale=pertoken_scale, bias=bias, output_dtype=out_dtype)
        if squeeze:
            out = out.unsqueeze(dim=1)
        return out

    def _dflash_noncausal_mask(self, query_tokens: int, max_seq_len: int, device):
        cache = self._dflash_mask
        key = (query_tokens, max_seq_len, str(device), self._splitfuse_v2 is not None)
        if _is_capturing() or self._graph_context():
            self._dflash_mask_pinned.add(key)
        mask = _lru_get(cache, key)
        if mask is not None:
            return mask
        if self._splitfuse_v2 is not None:
            mask = torch.zeros(
                (_COMPRESSED_MASK_SEQ_LEN, _COMPRESSED_MASK_SEQ_LEN),
                dtype=torch.float16,
                device=device,
            )
        else:
            mask_nd = torch.zeros(
                (query_tokens, max_seq_len), dtype=torch.float16, device=device
            )
            mask = self._nd_to_nz_spec(mask_nd)
        _lru_put(cache, key, mask, _DFLASH_MASK_CACHE_BYTES,
                 pinned=self._dflash_mask_pinned)
        return mask

    def dflash_legacy_page_limit(self, page_size, causal, window):
        if not causal and window is None and self._splitfuse_v2 is not None:
            return None
        # Conservative bound for the legacy 310P kernel. The validated window
        # is independent of the model's positional limit and the size of its KV pool.
        return min(4096, 65536 // page_size)

    def prepare_dflash_paged_window(
        self, block_tables, lengths, rows, page_size, pad_block, causal, window,
        device, buffers=None, *, graph_pages=None,
    ):
        # Keep the first partial page and mask its expired keys per query row.
        # The query's RoPE positions still refer to the original logical sequence.
        limit = self.dflash_legacy_page_limit(page_size, causal, window)
        starts = (torch.zeros_like(lengths) if window is None else
                  (lengths - rows - window + 1).clamp_min(0) // page_size)
        rel_lengths = lengths - starts * page_size
        needed = (int(rel_lengths.max()) + page_size - 1) // page_size
        width_pages = needed if graph_pages is None else min(graph_pages, block_tables.size(1))
        if graph_pages is not None and window is not None:
            width_pages = min(width_pages, (window + rows + 2 * page_size - 3) // page_size)
        if (not 0 < needed <= width_pages <= limit
                or bool((lengths < rows).any())
                or bool((lengths > block_tables.size(1) * page_size).any())):
            raise ValueError(
                f"Invalid legacy DFlash metadata: need {needed} pages, "
                f"table width {width_pages}, limit {limit}, query rows {rows}"
            )
        cols = torch.arange(width_pages, device="cpu") + starts[:, None]
        valid_pages = (cols < block_tables.size(1)) & (
            (cols - starts[:, None]) * page_size < rel_lengths[:, None])
        table = block_tables.gather(1, cols.clamp_max(block_tables.size(1) - 1))
        table = table.masked_fill(~valid_pages, pad_block).to(torch.int32)
        width = width_pages * page_size
        static_mask = not causal and window is None
        mask_cache = getattr(self, "_draft_window_mask_keys", None)
        if mask_cache is None:
            mask_cache = self._draft_window_mask_keys = {}
        if static_mask:
            mask = (buffers[2] if buffers is not None else
                    self._dflash_noncausal_mask(lengths.numel() * rows, width, device))
        else:
            # 滑窗/因果 draft mask 只取决于相对长度；稳态上下文下相对长度仅按
            # page 周期重复。缓存已 cast 到设备 NZ 的模板，免去每轮 CPU 重建 +
            # H2D + npu_format_cast（310P 实测占 round host 元数据大头）。
            mask_key = (causal, window, width, rows, tuple(rel_lengths.tolist()))
            cached = mask_cache.get(id(buffers[2])) if buffers is not None else None
            same_mask = cached is not None and cached[0]() is buffers[2] and cached[1] == mask_key
            if same_mask:
                mask = buffers[2]
            else:
                templates = getattr(self, "_dflash_legacy_mask_templates", None)
                if templates is None:
                    templates = self._dflash_legacy_mask_templates = {}
                mask = templates.get(mask_key)
                if mask is None:
                    from flashengine.speculative.draft_ring import legacy_window_mask_nz
                    mask = self._cast_legacy_mask(
                        legacy_window_mask_nz(rel_lengths, rows, width, causal, window), device)
                    if len(templates) >= 64:
                        templates.clear()
                    templates[mask_key] = mask
        rel_lengths = rel_lengths.to(torch.int32)
        if buffers is None:
            return table.to(device), rel_lengths.to(device), (
                mask if static_mask else mask.clone())
        tables_npu, lengths_npu, mask_npu = buffers
        tables_npu.copy_(table)
        lengths_npu.copy_(rel_lengths)
        if not static_mask and not same_mask:
            mask_npu.copy_(mask)
        if not static_mask:
            import weakref
            # Drop dead graph buffers rather than retaining a growing id map.
            for key in [key for key, (ref, _) in mask_cache.items() if ref() is None]:
                mask_cache.pop(key, None)
            mask_cache[id(mask_npu)] = (weakref.ref(mask_npu), mask_key)
        return buffers

    def dflash_paged_attention(
        self,
        q,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        rows: int,
        scale: float,
        max_seq_len: int,
        mask=None,
    ):
        if not self.supports_dflash_paged:
            raise RuntimeError("310P DFlash paged attention requires SplitFuse")
        num_reqs = context_lens.numel()
        qlens = getattr(self, "_dflash_qlens", None)
        if qlens is None:
            self._dflash_qlens = {}
            qlens = self._dflash_qlens
        qkey = (num_reqs, rows)
        qlens_cpu = qlens.get(qkey)
        if qlens_cpu is None:
            qlens_cpu = torch.full(
                (num_reqs,), rows, dtype=torch.int32, device="cpu", pin_memory=_PIN_MEMORY
            )
            qlens[qkey] = qlens_cpu
        if block_tables.dtype != torch.int32 or context_lens.dtype != torch.int32:
            raise TypeError(
                "310P DFlash graph metadata must be preallocated as int32 "
                f"(block_tables={block_tables.dtype}, context_lens={context_lens.dtype})"
            )
        if not block_tables.is_contiguous() or not context_lens.is_contiguous():
            raise ValueError("310P DFlash graph metadata must be contiguous")
        use_v2 = mask is None and self._splitfuse_v2 is not None
        if mask is None:
            mask = self._dflash_noncausal_mask(q.shape[0], max_seq_len, q.device)
        return self._splitfuse_attention(q, k_cache, v_cache, block_tables,
                                         context_lens, qlens_cpu, scale, mask, use_v2)

    def _splitfuse_attention(self, q, k_cache, v_cache, tables, lengths, qlens,
                             scale, mask, compressed):
        tokens, heads, dim = q.shape
        out = self._get_decode_out(tokens, heads, dim, q.dtype, q.device)
        args = dict(query=q, key_cache=k_cache, value_cache=v_cache, mask=mask,
                    block_table=tables, seq_len=qlens, context_lens=lengths,
                    num_kv_heads=k_cache.shape[1] * 16 // dim, num_heads=heads,
                    scale_value=scale, out=out)
        if compressed:
            self._splitfuse_v2(**args, mask_type=_MASK_TYPE_NORM_COMPRESS_PAGED_ATTENTION)
        else:
            self._splitfuse_legacy(**args)
        return out

        if _prof:
            print(
                "[FlashEngine] Ascend backend init breakdown: "
                f"torch_npu={(_t1 - _t0) * 1000:.1f}ms "
                f"setup_runtime={(_t2 - _t1) * 1000:.1f}ms "
                f"total={(time.perf_counter() - _t0) * 1000:.1f}ms",
                flush=True,
            )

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

    def dense_noncausal_attention(self, q, k, v, mask, scale: float):
        scores = torch.matmul(q, k.transpose(-2, -1)) * scale
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        return torch.matmul(probs, v)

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

    def prefill_attention(self, q, k, v, context, scale):
        seq_lens = context.host_seq_lens_q
        if seq_lens is None:
            seq_lens = (context.cu_seqlens_q[1:] - context.cu_seqlens_q[:-1]).to(
                device="cpu", dtype=torch.int32
            )
        seq_lens = seq_lens.to(device="cpu", dtype=torch.int32).contiguous()
        real_tokens = q.shape[0]
        num_heads, head_dim = q.shape[-2], q.shape[-1]
        num_kv_heads = k.shape[-2]
        aligned = (real_tokens + 15) // 16 * 16
        if aligned != real_tokens:
            pad = aligned - real_tokens
            q_a = torch.zeros((aligned, num_heads, head_dim), dtype=q.dtype, device=q.device)
            k_a = torch.zeros((aligned, num_kv_heads, head_dim), dtype=k.dtype, device=k.device)
            v_a = torch.zeros((aligned, num_kv_heads, head_dim), dtype=v.dtype, device=v.device)
            q_a[:real_tokens].copy_(q)
            k_a[:real_tokens].copy_(k)
            v_a[:real_tokens].copy_(v)
            q, k, v = q_a, k_a, v_a
            seq_lens = seq_lens.clone()
            seq_lens[-1] += pad

        flash_op = os.getenv("FLASHENGINE_310P_FLASH_OP", "auto").lower()
        if flash_op not in {"auto", "v3", "atb_v2", "v2", "legacy"}:
            raise ValueError(
                "FLASHENGINE_310P_FLASH_OP must be auto/v3/atb_v2/v2/legacy, got "
                + flash_op
            )
        out = torch.empty((q.shape[0], num_heads, head_dim), dtype=q.dtype, device=q.device)
        if flash_op == "v3" or (flash_op == "auto" and self._compressed_mask_supported):
            self._flash_v3(q, k, v, seq_lens, scale, num_heads, num_kv_heads, out)
        elif flash_op in {"atb_v2", "v2"}:
            self._flash_v2(q, k, v, seq_lens, scale, num_heads, num_kv_heads, out)
        else:
            self._flash_legacy(q, k, v, seq_lens, context, scale, num_heads, num_kv_heads, out)
        return out[:real_tokens]

    def _forward_meta(self, context, kind, build):
        scratch = context.attn_scratch
        if scratch is None:
            scratch = context.attn_scratch = {}
        item = scratch.get(kind)
        if item is None:
            item = scratch[kind] = build()
        return item

    def verify_policy(self, config):
        from flashengine.speculative.graph_policy import ascend_graph_page_budget
        block = config.spec_is_block_draft
        if self.spec_verify_attention == "legacy_grouped":
            if (self._splitfuse_legacy is None or self._splitfuse_v2 is not None
                    or self.name != "ascend310p" or config.tensor_parallel_size != 1
                    or config.max_num_seqs != 1 or config.spec_method != "dflash"
                    or config.spec_num_tokens != 15 or config.enforce_eager
                    or getattr(config, "enable_path_constraints", False)
                    or getattr(config, "enable_constraints", False)
                    or getattr(config, "enable_lora", False)
                    or getattr(config, "lora_modules", None)):
                raise ValueError("legacy_grouped requires legacy-only 310P, TP1, single-sequence DFlash k=15, graph and no constraints/LoRA")
            pages = ascend_graph_page_budget(
                config.max_model_len, config.kvcache_block_size, legacy=True,
                override=os.getenv("FLASHENGINE_310P_SPEC_GRAPH_MAX_CONTEXT"))
            if pages * config.kvcache_block_size > 65536:
                raise ValueError("legacy_grouped requires target span <= 65536 tokens")
            return VerifyAttentionPolicy(kernel="legacy_grouped", per_query=False,
                                         graph_pages=pages, pad_cumulative=True)
        splitkv = getattr(self, "spec_verify_attention", "auto") == "splitkv"
        if splitkv and getattr(config, "spec_model", None) and not block:
            raise ValueError("310P Split-KV currently requires DFlash/DSpark")
        splitkv = splitkv and block
        # Auto 优先使用多 query SplitFuse-v2 验证（TP>1 同样适用：TP 只切 KV
        # head，各 rank 共享 request 级 block table/context lens，避免 per-query
        # PA 在长上下文下把 KV 重复读 16 份）。运行时没有 SplitFuse-v2、或显式
        # 指定 FLASHENGINE_310P_VERIFY_ATTENTION=pa 时，才回退逐 query PA。
        multi = block and self.supports_spec_multiquery_verify
        pages = (ascend_graph_page_budget(
            config.max_model_len, config.kvcache_block_size, legacy=not multi,
            override=os.getenv("FLASHENGINE_310P_SPEC_GRAPH_MAX_CONTEXT"))
            if block else None)
        return VerifyAttentionPolicy(
            kernel="splitkv" if splitkv else ("splitfuse" if multi else "pa"),
            per_query=not multi, device_expand=block and not multi,
            graph_pages=pages, compact_eager_tables=True,
            pad_cumulative=block,
        )

    def verify_attention(self, q, k_cache, v_cache, context, scale):
        if context.spec_verify_kernel == "legacy_grouped":
            if not context.spec_verify_graph or q.shape[0] != 16:
                raise RuntimeError("legacy_grouped requires true 16-row graph verification")
            table, lengths, qlens, mask = self._legacy_grouped_verify_buffers
            return self._splitfuse_attention(
                q, k_cache, v_cache, table, lengths, qlens, scale, mask, False)
        if context.spec_verify_kernel == "splitkv":
            from .ascend310p.splitkv import attention
            return attention(q, k_cache, v_cache, context, scale)
        if context.spec_verify_kernel == "splitfuse":
            return self._spec_verify_splitfuse(q, k_cache, v_cache, context, scale)
        # Legacy PA consumes one full-history causal length and page table
        # per query. Expansion is prepared once per round by the runner.
        return self._run_paged_attention(
            q, k_cache, v_cache, context.block_tables,
            context.context_lens.contiguous(), scale)

    def prepare_legacy_grouped_verify(self, pages, block_size, pad_block, device, seq=None):
        from flashengine.speculative.draft_ring import (
            extend_legacy_window_mask_nz, legacy_window_mask_nz,
        )
        total = 16 if seq is None else len(seq) + 15
        used = (total + block_size - 1) // block_size
        if not 0 < used <= pages or (seq is not None and len(seq.block_table) < used):
            raise RuntimeError("legacy_grouped cannot represent the complete target KV history")
        span = (pages * block_size + 1023) // 1024 * 1024
        host = torch.full((1, pages), pad_block, dtype=torch.int32, device="cpu")
        if seq is not None:
            host[0, :used] = torch.tensor(seq.block_table[:used], dtype=torch.int32, device="cpu")
        lengths = torch.tensor([total], dtype=torch.int32, device="cpu")
        buffers = getattr(self, "_legacy_grouped_verify_buffers", None)
        host_mask = getattr(self, "_legacy_grouped_verify_host_mask", None)
        prev_total = getattr(self, "_legacy_grouped_verify_mask_total", None)
        prev_span = getattr(self, "_legacy_grouped_verify_mask_span", None)
        if host_mask is None or prev_total is None or prev_span != span:
            host_mask = legacy_window_mask_nz(lengths, 16, span, True, None)
        elif prev_total != total and not extend_legacy_window_mask_nz(
                host_mask, prev_total, total):
            host_mask = legacy_window_mask_nz(lengths, 16, span, True, None)
        self._legacy_grouped_verify_host_mask = host_mask
        self._legacy_grouped_verify_mask_total = total
        self._legacy_grouped_verify_mask_span = span
        if buffers is None:
            qlens = torch.tensor([16], dtype=torch.int32, device="cpu")
            self._legacy_grouped_verify_buffers = (
                host.to(device), lengths.to(device), qlens,
                self._cast_legacy_mask(host_mask, device),
            )
        else:
            table, context_lens, _, nz = buffers
            table.copy_(host)
            context_lens.copy_(lengths)
            nz.copy_(host_mask)

    def _spec_verify_splitfuse(self, q, k_cache, v_cache, context, scale):
        # Target Verify is causal and uses full history, never the draft ring.
        # CPU qlengths are fixed per graph bucket; dynamic KV lengths and
        # block tables are device tensors with stable graph addresses.
        rows = context.spec_verify_rows
        lengths = context.context_lens
        tables = context.block_tables
        batch = lengths.numel()
        if (rows <= 0 or batch * rows != q.shape[0] or tables.shape[0] != batch
                or lengths.dtype != torch.int32 or tables.dtype != torch.int32
                or not lengths.is_contiguous() or not tables.is_contiguous()):
            raise ValueError("Invalid fixed-width 310P target verify metadata")
        cache = getattr(self, "_spec_verify_qlens", None)
        if cache is None:
            cache = self._spec_verify_qlens = {}
        key = (batch, rows)
        if key not in cache:
            cache[key] = torch.full((batch,), rows, dtype=torch.int32, device="cpu")
        return self._splitfuse_attention(
            q, k_cache, v_cache, tables, lengths, cache[key], scale,
            self._compressed_splitfuse_mask(q.device), True)

    def paged_context_attention(self, q, k_cache, v_cache, context, scale):
        cl = context.context_lens
        bt = context.block_tables
        if (cl is not None and bt is not None
                and cl.shape[0] == q.shape[0] and bt.shape[0] == q.shape[0]):
            if cl.dtype != torch.int32:
                cl = cl.to(dtype=torch.int32)
            return self._run_paged_attention(q, k_cache, v_cache, bt, cl.contiguous(), scale)
        if self.supports_splitfuse:
            context.splitfuse_used = True
            return self._run_splitfuse(q, k_cache, v_cache, context, scale)
        block_table, context_lens = self._forward_meta(
            context, "expanded_pa_meta",
            lambda: self._build_expanded_pa_meta(context, q))
        return self._run_paged_attention(q, k_cache, v_cache, block_table, context_lens, scale)

    def _build_expanded_pa_meta(self, context, q):
        bt = context.block_tables
        n = bt.shape[0]
        qlens = context.cu_seqlens_q[1:] - context.cu_seqlens_q[:-1]
        if q.shape[0] % n or not bool(torch.all(qlens == qlens[0]).item()):
            raise RuntimeError(
                "310P variable-length paged prefill requires "
                "_npu_paged_attention_splitfuse(_v2)"
            )
        rows = int(qlens[0].item())
        seq_ids, j = self._paged_expand_ids(n, rows, q.device)
        kv_lens = (context.cu_seqlens_k[1:] - context.cu_seqlens_k[:-1]).to(dtype=torch.int32)
        context_lens = (kv_lens[seq_ids] - rows + j + 1).to(torch.int32).clamp_min_(1).contiguous()
        return bt.index_select(0, seq_ids).contiguous(), context_lens

    def _run_splitfuse(self, q, k_cache, v_cache, context, scale):
        qlens, lengths, tables = self._forward_meta(
            context, "splitfuse_meta",
            lambda: self._build_splitfuse_meta(context, q.device))
        compressed = self._splitfuse_v2 is not None
        mask = (self._compressed_splitfuse_mask(q.device) if compressed else
                self._forward_meta(context, "splitfuse_legacy_mask",
                    lambda: self._build_splitfuse_legacy_mask(qlens, lengths)))
        return self._splitfuse_attention(q, k_cache, v_cache, tables, lengths,
                                         qlens, scale, mask, compressed)

    def _build_splitfuse_meta(self, context, device):
        qlens = (context.cu_seqlens_q[1:] - context.cu_seqlens_q[:-1]).to(
            device="cpu", dtype=torch.int32
        ).contiguous()
        context_lens = (context.cu_seqlens_k[1:] - context.cu_seqlens_k[:-1]).to(
            device=device, dtype=torch.int32, non_blocking=True
        ).contiguous()
        tables = context.block_tables
        if self._splitfuse_v2 is None:
            # The scheduler reserves the entire prompt, but only the pages up
            # to this prefill chunk's end are addressable by the legacy kernel.
            width = (context.max_seqlen_k + context.block_size - 1) // context.block_size
            tables = tables[:, :width]
        return qlens, context_lens, tables.to(dtype=torch.int32).contiguous()

    def _build_splitfuse_legacy_mask(self, qlens, context_lens):
        qlens_list = qlens.tolist()
        context_lens_list = context_lens.to(device="cpu").tolist()
        positions = torch.tensor([
            pos
            for qlen, context_len in zip(qlens_list, context_lens_list)
            for pos in range(context_len - qlen, context_len)
        ], dtype=torch.int32, device="cpu")
        width = _bucket_mask_len(max(context_lens_list))
        from flashengine.speculative.draft_ring import legacy_mask_nz
        return self._cast_legacy_mask(legacy_mask_nz(positions, width), context_lens.device)

    def _cast_legacy_mask(self, mask, device):
        if torch.device(device).type == "cpu":
            return mask.to(device)
        return _torch_npu().npu_format_cast(mask.to(device), _acl_format_nz())

    def _paged_expand_ids(self, n, rows, device):
        cache = getattr(self, '_pa_expand', None)
        if cache is None:
            self._pa_expand = {}
            cache = self._pa_expand
        key = (n, rows, str(device))
        hit = cache.get(key)
        if hit is None:
            seq_ids = torch.arange(n, device=device, dtype=torch.int64).repeat_interleave(rows)
            j = torch.arange(rows, device=device, dtype=torch.int32).repeat(n)
            hit = (seq_ids, j)
            cache[key] = hit
        return hit

    def decode_attention(self, q, k_cache, v_cache, context, scale):
        out = self._run_paged_attention(
            q, k_cache, v_cache, context.block_tables, context.context_lens, scale,
        )
        return out.unsqueeze(1)

    def _run_paged_attention(self, q, k_cache, v_cache, block_table, context_lens, scale):
        tn = _torch_npu()
        bs, num_heads, head_dim = q.shape
        hidden = k_cache.shape[1] * 16
        num_kv_heads = hidden // head_dim
        out = self._get_decode_out(bs, num_heads, head_dim, q.dtype, q.device)
        from flashengine.backends.ascend310p.aclgraph_attn import (
            capture_paged_attention,
            is_attn_capturing,
            supports_pa_graph_update,
        )
        if is_attn_capturing() and supports_pa_graph_update():
            capture_paged_attention(
                query=q,
                key_cache=k_cache,
                value_cache=v_cache,
                num_kv_heads=num_kv_heads,
                num_heads=num_heads,
                scale=scale,
                block_table=block_table,
                context_lens=context_lens,
                out=out,
            )
            return out
        tn._npu_paged_attention(
            query=q,
            key_cache=k_cache,
            value_cache=v_cache,
            num_kv_heads=num_kv_heads,
            num_heads=num_heads,
            scale_value=scale,
            block_table=block_table,
            context_lens=context_lens,
            out=out,
        )
        return out

    def _get_decode_out(self, bs, num_heads, head_dim, dtype, device):
        from flashengine.utils.context import get_context
        context = get_context()
        if context.is_prefill:
            # prefill 不参与 decode 图捕获：所有层共用一张最大预算缓冲。
            # 输出被 o_proj 消费后才进入下一层，流顺序保证不会提前覆盖。
            key = (num_heads, head_dim, dtype, str(device))
            rows = max(int(bs), self._prefill_out_rows)
            buf = self._prefill_out.get(key)
            if buf is None or buf.shape[0] < rows:
                old = buf
                buf = torch.empty((rows, num_heads, head_dim),
                                  dtype=dtype, device=device)
                self._prefill_out[key] = buf
                if old is not None:
                    # 极端情况下扩容：旧缓冲可能仍在 in-flight，保活到同步点。
                    self._prefill_out_retired.append(old)
            return buf[:bs]

        # decode：每个图桶/并发数一张固定缓冲，地址会被 NPUGraph 捕获，
        # 因此只增不减，绝不淘汰。桶数由 max_num_seqs 决定，天然有界。
        key = (bs, num_heads, head_dim, dtype, str(device))
        buf = self._decode_out.get(key)
        if buf is None:
            buf = torch.empty((bs, num_heads, head_dim), dtype=dtype, device=device)
            self._decode_out[key] = buf
        return buf

    def _causal_mask_nz(self, max_seq_len, device):
        seq_len = _bucket_mask_len(max_seq_len)
        if _is_capturing() or self._graph_context():
            self._nz_mask_pinned.add(seq_len)
        cached = _lru_get(self._nz_mask, seq_len)
        if cached is not None:
            return cached
        tn = _torch_npu()
        aligned = (seq_len + 15) // 16 * 16
        mask_nd = torch.zeros((aligned, aligned), dtype=torch.float16, device=device)
        upper = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )
        mask_nd[:seq_len, :seq_len].masked_fill_(upper, float("-inf"))
        mask = mask_nd.reshape(1, aligned, aligned // 16, 16).permute(0, 2, 1, 3).contiguous()
        mask = tn.npu_format_cast(mask, _acl_format_nz())
        _lru_put(self._nz_mask, seq_len, mask, _MASK_CACHE_BYTES,
                 pinned=self._nz_mask_pinned)
        return mask

    def _graph_context(self) -> bool:
        from flashengine.utils.context import get_context
        return bool(get_context().use_cuda_graph)

    def _causal_mask_nd(self, max_seq_len, device):
        seq_len = _bucket_mask_len(max_seq_len)
        if _is_capturing() or self._graph_context():
            self._nd_mask_pinned.add(seq_len)
        cached = _lru_get(self._nd_mask, seq_len)
        if cached is not None:
            return cached
        mask = torch.zeros((seq_len, seq_len), dtype=torch.float16, device=device)
        upper = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=device),
            diagonal=1,
        )
        mask.masked_fill_(upper, float("-inf"))
        _lru_put(self._nd_mask, seq_len, mask, _MASK_CACHE_BYTES,
                 pinned=self._nd_mask_pinned)
        return mask

    def _compressed_splitfuse_mask(self, device):
        key = str(device)
        cached = self._splitfuse_mask.get(key)
        if cached is None:
            cached = torch.triu(
                torch.ones(
                    (_COMPRESSED_MASK_SEQ_LEN, _COMPRESSED_MASK_SEQ_LEN),
                    dtype=torch.float16,
                    device=device,
                ),
                diagonal=1,
            ).mul_(_PAGED_ATTENTION_COMPRESSED_MASK_VALUE)
            self._splitfuse_mask[key] = cached
        return cached

    @staticmethod
    def _nd_to_nz_spec(mask):
        rows, cols = mask.shape
        rows_aligned = (rows + 15) // 16 * 16
        cols_aligned = (cols + 15) // 16 * 16
        padded = torch.zeros(
            (1, rows_aligned, cols_aligned), dtype=mask.dtype, device=mask.device
        )
        padded[0, :rows, :cols].copy_(mask)
        nz = padded.reshape(1, rows_aligned, cols_aligned // 16, 16)
        nz = nz.permute(0, 2, 1, 3).contiguous()
        return _torch_npu().npu_format_cast(nz, _acl_format_nz())

    def _flash_legacy(self, q, k, v, seq_lens, context, scale, num_heads, num_kv_heads, out):
        tn = _torch_npu()
        max_seq_len = max(
            int(context.max_context_len or 0),
            int(context.max_seqlen_k or 0),
            int(seq_lens.max().item()),
        )
        tn._npu_flash_attention(
            query=q,
            key=k,
            value=v,
            mask=self._causal_mask_nz(max_seq_len, q.device),
            seq_len=seq_lens,
            scale_value=scale,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            out=out,
        )

    def _flash_v3(self, q, k, v, seq_lens, scale, num_heads, num_kv_heads, out):
        if not self._compressed_mask_supported:
            raise RuntimeError(
                "FLASHENGINE_310P_FLASH_OP=v3 requires "
                "_npu_flash_attention_v3 and _npu_paged_attention_splitfuse_v2"
            )
        _torch_npu()._npu_flash_attention_v3(
            query=q,
            key=k,
            value=v,
            mask=self._causal_mask_nz(_COMPRESSED_MASK_SEQ_LEN, q.device),
            seq_len=seq_lens,
            scale_value=scale,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            mask_type=_MASK_TYPE_NORM_COMPRESS_SELF_ATTENTION,
            out=out,
        )

    def _flash_v2(self, q, k, v, seq_lens, scale, num_heads, num_kv_heads, out):
        tn = _torch_npu()
        atb = getattr(tn, "atb", None)
        flash_v2 = getattr(atb, "_npu_flash_attention_v2", None) if atb is not None else None
        if flash_v2 is None:
            raise RuntimeError(
                "FLASHENGINE_310P_FLASH_OP=atb_v2 but torch_npu.atb._npu_flash_attention_v2 missing"
            )
        mask_len = max(int(seq_lens.max().item()), 1)
        try:
            mask = self._causal_mask_nz(mask_len, q.device)
        except Exception:
            mask = self._causal_mask_nd(mask_len, q.device)
        flash_v2(
            q, k, v, seq_lens.tolist(),
            mask=mask,
            kernel_type=0,
            mask_type=1,
            scale_value=scale,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            out=out,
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
