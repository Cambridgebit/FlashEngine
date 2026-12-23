import gc
import os
import pickle
import time
import traceback
import tempfile
from pathlib import Path
from collections import OrderedDict
from itertools import accumulate

import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from flashengine.backends.graph import DecodeGraphPlan
from flashengine.utils.pinned import PIN_MEMORY as _PIN_MEMORY

from flashengine.config import Config
from flashengine.engine.block_manager import BlockManager
from flashengine.engine.sequence import Sequence
from flashengine.engine.memory import MemoryBudgetError, plan_kv_memory, audit_weight_storage, graph_memory_delta
from flashengine.layers.sampler import Sampler
from flashengine.utils.context import set_context, get_context, reset_context
# 只导入无依赖的上下文模块，避免与 layers/backends 形成循环。
from flashengine.lora.context import (
    clear_active_mask,
    get_active_mask,
    set_active_mask,
)

def _bucket(table, n):
    return next((x for x in table if x >= n), None)


def _graph_buckets(max_bs):
    buckets = [x for x in ([1, 2, 4, 8] + list(range(16, max_bs + 1, 16))) if x <= max_bs]
    if not buckets or buckets[-1] != max_bs:
        buckets.append(max_bs)
        print(
            f"[FlashEngine] Added graph bucket {max_bs} because max_num_seqs={max_bs} "
            "is not covered by the standard bucket set.",
            flush=True,
        )
    return buckets


def _refill_ids(t2d, m_idx, rows: int, k: int, ar_f=None, shift_idx=None):
    bonus = t2d.gather(1, m_idx[:, None])
    if shift_idx is None:
        t_ext = torch.cat([t2d[:, 1:], t2d[:, k:k + 1]], dim=1)
    else:
        t_ext = t2d.gather(1, shift_idx.expand(t2d.size(0), rows))
    if ar_f is None:
        ar = torch.arange(rows, device=t2d.device)
        return torch.where(ar[None, :] == m_idx[:, None], bonus, t_ext).reshape(-1)
    m_f = m_idx.to(torch.float32)[:, None]
    return torch.where(ar_f[None, :] == m_f, bonus, t_ext).reshape(-1)


class MetaBlob:

    @staticmethod
    def _zeros(shape, dtype):
        """锁页 CPU 缓冲；不可用时退回普通 CPU 内存。

        310P 上 torch_npu ≥ 2.9 的 LazyInitAclops 会在首次 HCF（host-mapped）
        分配时把 ACL_ALLOW_HF32 下发给驱动，而本机驱动/固件组合对该
        compileopt 返回 500001，直接抛 RuntimeError。锁页只是 H2D 的加速手段，
        退化后语义不变（拷贝照常同步完成）。
        """
        try:
            return torch.zeros(shape, dtype=dtype, device='cpu', pin_memory=_PIN_MEMORY)
        except RuntimeError as exc:
            print(
                f"[FlashEngine] 锁页内存不可用，改用普通 CPU 缓冲：{str(exc)[:120]}",
                flush=True,
            )
            return torch.zeros(shape, dtype=dtype, device='cpu')

    def __init__(self, i64_segments, f32_segments, device):
        self.device = device
        self._i64_off, self._i64_size = {}, {}
        pos = 0
        for name, size in i64_segments:
            self._i64_off[name], self._i64_size[name] = pos, size
            pos += size
        self.i64 = self._zeros(pos, torch.int64)
        self._f32_off, self._f32_size = {}, {}
        pos = 0
        for name, size in f32_segments:
            self._f32_off[name], self._f32_size[name] = pos, size
            pos += size
        self.f32 = self._zeros(pos, torch.float32)
        self._views = {}
        self._dev = {}

    def offset(self, name):
        return self._i64_off.get(name, self._f32_off.get(name))

    def _slice(self, plane, name):
        if plane == 'i64':
            return self._i64_off[name], self._i64_size[name]
        return self._f32_off[name], self._f32_size[name]

    def _view(self, plane, name, shape=None, device=False):
        key = ("d" if device else "") + plane, name, shape
        v = self._views.get(key)
        if v is None:
            off, size = self._slice(plane, name)
            source = self._device(plane) if device else getattr(self, plane)
            v = source[off:off + size]
            if shape is not None:
                v = v.view(*shape)
            self._views[key] = v
        return v

    def view_i64(self, name, shape=None):
        return self._view('i64', name, shape)

    def view_f32(self, name, shape=None):
        return self._view('f32', name, shape)

    def _device(self, plane):
        if self._dev.get(plane) is None:
            source = getattr(self, plane)
            self._dev[plane] = torch.zeros(source.numel(), dtype=source.dtype, device=self.device)
        return self._dev[plane]

    def device_i64(self):
        return self._device('i64')

    def device_f32(self):
        return self._device('f32')

    def device_view_i64(self, name, shape=None):
        return self._view('i64', name, shape, True)

    def device_view_f32(self, name, shape=None):
        return self._view('f32', name, shape, True)

    def h2d(self, non_blocking=True):
        self.device_i64().copy_(self.i64, non_blocking=non_blocking)
        self.device_f32().copy_(self.f32, non_blocking=non_blocking)


class ModelRunner:

    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        default_dtype = torch.get_default_dtype()
        default_device = torch.get_default_device()
        try:
            self._initialize(config, rank, event)
        except Exception:
            if getattr(self, "_owns_process_group", False):
                self.exit()
            else:
                # 尚未获得进程组时，不触碰其他模型的上下文或后端运行时。
                store_dir = getattr(self, "_store_dir", None)
                self.__dict__.clear()
                self._closed = True
                if store_dir is not None:
                    store_dir.cleanup()
            raise
        finally:
            torch.set_default_device(default_device)
            torch.set_default_dtype(default_dtype)

    def _initialize(self, config: Config, rank: int, event: Event | list[Event]):
        startup_t0 = time.perf_counter()
        self.startup_stats: dict[str, float] = {}
        self.config = config
        hf_config = config.hf_config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.backend = config.backend_impl
        # 权重构建/装载只依赖 config 声明的 rank/world_size；HCCL 进程组延后
        # 到两 rank 都完成装载、进入 warmup 前再初始化，避免 rank1 还在导入
        # torch_npu/flashengine 时 rank0 空等，并让两 rank 的磁盘读取错开。
        from flashengine.parallel.context import (
            ParallelContext, clear_parallel_override, set_parallel_override,
        )
        set_parallel_override(rank, self.world_size)
        self.parallel = None
        self._store_dir = None
        self._owns_process_group = False
        self.require_native_decode_graph = os.getenv("FLASHENGINE_REQUIRE_DECODE_GRAPH") == "1"
        if self.require_native_decode_graph and (
            self.backend.name != "ascend310p" or config.spec_model
            or config.enforce_eager or config.tensor_parallel_size != 1
        ):
            raise ValueError("Strict decode graph requires Ascend310P TP1, no speculative model and no eager mode")
        self.dflash_paged = config.use_paged_draft
        from flashengine.speculative.draft_ring import DraftRing
        window = getattr(config, "draft_window_size", 0)
        self._df_ring = (DraftRing(min(window, config.max_model_len),
                                   config.spec_num_tokens + 1, self.block_size)
                         if window and config.spec_is_block_draft else None)
        self._df_paged_windows = {}
        self._df_paged_graph_buffers = {}
        self._df_ring_host_buffers = {}
        self._df_legacy_limits = {}
        self._verify_policy = self.backend.verify_policy(config)
        self._spec_multiquery_verify = not self._verify_policy.per_query
        self._spec_device_expand_verify = self._verify_policy.device_expand
        if self.dflash_paged:
            from flashengine.speculative.registry import block_draft_attention
            for causal, window in block_draft_attention(config.draft_config):
                limit = self.backend.dflash_legacy_page_limit(self.block_size, causal, window)
                if limit is not None:
                    self._df_legacy_limits[causal, window] = limit
                    if self._df_ring is not None:
                        needed = ((window or self._df_ring.window) + (config.spec_num_tokens + (0 if config.spec_sample_from_anchor else 1))
                                  + 2 * self.block_size - 3) // self.block_size
                        if needed > limit:
                            raise ValueError("Draft window exceeds backend page limit")
                elif self._df_ring is not None:
                    raise ValueError("Paged draft ring requires window metadata support")
        self._df_legacy_graph_pages = (
            config.max_model_len + self.block_size - 1
        ) // self.block_size
        self._df_target_graph_pages = (self._verify_policy.graph_pages
                                       or self._df_legacy_graph_pages)
        # 上下文分桶：块草稿稠密路径的缓冲宽度、以及传给分页注意力算子的上下文上界，
        # 都按本批实际长度选桶。直接传整卡 max_model_len 会让 1.2K 的请求也按 32768 宽
        # 做 cat/repeat_interleave/softmax（实测每轮 516ms，2K 配置同样负载只要 170ms）。
        self._df_ctx_active = None
        self._df_ctx_width = 0
        self._df_profile_enabled = (config.spec_is_block_draft and
                                    os.environ.get("FLASHENGINE_SPEC_PROFILE", "0") == "1")
        self._df_profile_events = None
        self._df_graph_events = {}
        self._df_profile_stats = {}
        self._prefill_profile_stats = {}
        self._df_meta_profile_stats = {}
        self._readback_profile_stats = {}
        self._df_ctx_pools: dict = {}
        self._df_ctx_buckets: list[int] = []
        if (config.spec_is_block_draft and not config.use_paged_draft
                and os.environ.get("FLASHENGINE_DFLASH_CTX_BUCKETS", "1") != "0"):
            full_ctx = int(config.max_model_len)
            from flashengine.speculative.graph_policy import context_buckets
            ladder = os.environ.get("FLASHENGINE_DFLASH_CTX_LADDER")
            if ladder is None:
                ladder = self._verify_policy.context_ladder
            self._df_ctx_buckets = context_buckets(
                full_ctx, self.backend.name, self._df_ring is not None, ladder)
        from flashengine.speculative.graph_policy import capture_full_context
        self._df_capture_full = capture_full_context(
            self._df_ctx_buckets, self.backend.name,
            os.environ.get("FLASHENGINE_DFLASH_CTX_FULL"))
        self.paged_context_attn = self.backend.supports_paged_context_attn
        draft_rows = (
            config.spec_num_tokens
            if config.spec_sample_from_anchor
            else config.spec_num_tokens + 1
        )
        if self.dflash_paged and draft_rows > self.block_size:
            raise ValueError(
                "Ascend 310P paged DFlash requires draft block_size <= "
                f"KV-cache block size ({draft_rows} > {self.block_size})."
            )
        if config.enable_prefix_cache:
            disable_reason = self.backend.prefix_cache_disable_reason()
            if disable_reason is not None:
                print(
                    f"[FlashEngine] Prefix cache disabled by backend: {disable_reason}.",
                    flush=True,
                )
                config.enable_prefix_cache = False
        self.device = f"{self.backend.device_name}:{config.device_ids[rank]}"
        self.dtype = self.backend.default_dtype or config.model_config.dtype
        self.spec_enabled = bool(config.spec_model)
        # 主机侧线程数只由显式 env 决定：未设置时保持主项目原有线程行为不变。
        _cpu_threads = os.environ.get("LITEQ_CPU_THREADS")
        if _cpu_threads is not None:
            cpu_threads = int(_cpu_threads)
            if cpu_threads < 1:
                raise ValueError("LITEQ_CPU_THREADS 必须是正整数")
            torch.set_num_threads(cpu_threads)
        self.spec_runtime = None
        if self.spec_enabled and not self.backend.supports_spec:
            raise RuntimeError(
                f"Backend {self.backend.name} does not support speculative decoding "
                "(supports_spec=False); remove spec_model."
            )
        self.spec_hidden: dict[int, torch.Tensor] = {}
        self.spec_carry: dict[int, tuple[torch.Tensor, int]] = {}
        self.df_prefix_snapshot_stats = {"saved": 0, "restored": 0, "evicted": 0}
        self._df_prefix_snapshot_bytes = 0
        _env_sample = os.environ.get("FLASHENGINE_GRAPH_SAMPLE")
        self.graph_sample = (
            self.world_size == 1
            and not config.enable_constraints
            and not config.enable_path_constraints
            and (self.backend.graph_sample_default if _env_sample is None
                 else _env_sample != "0")
        )
        self._graph_bs_active = 0
        self.graphs = None
        self.decode_greedy_graphs = {}
        self._decode_batch_greedy = False
        self.graph_pool = None
        self.graph_runner = None
        self._max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        self._graph_max_bs = min(config.max_num_seqs, 512)
        self._capturing_spec_graph = False
        M = self._graph_max_bs
        W = self._max_num_blocks + 1
        self._pin_M, self._pin_W = M, W
        self._dblob = MetaBlob(
            [('ids', M), ('pos', M), ('slots', M), ('ctx', M),
             ('ctx_cu', M + 1), ('bt', M * W), ('topks', M)],
            [('temperatures', M), ('top_ps', M)], device=self.device)

        stats = self.backend.memory_stats()
        self._memory_baseline = stats["allocated_bytes.all.current"]
        self._reserved_baseline = stats.get("reserved_bytes.all.current", self._memory_baseline)
        self._overlap_host = None
        self._overlap_pending = None
        self._readback_host = {}
        self._readback_event = None
        self._host_profile_enabled = os.environ.get("FLASHENGINE_SPEC_PROFILE", "0") == "1"
        self._call_profile = {}
        self.memory_stages = {}
        default_dtype = torch.get_default_dtype()
        if self.backend.default_dtype is not None and self.backend.default_dtype != config.model_config.dtype:
            print(
                f"[FlashEngine] Backend {self.backend.name} requires "
                f"dtype={self.backend.default_dtype}; model dtype={config.model_config.dtype}. "
                "Weights will be converted while loading.",
                flush=True,
            )
        torch.set_default_dtype(self.dtype)
        torch.set_default_device(self.device)
        model_load_t0 = time.perf_counter()
        self.target_adapter = config.target_adapter
        build_t0 = time.perf_counter()
        self.model = self.target_adapter.build(hf_config)
        self.startup_stats["model_build_s"] = time.perf_counter() - build_t0
        target_load_t0 = time.perf_counter()
        self.target_adapter.load_weights(
            self.model, config.model,
            dequant=config.dequant_int8_weights, dtype=self.dtype)
        self.startup_stats["target_load_s"] = time.perf_counter() - target_load_t0
        # Ascend 310P: 目标权重 NZ 转换异步下发，提前到草稿装载之前排队，让 NPU
        # 在 CPU 读取/转换草稿权重期间完成目标 NZ cast（隐藏进 pre-HCCL 等待）。
        # 草稿构造只共享目标 embed_tokens 与 lm_head.weight（ParallelLMHead 只
        # 附加 weight_nz，不改 weight 数据），因此可提前。
        early_target_optimize = (
            self.backend.name == "ascend310p"
            and os.environ.get("FLASHENGINE_EARLY_TARGET_OPTIMIZE", "1").strip().lower()
            not in ("0", "false", "no", "off"))
        weight_nz_count = 0
        target_opt_s = 0.0
        if early_target_optimize:
            target_opt_t0 = time.perf_counter()
            weight_nz_count += self.backend.optimize_model_weights(
                self.model, decode_roles=True)
            if self.config.is_moe:
                weight_nz_count += self.backend.optimize_moe_weights(self.model)
            target_opt_s = time.perf_counter() - target_opt_t0
        draft_init_t0 = time.perf_counter()
        self.state_runtime = self.target_adapter.create_state_runtime(self.model, config)
        if self.spec_enabled:
            self.model.model.aux_hidden_state_layers = tuple(config.spec_aux_layers)
            self.draft_config = config.draft_config
            if getattr(self.draft_config, "draft_vocab_size", None) is None:
                self.draft_config.draft_vocab_size = config.model_config.vocab_size
            self.draft_model = config.spec_adapter.build_draft(config, self.model)
            self.spec_runtime = config.spec_adapter.build_runtime(self)
            if config.spec_is_block_draft:
                d = self.draft_config
                self.draft_model.use_paged_kv = self.dflash_paged
                self.draft_model.draft_ring = self._df_ring
                # _build_fused_kv_buffers() 会跑一次 embed_tokens 前向（TP>1
                # all_reduce），必须等 HCCL 进程组初始化后再调用（见下方）。
                hd = getattr(d, "head_dim", d.hidden_size // d.num_attention_heads)
                if not self.dflash_paged:
                    capacity = (self._df_ring.capacity if self._df_ring is not None
                                else config.max_model_len)
                    ctx_shape = (config.max_num_seqs + 1, capacity,
                                 d.num_hidden_layers, d.num_key_value_heads // self.world_size, hd)
                    self.draft_model.ctx_k_cache = torch.zeros(ctx_shape, dtype=self.dtype)
                    self.draft_model.ctx_v_cache = torch.zeros(ctx_shape, dtype=self.dtype)
                if self.dflash_paged and self._df_ring is not None:
                    # Allocate the independent pool before target memory planning,
                    # so its resident bytes are included in the memory budget.
                    draft_attns = [layer.self_attn for layer in self.draft_model.layers]
                    ring_layers = self.backend.allocate_kv_layers(
                        num_layers=len(draft_attns),
                        num_blocks=(config.max_num_seqs + 1) * self._df_ring.pages,
                        block_size=self.block_size,
                        num_kv_heads=d.num_key_value_heads // self.world_size,
                        head_dim=hd, dtype=self.dtype, device=self.device,
                    )
                    if ring_layers is None or len(ring_layers) != len(draft_attns):
                        raise RuntimeError("Backend cannot allocate independent paged draft KV")
                    for attn, (key, value) in zip(draft_attns, ring_layers):
                        attn.k_cache, attn.v_cache = key, value
                if not self.dflash_paged or self._df_ring is not None:
                    self._df_prefix_snapshots = OrderedDict()
                    self._df_prefix_snapshot_limit = 1 << 30  # 1 GiB host RAM
                self._df_prefix_partial = {}
                self._df_prefix_hash_cursor = {}
                self._df_pad_ctx_slot = config.max_num_seqs
                self.draft_ctx_slots: dict[int, int] = {}
                self._df_ctx_free = set(range(config.max_num_seqs))
                self._df_prefix_restored: set[int] = set()
                self.spec_ctx_pending: dict[int, torch.Tensor | None] = {}
                self._df_pending_buffers = {}
        self.startup_stats["draft_init_s"] = time.perf_counter() - draft_init_t0
        # decode_roles=True 让后端按模块用途给 LinearBase 打标（供 selective 线性算子），
        # 默认后端忽略该形参，行为与主项目现状一致。
        if not early_target_optimize:
            target_opt_t0 = time.perf_counter()
            weight_nz_count = self.backend.optimize_model_weights(
                self.model, decode_roles=True)
            if self.config.is_moe:
                # MoE 专家权重不走 LinearBase 路径（stacked [E,...] 参数），单独后处理。
                weight_nz_count += self.backend.optimize_moe_weights(self.model)
            target_opt_s = time.perf_counter() - target_opt_t0
        draft_opt_t0 = time.perf_counter()
        if self.spec_enabled:
            weight_nz_count += self.backend.optimize_model_weights(self.draft_model)
            if self.config.spec_is_block_draft:
                weight_nz_count += self.backend.optimize_block_draft_weights(
                    self.draft_model, self.model.lm_head
                )
        self.startup_stats["weight_optimize_s"] = (
            target_opt_s + (time.perf_counter() - draft_opt_t0))
        models = [("target", self.model)]
        if self.spec_enabled:
            models.append(("draft", self.draft_model))
        audit_t0 = time.perf_counter()
        self.weight_storage_audit = audit_weight_storage(*models)
        self.startup_stats["weight_audit_s"] = time.perf_counter() - audit_t0
        self.startup_stats["weight_layout_conversions"] = float(weight_nz_count)
        self.startup_stats["model_load_s"] = time.perf_counter() - model_load_t0
        # ---- 多 LoRA：基座权重就位后再挂适配器栈 ----
        # 顺序要求：先 optimize_model_weights（310P 会把 Linear 权重转成 NZ），
        # LoRA 才按最终形状切 B 行宽；hook 加在 Linear 输出上，与权重布局无关。
        self.lora = None
        if getattr(config, "enable_lora", False):
            from flashengine.lora import LoRAConfig, LoRAManager

            lora_cfg = LoRAConfig(
                enabled=True,
                max_loras=int(getattr(config, "max_loras", 8)),
                max_lora_rank=int(getattr(config, "max_lora_rank", 16)),
                modules=tuple(getattr(config, "lora_modules", ()) or ()),
            )
            manager = LoRAManager(self.model, lora_cfg, self.dtype, self.device)
            for name, path in lora_cfg.modules:
                manager.register(name, path)
            manager.flush()
            hooks = manager.attach()
            self.lora = manager
            stats = manager.stats()
            print(
                f"[FlashEngine] LoRA: {stats['registered']} "
                f"bindings={stats['bindings']} modules={stats['modules']} "
                f"hooks={hooks} stack={stats['stack_bytes'] / 2**20:.1f}MiB",
                flush=True,
            )
            if stats["unresolved"]:
                print(
                    "[FlashEngine] LoRA 警告：以下模块在模型里找不到对应 Linear，已跳过"
                    f"（前 5 个）: {stats['unresolved'][:5]}",
                    flush=True,
                )
        self.precision_audit = self._audit_precision(config)
        self.sampler = Sampler(device_rng=self.backend.supports_device_sampling_rng)
        self._verify_sampler = os.getenv("FLASHENGINE_CUDA_VERIFY_SAMPLER", "torch")
        if self._verify_sampler not in ("torch", "flashinfer"):
            raise ValueError("FLASHENGINE_CUDA_VERIFY_SAMPLER must be torch/flashinfer")
        if self.backend.name == "cuda" and self._verify_sampler == "flashinfer":
            from flashinfer.sampling import top_k_top_p_sampling_from_logits
            self.sampler.verify_native_op = top_k_top_p_sampling_from_logits
        else:
            self._verify_sampler = "torch"
        self.path_constraints_enabled = bool(config.enable_path_constraints)
        self._path_bitmask = None
        self._path_bitmask_rows = 0
        # 禁词约束：只建一次掩码器，随后每步取 bias 行；关闭时不加载 tokenizer。
        self.word_filter = None
        if config.enable_constraints and rank == 0:
            from transformers import AutoTokenizer
            from flashengine.constraints import BannedWordMasker
            constraint_tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
            self.word_filter = BannedWordMasker.from_tokenizer(
                constraint_tokenizer, config.banned_words,
                vocab_size=config.model_config.vocab_size,
                ignore_spaces=config.constraint_ignore_spaces,
                # 严格模式把自然续写堵得更死，需要同时保证不产出非法 UTF-8（否则会输出乱码）。
                utf8_safe=config.constraint_ignore_spaces)
            self._constraint_bias = self.word_filter.bias_matrix(
                device=self.device, dtype=self.dtype)
            self._constraint_next = self.word_filter.next_state_table(
                device=self.device)
        # 两 rank 各自先完成目标/草稿权重装载，再共同加入 HCCL。rank0 可在
        # rank1 导入期间直接开载，避免两 rank 同时缺页读同一批文件造成磁盘争用。
        sync_t0 = time.perf_counter()
        self.backend.synchronize()
        self.startup_stats["pre_hccl_sync_s"] = time.perf_counter() - sync_t0
        parallel_t0 = time.perf_counter()
        self.parallel = ParallelContext.start(config, rank)
        clear_parallel_override()
        self.startup_stats["parallel_context_s"] = time.perf_counter() - parallel_t0
        self._store_dir = self.parallel.store_dir
        self._owns_process_group = self.parallel.owns_group
        if (self.spec_enabled and self.config.spec_is_block_draft
                and hasattr(self.draft_model, "_build_fused_kv_buffers")
                and not hasattr(self.draft_model, "_fused_kv_weight")):
            self.draft_model._build_fused_kv_buffers()
        warmup_t0 = time.perf_counter()
        self.warmup_model()
        self.startup_stats["model_warmup_s"] = time.perf_counter() - warmup_t0
        stats = self.backend.memory_stats()
        self._warmup_workspace = max(0, stats["allocated_bytes.all.peak"]
                                     - stats["allocated_bytes.all.current"])
        self._record_memory("weights_states_warmup")
        # 先物化静态缓冲，再按实际常驻量规划 KV；临时 padding 在分配后重置。
        static_t0 = time.perf_counter()
        requested_blocks = config.num_kvcache_blocks
        config.num_kvcache_blocks = 2
        self._dblob.device_i64()
        self._dblob.device_f32()
        if self.spec_enabled:
            k = self.config.spec_num_tokens
            rows = k + 1
            M, W = self._pin_M, self._pin_W
            df_segments = ([('df_l1', M), ('df_c', M), ('df_ctxslot', M),
                             ('df_ctx_pos', rows * M), ('df_ctx_phys_slots', rows * M),
                            ('df_total_lens', M), ('df_query_slots', rows * M)]
                           if self.config.spec_is_block_draft else [])
            chain_segments = ([] if self.config.spec_is_block_draft else
                              [('chain_pos', k * M), ('chain_ctxlen', k * M), ('chain_slots', k * M)])
            self._sblob = MetaBlob(
                [('chain_tokens', M)] + chain_segments
                + [('v_pos', rows * M), ('v_slots', rows * M),
                   ('v_cu_k', M + 1), ('ctopks', M), ('v_topks', rows * M), ('btables', M * W),
                   ('v_ctx_lens', rows * M), ('v_btables_exp', rows * M * W if self._host_expanded_verify_tables() else 0)]
                + df_segments + ([] if self.config.spec_is_block_draft else [('chain_cu_k', k * (M + 1))]),
                [('ctemps', M), ('ctopps', M), ('v_temps', rows * M), ('v_topps', rows * M)], device=self.device)
            self._sg = self._alloc_spec_graph_vars(self._graph_max_bs, rows, k)
            if self.config.spec_is_block_draft:
                self._sg.update(self._alloc_df_graph_vars(self._graph_max_bs, rows))
            self._sblob.device_i64()
            self._sblob.device_f32()
        config.num_kvcache_blocks = requested_blocks
        self.startup_stats["static_buffer_s"] = time.perf_counter() - static_t0
        self._record_memory("static_buffers")
        kv_t0 = time.perf_counter()
        self.allocate_kv_cache()
        self.startup_stats["kv_cache_allocation_s"] = time.perf_counter() - kv_t0
        if self.spec_enabled:
            for name in ("v_btables", "v_btables_exp"):
                self._sg[name].fill_(self._graph_pad_block())
            for name in ("chain_slots", "v_slots", "df_ctx_slots"):
                if name in self._sg:
                    self._sg[name].fill_(self._graph_pad_slot())
        self.backend.synchronize()
        self.backend.empty_cache()
        self.backend.reset_peak_memory_stats()
        self._record_memory("kv_cache")
        # 图捕获前的算子数值守卫：后端用保留的 dummy 块跑单行 decode 对比候选算子，
        # 未启用候选算子的后端返回 {"checked": False}，与主项目现状一致。
        validate_t0 = time.perf_counter()
        self.linear_validation = self.backend.validate_model_decode(self.model, config)
        self.startup_stats["linear_validation_s"] = time.perf_counter() - validate_t0
        self.spec_graphs = None
        # LoRA + 投机整轮图：每个桶一份静态路由张量（bs*(k+1) 行），回放前 copy_。
        self._spec_lora_mask: dict[int, torch.Tensor] = {}
        self._spec_lora_host_buf: dict[int, torch.Tensor] = {}
        self.spec_greedy_graphs = {}
        self.spec_path_graphs = {}
        self._spec_capture_greedy = False
        self._spec_batch_greedy = self.world_size > 1 and self.spec_enabled
        self.spec_graph_pool = None
        self._spec_graph_active = 0
        self.spec_graph_stats = {
            "capture_success": 0,
            "capture_failure": 0,
            "replay": 0,
            "eager_rounds": 0,
            "sampling_fallbacks": 0,
            "greedy_replays": 0,
            "greedy_capture_success": 0,
            "ctx_fallbacks": 0,
            "context_limited_rounds": 0,
            "draft_page_limit_rounds": 0,
            "constrained_rounds": 0,
            "constrained_graph_replays": 0,
            "bucket_hits": {},
        }
        self.spec_accept_stats = {
            "rounds": 0,
            "committed": 0,
            "accepted": 0,
            "positions": [0] * config.spec_num_tokens,
        }
        self.decode_graph_stats = {
            "capture_success": 0,
            "capture_failure": 0,
            "replay": 0,
            "fallback": 0,
            "greedy_replays": 0,
            "bucket_hits": {},
        }
        self.prefill_cache_stats = {
            "batches": 0,
            "cache_hit_batches": 0,
            "query_tokens": 0,
            "reused_prefix_tokens": 0,
            "splitfuse_batches": 0,
            "prefix_recomputed_batches": 0,
            "prefix_recomputed_tokens": 0,
        }
        self.graph_capture_attempted = False
        graph_t0 = time.perf_counter()
        if not self.enforce_eager:
            if not self.spec_enabled:
                graph_plan = DecodeGraphPlan(
                    model=self.model,
                    config=self.config,
                    device=self.device,
                    block_size=self.block_size,
                    max_batch_size=self._graph_max_bs,
                    max_block_columns=self._pin_W,
                    warmup_iters=self.backend.graph_warmup_iters(),
                    state_runtime=self.state_runtime,
                )
                self.graph_runner = self.backend.create_decode_graph_executor(graph_plan)
                if self.graph_runner is not None:
                    self.graph_capture_attempted = True
                    if self.lora is not None:
                        # LoRA 走图：路由下标是每桶的静态 buffer（回放前 copy_），
                        # 增量计算切到形状全静态的掩码路径，图内外算子一致。
                        self.lora.set_static(True)
                        self.graph_runner.lora_manager = self.lora
                    self.graph_runner.capture_all()
                    if not self.graph_runner.is_available():
                        failed_stats = self.graph_runner.snapshot()
                        self.decode_graph_stats.update(failed_stats)
                        print(
                            "[FlashEngine] All backend graph buckets failed to capture; "
                            "decode will use eager mode.",
                            flush=True,
                        )
                        self.graph_runner = None
                else:
                    self.graph_capture_attempted = True
                    self.capture_cudagraph()
                    if self.graphs:
                        self.decode_graph_stats["capture_success"] = len(self.graphs)
                    else:
                        self.decode_graph_stats["capture_failure"] = 1
            else:
                _env_spec = os.environ.get("FLASHENGINE_SPEC_GRAPH")
                if ((self.world_size == 1 or config.spec_method == "dflash")
                        and self.backend.supports_spec_graph
                        and (_env_spec != "0" if _env_spec is not None
                             else self.backend.spec_graph_try_default)):
                    self.graph_capture_attempted = True
                    self.spec_runtime.capture_graph()
        if self.require_native_decode_graph and not self._graph_runner_available():
            raise RuntimeError("Ordinary Ascend310P decode graph did not capture")
        self.startup_stats["graph_capture_s"] = time.perf_counter() - graph_t0
        self.backend.synchronize()
        self._record_memory("graphs")
        self.graph_memory = graph_memory_delta(self.memory_stages["kv_cache"], self.memory_stages["graphs"])
        for key in self.prefill_cache_stats:
            self.prefill_cache_stats[key] = 0
        torch.set_default_device("cpu")
        torch.set_default_dtype(default_dtype)
        self.startup_stats["model_runner_total_s"] = time.perf_counter() - startup_t0
        if os.environ.get("FLASHENGINE_STARTUP_PROFILE", "0") == "1":
            stats = ", ".join(
                f"{key}={value:.2f}"
                for key, value in sorted(self.startup_stats.items())
                if key.endswith("_s")
            )
            print(f"[FlashEngine][rank{self.rank}] startup stats: {stats}", flush=True)

        if self.world_size > 1:
            if self.backend.parallel_policy.transport == "socket":
                dist.barrier()
                if rank != 0:
                    self._tp_socket_loop()
            elif rank == 0:
                self.shm = SharedMemory(name=config.shm_name, create=True, size=2**20)
                dist.barrier()
            else:
                dist.barrier()
                self.shm = SharedMemory(name=config.shm_name)
                self.loop()

    def _graph_runner_available(self) -> bool:
        """图执行器是否真的能出图。

        全桶失效时不再误报在用图；未实现可用性判定的执行器按「交出即在用」
        处理，保持主项目原有判定不变。
        """
        runner = self.graph_runner
        if runner is None:
            return False
        try:
            return bool(runner.is_available())
        except NotImplementedError:
            return True

    def graph_mode(self) -> str:
        if self.enforce_eager:
            return "eager"
        if self.spec_enabled:
            if self.spec_graphs:
                return "spec_graph"
            return "eager_fallback" if self.graph_capture_attempted else "eager"
        if self._graph_runner_available() or self.graphs is not None:
            return "decode_graph"
        return "eager_fallback" if self.graph_capture_attempted else "eager"

    def reset_measurement_stats(self):
        if self.graph_runner is not None:
            self.graph_runner.reset()
        self._df_profile_stats.clear()
        self._call_profile.clear()
        self._prefill_profile_stats.clear()
        self._df_meta_profile_stats.clear()
        self._readback_profile_stats.clear()
        for stats, keys in (
            (self.decode_graph_stats, ("replay", "fallback", "bucket_hits", "greedy_replays")),
            (self.spec_graph_stats,
             ("replay", "eager_rounds", "sampling_fallbacks", "bucket_hits", "ctx_fallbacks",
              "context_limited_rounds", "draft_page_limit_rounds", "greedy_replays",
              "constrained_rounds", "constrained_graph_replays")),
            (self.prefill_cache_stats, tuple(self.prefill_cache_stats)),
        ):
            for key in keys:
                stats[key] = {} if key == "bucket_hits" else 0
        for key in ("rounds", "committed", "accepted"):
            self.spec_accept_stats[key] = 0
        self.spec_accept_stats["positions"] = [0] * self.config.spec_num_tokens
        for key in self.df_prefix_snapshot_stats:
            self.df_prefix_snapshot_stats[key] = 0
        if self.state_runtime:
            for key in self.state_runtime.prefix_stats:
                self.state_runtime.prefix_stats[key] = 0

    def _audit_precision(self, config) -> dict:
        """精度审计：fp16_only 为真时严格审计，否则只记录不改变行为的默认值。

        主项目支持 bf16/fp32 与 W8A8/Quark 反量化，默认不能按「必须全 FP16」审计，
        故未开启 fp16_only 时只填 runtime_dtype/quantization 供运行快照读取。
        """
        if getattr(config, "fp16_only", False):
            from flashengine.validation import audit_fp16_parameters
            models = [self.model] + ([self.draft_model] if self.spec_enabled else [])
            return dict(audit_fp16_parameters(*models))
        return {
            "checked": False,
            "runtime_dtype": str(self.dtype),
            "quantization": getattr(config, "quant_method", "") or "none",
        }

    def runtime_snapshot(self) -> dict:
        source = (self.spec_graph_stats if self.spec_enabled else
                  self.graph_runner.snapshot() if self.graph_runner is not None else
                  self.decode_graph_stats)
        graph = dict(source)
        graph["bucket_hits"] = dict(graph.get("bucket_hits", {}))
        spec = dict(self.spec_accept_stats)
        spec["positions"] = list(spec["positions"])
        return {
            "recurrent": self.state_runtime.snapshot() if self.state_runtime else None,
            "constraints": (self.word_filter.snapshot() if self.word_filter is not None else
                            {"enabled": False, "banned_words": [],
                             "configured_banned_words": list(self.config.banned_words),
                             "mode": "token_mask", "selection_backend": "logits_bias"}),
            "mode": self.graph_mode(),
            "precision": dict(self.precision_audit),
            "linear_validation": dict(self.linear_validation),
            "graph": graph,
            "prefill": dict(self.prefill_cache_stats),
            "spec": {
                "enabled": self.spec_enabled,
                "method": self.config.spec_method,
                "num_tokens": self.config.spec_num_tokens if self.spec_enabled else 0,
                "draft_window_size": self._df_ring.window if self._df_ring is not None else 0,
                "draft_ring_capacity": self._df_ring.capacity if self._df_ring is not None else 0,
                "target_verify_multiquery": self._spec_multiquery_verify,
                "target_verify_kernel": self._verify_policy.kernel,
                "target_verify_metadata": "query" if self._verify_policy.per_query else "request",
                "target_verify_device_expand": self._spec_device_expand_verify,
                "target_graph_max_tokens": min(self.config.max_model_len,
                    self._df_target_graph_pages * self.block_size),
                **spec,
            },
            "spec_profile": {
                "enabled": self._df_profile_enabled,
                "backend": self.backend.name,
                "graph_timing_supported": self.backend.name == "cuda",
                "host_timing_supported": True,
                "host_calls": {
                    name: {"count": row[0], "mean_ms": row[1] / row[0],
                           "max_ms": row[2]}
                    for name, row in self._call_profile.items() if row[0]
                },
                "paths": {path: {"rounds": row["rounds"],
                                  "mean_ms": {k: v / row["rounds"]
                                              for k, v in row.items() if k != "rounds"}}
                          for path, row in self._df_profile_stats.items() if row["rounds"]},
                "prefill": {name: {"batches": row[0], "mean_ms": row[1] / row[0],
                                   "total_ms": row[1]}
                            for name, row in self._prefill_profile_stats.items()
                            if row[0]},
                "graph_meta": {name: {"rounds": row[0], "mean_ms": row[1] / row[0],
                                      "total_ms": row[1]}
                               for name, row in self._df_meta_profile_stats.items()
                               if row[0]},
                "readback": {name: {"calls": row[0], "mean_ms": row[1] / row[0],
                                    "total_ms": row[1]}
                             for name, row in self._readback_profile_stats.items()
                             if row[0]},
            },
            "draft_prefix": {
                **self.df_prefix_snapshot_stats,
                "bytes": self._df_prefix_snapshot_bytes,
            },
        }

    def graph_buckets(self):
        if self.spec_enabled and self.spec_graphs:
            return tuple(self.spec_graph_bs)
        if self.graph_runner is not None:
            return tuple(self.graph_runner.capture_sizes)
        return tuple(self.graph_bs) if self.graphs else ()

    def execution_path(self, temperature: float) -> str:
        if self.enforce_eager:
            return "eager"
        if self.spec_enabled:
            if not self.spec_graphs:
                return "eager_spec"
            if self.graph_sample or temperature <= 1e-10:
                return "spec_graph"
            return "eager_spec(sampling)"
        return "decode_graph" if self._graph_runner_available() or self.graphs else "eager"

    def prefix_cache_validator(self):
        return self.spec_runtime.prefix_cache_validator() if self.spec_runtime else None

    def tp_prefix_block_valid(self, block_id, block_hash):
        check = self.prefix_cache_validator()
        return bool(check(block_id, block_hash)) if check is not None else True

    def tp_prefix_state_valid(self, block_id, block_hash):
        return bool(self.state_runtime.has_prefix(block_id, block_hash)) if self.state_runtime else True

    def tp_prefix_tail_mask(self, candidates):
        from flashengine.parallel.state import local_tail_mask
        ring = self._df_ring
        if ring is None:
            raise RuntimeError("No draft ring for prefix-tail validation")
        required = (ring.window + ring.page_size - 1) // ring.page_size
        hits = [self.has_dflash_prefix_snapshot(block_id, h) for block_id, h in candidates]
        states = [self.tp_prefix_state_valid(block_id, h) for block_id, h in candidates]
        return local_tail_mask(hits, required, states)

    def tp_pin_prefix(self, block_id, block_hash, expiry):
        if self.state_runtime:
            self.state_runtime.pin(block_id, block_hash, expiry)

    def tp_pin_prefix_many(self, items):
        if self.state_runtime:
            pin = self.state_runtime.pin
            for block_id, block_hash, expiry in items:
                pin(block_id, block_hash, expiry)

    def after_spec_prefill(self, seqs):
        self.spec_runtime.after_prefill(seqs)

    def startup_details(self) -> list[tuple[str, str]]:
        details = self.spec_runtime.startup_details() if self.spec_runtime else []
        plan = self.memory_plan
        details.append(("Device", self.device))
        details.append(("Memory budget", f"engine={plan.engine_budget_bytes / 2**20:.0f} MiB "
                        f"(0=auto), workspace={plan.workspace_bytes / 2**20:.0f} MiB, "
                        f"graph={plan.graph_reserve_bytes / 2**20:.0f} MiB, "
                        f"external reserve={plan.device_reserve_bytes / 2**20:.0f} MiB"))
        if self.state_runtime:
            details.append(("Recurrent state", f"{self.state_runtime.slot_count} slots / {self.state_runtime.bytes / 2**20:.1f} MiB"))
            if self.config.enable_prefix_cache:
                where = "device-resident snapshots" if self.state_runtime.device_snapshots                     else "bounded CPU snapshots"
                details.append(("Recurrent prefix state",
                                f"{where} ({self.state_runtime.prefix_limit / 2**20:.0f} MiB)"))
        return details

    def exit(self):
        if getattr(self, "_closed", False):
            return
        self._closed = True
        backend = self.backend
        owns_group = getattr(self, "_owns_process_group", False)
        store_dir = getattr(self, "_store_dir", None)
        world_size = self.world_size
        rank = self.rank
        if self.world_size > 1 and hasattr(self, "shm"):
            self.shm.close()
            if dist.is_initialized():
                dist.barrier()
            if rank == 0:
                self.shm.unlink()
        try:
            backend.synchronize()
        except Exception as exc:
            print(f"[FlashEngine] Warning: device synchronization during shutdown failed: {exc}",
                  flush=True)

        reset_context()
        self.__dict__.clear()
        self._closed = True
        gc.collect()
        try:
            backend.empty_cache()
        except Exception as exc:
            print(f"[FlashEngine] Warning: device cache cleanup failed: {exc}", flush=True)
        if owns_group and dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception as exc:
                print(f"[FlashEngine] Warning: process-group shutdown failed: {exc}",
                      flush=True)
        try:
            backend.release_engine()
        except Exception as exc:
            print(f"[FlashEngine] Warning: device runtime shutdown failed: {exc}", flush=True)
        if store_dir is not None:
            store_dir.cleanup()

    def _record_memory(self, stage):
        stats = self.backend.memory_stats()
        current = max(0, stats["allocated_bytes.all.current"] - self._memory_baseline)
        peak = max(0, stats["allocated_bytes.all.peak"] - self._memory_baseline)
        free, total = self.backend.mem_get_info()
        reserved = max(0, stats.get("reserved_bytes.all.current",
                                  stats["allocated_bytes.all.current"]) - self._reserved_baseline)
        self.memory_stages[stage] = {"resident_bytes": current, "peak_bytes": peak,
                                     "reserved_bytes": reserved, "free_bytes": free,
                                     "total_bytes": total}
        if self.config.memory_budget_bytes and peak > self.config.memory_budget_bytes:
            raise MemoryBudgetError(
                f"{stage} 显存峰值 {peak} 超过引擎预算 {self.config.memory_budget_bytes}")

    def memory_snapshot(self):
        stats = self.backend.memory_stats()
        return {"plan": self.memory_plan.snapshot(), "stages": dict(self.memory_stages),
                "allocated_bytes": max(0, stats["allocated_bytes.all.current"] - self._memory_baseline),
                "peak_bytes": max(0, stats["allocated_bytes.all.peak"] - self._memory_baseline),
                "graph_memory": getattr(self, "graph_memory", {}),
                "warmup_workspace_bytes": self._warmup_workspace,
                "graph_reserve_observed_bytes": max(
                    self.graph_memory.get("reserved_bytes",0),
                    self.graph_memory.get("peak_extra_bytes",0)),
                "weight_storage": self.weight_storage_audit,
                "device": self.device}

    def loop(self):
        while True:
            method_name, args = self.read_shm()
            self.call(method_name, *args)
            if method_name == "exit":
                break

    def read_shm(self):
        assert self.world_size > 1 and self.rank > 0
        self.event.wait()
        n = int.from_bytes(self.shm.buf[0:4], "little")
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        self.event.clear()
        return method_name, args

    def write_shm(self, method_name, *args):
        assert self.world_size > 1 and self.rank == 0
        data = pickle.dumps([method_name, *args])
        n = len(data)
        if n > len(self.shm.buf) - 4:
            raise ValueError("TP command exceeds shared-memory capacity")
        # Do not overwrite a command before every worker has deserialized it.
        deadline = time.monotonic() + 120
        while any(event.is_set() for event in self.event):
            if time.monotonic() >= deadline:
                raise TimeoutError("TP worker did not acknowledge the previous command")
            time.sleep(0.0001)
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        self.shm.buf[4:n+4] = data
        for event in self.event:
            event.set()

    def _tp_socket_loop(self):
        from flashengine.parallel.worker import socket_loop
        socket_loop(self.event, self)

    def call(self, method_name, *args):
        profile = self._host_profile_enabled
        call_t0 = time.perf_counter() if profile else 0.0
        try:
            if self.world_size > 1 and self.rank == 0:
                if self.backend.parallel_policy.transport == "socket":
                    from flashengine.parallel.worker import dispatch_socket, validate_committed_tokens
                    from flashengine.parallel.state import prefix_result_reducer
                    return dispatch_socket(self.event, method_name, args, getattr(self, method_name),
                                           validate_committed_tokens, reduce_result=prefix_result_reducer(method_name))
                self.write_shm(method_name, *args)
            method = getattr(self, method_name, None)
            return method(*args)
        finally:
            if profile:
                elapsed = (time.perf_counter() - call_t0) * 1000.0
                row = self._call_profile.setdefault(method_name, [0, 0.0, 0.0])
                row[0] += 1
                row[1] += elapsed
                if elapsed > row[2]:
                    row[2] = elapsed

    def warmup_model(self):
        self.backend.empty_cache()
        self.backend.reset_peak_memory_stats()
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        seq_len = min(max_num_batched_tokens, max_model_len)
        # 预热长度上限（默认 4096：覆盖常规请求并省去 16K 形状的长编译/前向；
        # 设 FLASHENGINE_WARMUP_TOKENS=0 回退历史 16K 全量预热）。
        warmup_tokens = int(os.environ.get("FLASHENGINE_WARMUP_TOKENS", "4096") or 0)
        if warmup_tokens > 0:
            seq_len = min(seq_len, warmup_tokens)
        num_seqs = min(max_num_batched_tokens // max(seq_len, 1), self.config.max_num_seqs)
        seqs = [Sequence([0] * seq_len) for _ in range(num_seqs)]
        for seq in seqs:
            seq.num_scheduled_tokens = seq_len
            if self.world_size > 1 and self.spec_enabled:
                seq.temperature = 0.0
        if self.spec_enabled:
            self.run_prefill_spec(seqs)
            self.spec_hidden.clear()
        else:
            self.run(seqs, True)
        self.backend.empty_cache()
        if self.state_runtime:
            self.state_runtime.clear()
        if self.config.spec_is_block_draft:
            # Reclaim draft context slots held by warmup-only sequences.
            self.spec_ctx_pending.clear()
            self._df_pending_buffers.clear()
            self._df_prefix_restored.clear()
            self._df_prefix_partial.clear()
            self._df_prefix_hash_cursor.clear()
            self.draft_ctx_slots.clear()
            self._df_ctx_free = set(range(self.config.max_num_seqs))

    def allocate_kv_cache(self):
        config = self.config
        tc = config.model_config
        num_attn_layers = getattr(self.model.model, "num_attention_layers", tc.num_hidden_layers)
        num_kv_heads = tc.num_key_value_heads // self.world_size
        head_dim = getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads)
        block_bytes = 2 * num_attn_layers * self.block_size * num_kv_heads * head_dim * self.dtype.itemsize
        if self.spec_enabled and (
                not self.config.spec_is_block_draft or (self.dflash_paged and self._df_ring is None)):
            d = self.draft_config
            draft_kv_heads = d.num_key_value_heads // self.world_size
            draft_head_dim = getattr(d, "head_dim", d.hidden_size // d.num_attention_heads)
            draft_layers = (
                d.num_hidden_layers if self.config.spec_is_block_draft else 1
            )
            block_bytes += (2 * draft_layers * self.block_size * draft_kv_heads
                            * draft_head_dim * self.dtype.itemsize)
        requested = config.num_kvcache_blocks
        self.backend.synchronize()
        self.backend.empty_cache()
        for _ in range(6):
            free, total = self.backend.mem_get_info()
            stats = self.backend.memory_stats()
            current = stats["allocated_bytes.all.current"]
            reserved = stats.get("reserved_bytes.all.current", current)
            resident = max(0, current - self._memory_baseline,
                           reserved - self._reserved_baseline)
            try:
                self.memory_plan = plan_kv_memory(
                    total=total, free=free, resident=resident,
                    workspace=max(config.memory_workspace_bytes, self._warmup_workspace),
                    block_bytes=block_bytes, utilization=config.gpu_memory_utilization,
                    budget_bytes=config.memory_budget_bytes,
                    reserve_bytes=config.device_memory_reserve_bytes,
                    graph_bytes=0 if self.enforce_eager else config.graph_memory_reserve_bytes,
                    requested_blocks=requested,
                    minimum_blocks=2 if self.backend.reserve_dummy_kv_block() else 1)
                config.num_kvcache_blocks = self.memory_plan.num_blocks
                break
            except MemoryBudgetError:
                if requested > 0 or config.memory_budget_bytes or _ == 5:
                    raise
            time.sleep(5)
        if self.world_size > 1:
            # All ranks must reserve the same logical pages and dummy page ID.
            from dataclasses import replace
            from flashengine.parallel.collectives import min_int
            config.num_kvcache_blocks = min_int(config.num_kvcache_blocks, self.device, self.world_size)
            self.memory_plan = replace(self.memory_plan, num_blocks=config.num_kvcache_blocks)
        layers = self.backend.allocate_kv_layers(
            num_layers=num_attn_layers,
            num_blocks=config.num_kvcache_blocks,
            block_size=self.block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        if layers is not None:
            attn_mods = [m for m in self.model.modules()
                         if hasattr(m, "k_cache") and hasattr(m, "v_cache")]
            assert len(attn_mods) == len(layers) == num_attn_layers, (
                f"attn {len(attn_mods)} vs NZ {len(layers)}/{num_attn_layers}")
            for module, (k_cache, v_cache) in zip(attn_mods, layers):
                module.k_cache = k_cache
                module.v_cache = v_cache
            if self.spec_enabled and (
                    not self.config.spec_is_block_draft or (self.dflash_paged and self._df_ring is None)):
                d = self.draft_config
                draft_attns = [m for m in self.draft_model.modules()
                                if hasattr(m, "k_cache") and hasattr(m, "v_cache")]
                draft_kv_heads = d.num_key_value_heads // self.world_size
                draft_head_dim = getattr(
                    d, "head_dim", d.hidden_size // d.num_attention_heads)
                draft_layers = self.backend.allocate_kv_layers(
                    num_layers=len(draft_attns),
                    num_blocks=config.num_kvcache_blocks,
                    block_size=self.block_size,
                    num_kv_heads=draft_kv_heads,
                    head_dim=draft_head_dim,
                    dtype=self.dtype,
                    device=self.device,
                )
                assert draft_layers is not None and len(draft_layers) == len(draft_attns)
                for module, (k_cache, v_cache) in zip(draft_attns, draft_layers):
                    module.k_cache = k_cache
                    module.v_cache = v_cache
            return
        shape = self.backend.get_kv_cache_shape(
            num_layers=num_attn_layers,
            num_blocks=config.num_kvcache_blocks,
            block_size=self.block_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
        )
        # 按后端能力要求初始化 KV 池，避免未初始化内容造成数值异常。
        alloc_kv = torch.zeros if self.backend.zero_init_kv_cache else torch.empty
        self.kv_cache = alloc_kv(shape)
        layer_id = 0
        for module in self.model.modules():
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                module.k_cache = self.kv_cache[0, layer_id]
                module.v_cache = self.kv_cache[1, layer_id]
                layer_id += 1
        if self.spec_enabled and not self.config.spec_is_block_draft:
            d = self.draft_config
            draft_kv_heads = d.num_key_value_heads // self.world_size
            draft_head_dim = getattr(d, "head_dim", d.hidden_size // d.num_attention_heads)
            draft_shape = self.backend.get_kv_cache_shape(
                num_layers=d.num_hidden_layers,
                num_blocks=config.num_kvcache_blocks,
                block_size=self.block_size,
                num_kv_heads=draft_kv_heads,
                head_dim=draft_head_dim,
            )
            self.draft_kv_cache = alloc_kv(draft_shape)
            attn = self.draft_model.midlayer.self_attn.attn
            attn.k_cache = self.draft_kv_cache[0, 0]
            attn.v_cache = self.draft_kv_cache[1, 0]

    def drop_spec_state(self, seq_id: int):
        self.drop_seq_state(seq_id)

    def drop_seq_state(self, seq_id: int):
        if self.state_runtime:
            self.state_runtime.drop(seq_id)
        if self.spec_runtime:
            self.spec_runtime.drop_state(seq_id)

    def _graph_pad_block(self) -> int:
        return self.backend.graph_pad_block(self.config.num_kvcache_blocks)

    def _graph_pad_slot(self) -> int:
        b = self._graph_pad_block()
        return -1 if b < 0 else b * self.block_size

    def _graph_pad_ctx(self) -> int:
        return self.backend.graph_pad_context_len()

    def prepare_block_tables(self, seqs: list[Sequence]):
        max_len = max(len(seq.block_table) for seq in seqs)
        pad = self._graph_pad_block()
        block_tables = [seq.block_table + [pad] * (max_len - len(seq.block_table)) for seq in seqs]
        block_tables = torch.tensor(
            block_tables, dtype=torch.int32, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        return block_tables

    def _slot_of(self, seq: Sequence, p: int) -> int:
        return seq.block_table[p // self.block_size] * self.block_size + p % self.block_size

    def _fill_bt_row(self, buf, i: int, table: list[int]):
        pad = self._graph_pad_block()
        buf[i, :len(table)] = torch.tensor(table, dtype=torch.int64)
        buf[i, len(table):] = pad

    def _audio_embeds_for(self, seq: Sequence) -> torch.Tensor:
        """编码本序列的音频并缓存在 seq 上：分块 prefill / 抢占重算只编码一次。"""
        cached = getattr(seq, "audio_embeds", None)
        if cached is not None:
            return cached
        encoder = getattr(self.model, "encode_audio", None)
        if encoder is None:
            raise RuntimeError("当前模型不支持音频输入，但请求携带了 audio")
        mel = seq.audio["mel"]
        if not torch.is_tensor(mel):
            mel = torch.as_tensor(mel)
        mel = mel.to(device=self.device, dtype=self.dtype).contiguous()
        with torch.inference_mode():
            seq.audio_embeds = encoder(mel, int(seq.audio["valid_frames"]))
        return seq.audio_embeds

    def prepare_prefill(self, seqs: list[Sequence]):
        input_ids = []
        positions = []
        cu_seqlens_q = [0]
        cu_seqlens_k = [0]
        max_seqlen_q = 0
        max_seqlen_k = 0
        slot_mapping = []
        block_tables = None
        # 多模态：把各序列音频区间与本步 query 区间求交，压平成「扁平批行号 → 音频隐层」。
        audio_embeds = None
        audio_slots: list[int] = []
        flat_offset = 0
        for seq in seqs:
            start = seq.num_cached_tokens
            seqlen_q = seq.num_scheduled_tokens
            end = start + seqlen_q
            seqlen_k = end
            if getattr(seq, "audio", None) is not None:
                embeds = self._audio_embeds_for(seq)
                audio_start, audio_end = seq.audio["audio_span"]
                lo = max(start, audio_start)
                hi = min(end, audio_end)
                if hi > lo:
                    if audio_embeds is None:
                        audio_embeds = []
                    audio_embeds.append(embeds[lo - audio_start:hi - audio_start])
                    audio_slots.extend(
                        range(flat_offset + (lo - start), flat_offset + (hi - start))
                    )
            flat_offset += seqlen_q
            input_ids.extend(seq[start:end])
            positions.extend(range(start, end))
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            if not seq.block_table:    # warmup
                continue
            start_block = start // self.block_size
            end_block = (end + self.block_size - 1) // self.block_size
            for i in range(start_block, end_block):
                slot_start = seq.block_table[i] * self.block_size
                if i == start_block:
                    slot_start += start % self.block_size
                if i != end_block - 1:
                    slot_end = seq.block_table[i] * self.block_size + self.block_size
                else:
                    slot_end = seq.block_table[i] * self.block_size + end - i * self.block_size
                slot_mapping.extend(range(slot_start, slot_end))
        prefix_cache_hit_blocks = sum(
            getattr(seq, "_prefix_cache_hit_pending", 0) for seq in seqs
        )
        prefill_query_tokens = sum(seq.num_scheduled_tokens for seq in seqs)
        prefix_reused_tokens = sum(seq.num_cached_tokens for seq in seqs)
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:    # prefix cache / prior chunk
            block_tables = self.prepare_block_tables(seqs)
            from flashengine.parallel.prefix import canonical_prefix_enabled
            if canonical_prefix_enabled(self.config):
                width = (max_seqlen_k + self.block_size - 1) // self.block_size
                block_tables = block_tables[:, :width].contiguous()
        for seq in seqs:
            seq._prefix_cache_hit_pending = 0
        paged_context = bool(
            block_tables is not None
            and self.backend.supports_paged_context_attn
        )
        prefix_recomputed = bool(
            prefix_reused_tokens
            and not (
                paged_context
                or self.backend.supports_prefix_cache_attn
            )
        )
        input_ids = torch.tensor(
            input_ids, dtype=torch.int64, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        positions = torch.tensor(
            positions, dtype=torch.int64, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        cu_seqlens_q = torch.tensor(
            cu_seqlens_q, dtype=torch.int32, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        cu_seqlens_k = torch.tensor(
            cu_seqlens_k, dtype=torch.int32, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        slot_mapping = torch.tensor(
            slot_mapping,
            dtype=self.backend.graph_slot_mapping_dtype(),
            device="cpu",
            pin_memory=_PIN_MEMORY,
        ).to(self.device, non_blocking=True)
        host_seq_lens_q = torch.tensor(
            [seq.num_scheduled_tokens for seq in seqs], dtype=torch.int32, device="cpu")
        set_context(
            True,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            slot_mapping=slot_mapping,
            context_lens=None,
            block_tables=block_tables,
            block_size=self.block_size,
            host_seq_lens_q=host_seq_lens_q,
            prefill_cache_hit=prefix_cache_hit_blocks > 0,
            prefix_cache_hit_blocks=prefix_cache_hit_blocks,
            prefill_query_tokens=prefill_query_tokens,
            prefix_reused_tokens=prefix_reused_tokens,
            prefix_recomputed=prefix_recomputed,
        )
        if audio_embeds:
            audio_embeds = torch.cat(audio_embeds, dim=0)
            audio_slots = torch.tensor(
                audio_slots, dtype=torch.int64, device="cpu", pin_memory=_PIN_MEMORY
            ).to(self.device, non_blocking=True)
            self._prefill_audio = (audio_embeds, audio_slots)
        else:
            self._prefill_audio = None
        if self.state_runtime:
            self.state_runtime.bind_prefill(get_context(), seqs)
        return input_ids, positions

    def _record_prefill_cache_state(self, seqs: list[Sequence]):
        context = get_context()
        stats = getattr(self, "prefill_cache_stats", None)
        if stats is None:
            stats = self.prefill_cache_stats = {
                "batches": 0,
                "cache_hit_batches": 0,
                "query_tokens": 0,
                "reused_prefix_tokens": 0,
                "splitfuse_batches": 0,
                "prefix_recomputed_batches": 0,
                "prefix_recomputed_tokens": 0,
            }
        stats["batches"] += 1
        if context.prefill_cache_hit:
            stats["cache_hit_batches"] += 1
        stats["query_tokens"] += context.prefill_query_tokens
        stats["reused_prefix_tokens"] += context.prefix_reused_tokens
        if context.splitfuse_used:
            stats["splitfuse_batches"] += 1
        if context.prefix_recomputed:
            stats["prefix_recomputed_batches"] += 1
            stats["prefix_recomputed_tokens"] += context.prefix_reused_tokens
        for seq in seqs:
            seq.prefill_query_tokens += seq.num_scheduled_tokens
            seq.prefill_splitfuse_used |= context.splitfuse_used
            seq.prefill_prefix_recomputed |= context.prefix_recomputed

    def prepare_decode(self, seqs: list[Sequence]):
        n = len(seqs)
        if self.state_runtime:
            self.state_runtime.prepare_decode(seqs)
        blob = self._dblob
        ids_v = blob.view_i64('ids')
        pos_v = blob.view_i64('pos')
        ctx_v = blob.view_i64('ctx')
        ctx_cu_v = blob.view_i64('ctx_cu')
        slots_v = blob.view_i64('slots')
        bt = blob.view_i64('bt', (self._pin_M, self._pin_W))
        for i, seq in enumerate(seqs):
            ids_v[i] = seq.last_token
            pos_v[i] = len(seq) - 1
            ctx_v[i] = len(seq)
            slots_v[i] = self._slot_of(seq, len(seq) - 1)
            self._fill_bt_row(bt, i, seq.block_table)
        ctx_cu_v[0] = 0
        for i in range(n):
            ctx_cu_v[i + 1] = ctx_cu_v[i] + ctx_v[i]
        if self.graphs is not None:
            gv = self.graph_vars
            bucket = _bucket(self.graph_bs, n)
            if bucket is not None:
                with torch.inference_mode():
                    if n < bucket:
                        pad_slot = self._graph_pad_slot()
                        pad_ctx = self._graph_pad_ctx()
                        pad_block = self._graph_pad_block()
                        slots_v[n:bucket].fill_(pad_slot)
                        ctx_v[n:bucket].fill_(pad_ctx)
                        ids_v[n:bucket].zero_()
                        pos_v[n:bucket].zero_()
                        bt[n:, :].fill_(pad_block)
                        ctx_cu_v[n + 1:bucket + 1].fill_(ctx_cu_v[n])
                    else:
                        ctx_cu_v[bucket + 1:].zero_()
                    self._graph_bs_active = bucket
                    set_context(False,
                                slot_mapping=gv['slot_mapping'][:bucket],
                                context_lens=gv['context_lens'][:bucket],
                                block_tables=gv['block_tables'][:bucket],
                                cu_seqlens_q=gv['cu_seqlens_q'][:bucket + 1],
                                cu_seqlens_k=gv['cu_seqlens_k'][:bucket + 1],
                                max_context_len=self._ctx_bound(),
                                use_cuda_graph=True,
                                block_size=self.block_size)
                    if self.state_runtime:
                        self.state_runtime.bind_decode(get_context(), bucket)
                return gv['input_ids'][:n], gv['positions'][:n]
        with torch.inference_mode():
            slot_dtype = self.backend.graph_slot_mapping_dtype()
            input_ids = ids_v[:n].to(self.device, non_blocking=True)
            positions = pos_v[:n].to(self.device, non_blocking=True)
            slot_mapping = slots_v[:n].to(self.device, non_blocking=True).to(slot_dtype)
            context_lens = ctx_v[:n].to(self.device, non_blocking=True).to(torch.int32)
            block_tables = bt[:n].to(self.device, non_blocking=True).to(torch.int32)
            cu_seqlens_q = torch.arange(n + 1, dtype=torch.int32, device=self.device)
            cu_seqlens_k = ctx_cu_v[:n + 1].to(
                self.device, non_blocking=True
            ).to(torch.int32)
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens,
                    block_tables=block_tables,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=cu_seqlens_k,
                    max_context_len=self._ctx_bound(),
                    block_size=self.block_size,
                    # 主机已知的本步位置：eager 单 token RoPE 直接取主机表视图，
                    # 不必为取一行位置再发一次设备 gather。图路径不传（图内按设备
                    # positions 动态取表，避免把主机位置固化进图）。
                    host_positions=tuple(len(seq) - 1 for seq in seqs))
        if self.state_runtime:
            self.state_runtime.bind_decode(get_context(), n)
        return input_ids, positions

    def prepare_sample(self, seqs: list[Sequence], is_prefill: bool = False):
        vocab = self.config.model_config.vocab_size
        n = len(seqs)
        blob = self._dblob
        M = self._pin_M
        temps_v = blob.view_f32('temperatures')
        topps_v = blob.view_f32('top_ps')
        topks_v = blob.view_i64('topks')
        for i, seq in enumerate(seqs):
            temps_v[i] = seq.temperature
            topps_v[i] = seq.top_p
            topks_v[i] = seq.top_k if seq.top_k > 0 else vocab
        if not is_prefill and self.graphs is not None:
            gv = self.graph_vars
            return gv['temperatures'][:n], gv['top_ps'][:n], gv['top_ks'][:n]
        with torch.inference_mode():
            off = blob.offset('topks')
            return (blob.f32[:n].to(self.device, non_blocking=True),
                    blob.f32[M:M + n].to(self.device, non_blocking=True),
                    blob.i64[off:off + n].to(self.device, non_blocking=True))

    def _model_forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        audio_embeds: torch.Tensor | None = None,
        audio_slots: torch.Tensor | None = None,
    ):
        """统一前向入口：无音频时与原签名完全一致，不改变既有模型调用路径。"""
        if audio_embeds is None:
            return self.model(input_ids, positions)
        return self.model(
            input_ids, positions, audio_embeds=audio_embeds, audio_slots=audio_slots
        )

    @torch.inference_mode()
    def run_model(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
        audio_embeds: torch.Tensor | None = None,
        audio_slots: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, bool]:
        if is_prefill or self.enforce_eager or input_ids.size(0) > self._graph_max_bs:
            return self.model.compute_logits(
                self._model_forward(input_ids, positions, audio_embeds, audio_slots)
            ), False
        # LoRA 批次暂不走捕获图：适配器下标是每步才更新的路由信息，图内尚未接。
        if self.lora is not None and get_active_mask() is not None:
            return self.model.compute_logits(
                self._model_forward(input_ids, positions, audio_embeds, audio_slots)
            ), False
        if self.graphs is None:    # 捕获失败降级：decode 全部走 eager 前向
            if self.graph_capture_attempted:
                self.decode_graph_stats["fallback"] += 1
            return self.model.compute_logits(
                self._model_forward(input_ids, positions, audio_embeds, audio_slots)
            ), False

        bs = input_ids.size(0)
        gv = self.graph_vars

        graph_bs = _bucket(self.graph_bs, bs)
        if graph_bs is None:
            self.decode_graph_stats["fallback"] += 1
            return self.model.compute_logits(
                self._model_forward(input_ids, positions, audio_embeds, audio_slots)
            ), False
        if input_ids.data_ptr() != gv["input_ids"].data_ptr():
            self.decode_graph_stats["fallback"] += 1
            return self.model.compute_logits(
                self._model_forward(input_ids, positions, audio_embeds, audio_slots)
            ), False

        self._dblob.h2d()
        greedy = self._decode_batch_greedy and graph_bs in self.decode_greedy_graphs
        graphs = self.decode_greedy_graphs if greedy else self.graphs
        graphs[graph_bs].replay()
        if greedy:
            self.decode_graph_stats["greedy_replays"] += 1
        self.decode_graph_stats["replay"] += 1
        bucket_hits = self.decode_graph_stats["bucket_hits"]
        bucket_hits[graph_bs] = bucket_hits.get(graph_bs, 0) + 1
        if self.graph_sample:
            return gv["token_ids"][:bs], True
        return self.model.compute_logits(gv["outputs"][:bs]), False

    def _set_lora_indices(self, seqs, is_prefill: bool, num_rows: int) -> None:
        """按本步批组成铺开逐 token 的适配器下标（0 = 基座）。

        prefill 用每条序列本步调度的 token 数展开，decode 每条序列一行；行数
        与本次前向的 input_ids 对齐（图路径回落 eager 时可能带 padding 行，
        补 0 让 padding 走基座权重，不污染真实序列）。
        """
        from flashengine.lora import clear_active_mask, set_active_mask

        if self.lora is None:
            return
        if not any(getattr(seq, "lora_id", 0) for seq in seqs):
            clear_active_mask()
            return
        ids = []
        for seq in seqs:
            n = seq.num_scheduled_tokens if is_prefill else 1
            ids.extend([getattr(seq, "lora_id", 0)] * n)
        if len(ids) < num_rows:
            ids.extend([0] * (num_rows - len(ids)))
        elif len(ids) > num_rows:
            ids = ids[:num_rows]
        # 掩码在主机侧拼好、走常驻 pinned 缓冲异步下发：图内外都只做一次 mul，
        # 既不在图内做整数比较（回放语义会错），也不每步新建张量同步拷贝。
        set_active_mask(self.lora.fill_mask(ids))

    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        self._decode_batch_greedy = all(seq.temperature <= 1e-10 for seq in seqs)
        lora_active = (self.lora is not None
                       and any(getattr(seq, "lora_id", 0) for seq in seqs))
        if not is_prefill and self.graph_runner is not None:
            graph_result = self.graph_runner.try_run(seqs)
            if graph_result is not None:
                result, sampled = graph_result
                if sampled and self.config.enable_constraints:
                    raise RuntimeError("图执行器返回了未经约束掩码处理的 token")
                if self.rank == 0:
                    if sampled:
                        token_ids = self._readback_tokens(result)
                    else:
                        # greedy 批不必准备采样参数，采样入口内部直接走后端 argmax。
                        token_ids = self._sample_logits(result, seqs)
                else:
                    token_ids = None
                reset_context()
                clear_active_mask()
                return token_ids
        if not is_prefill and self.require_native_decode_graph:
            raise RuntimeError("Ordinary Ascend310P decode graph unavailable for this batch; eager fallback disabled")
        audio_embeds = audio_slots = None
        if is_prefill:
            input_ids, positions = self.prepare_prefill(seqs)
            audio_embeds, audio_slots = getattr(self, "_prefill_audio", None) or (None, None)
        else:
            input_ids, positions = self.prepare_decode(seqs)
        # 纯 greedy 批无需采样参数（图内采样仍需要，故 graph_sample 保留准备）。
        needs_sample = self.graph_sample or any(seq.temperature > 1e-10 for seq in seqs)
        sample = (self.prepare_sample(seqs, is_prefill)
                  if self.rank == 0 and needs_sample else None)
        self._set_lora_indices(seqs, is_prefill, input_ids.size(0))
        result, sampled = self.run_model(
            input_ids, positions, is_prefill,
            audio_embeds=audio_embeds, audio_slots=audio_slots,
        )
        if sampled and self.config.enable_constraints:
            raise RuntimeError("图执行器返回了未经约束掩码处理的 token")
        if is_prefill:
            if self.state_runtime:
                self.state_runtime.finish_prefill()
            self._record_prefill_cache_state(seqs)
        if self.rank == 0:
            token_ids = (self._readback_tokens(result) if sampled
                         else self._sample_logits(result, seqs, is_prefill, sample))
        else:
            token_ids = None
        reset_context()
        clear_active_mask()
        return token_ids

    def _sample_logits(self, logits, seqs, is_prefill: bool = False, prepared=None):
        """统一采样入口：整批 greedy 直接走后端 argmax 读回。

        greedy 快路径不排序、不生成随机数、也不准备采样参数；只有需要随机采样时
        才准备参数。图内采样仍由图本身产出 token_id，不经过这里。
        开启禁词约束时，先按各序列当前状态在 logits 上加偏置；状态的推进交给引擎在
        提交之后按真实 token 历史回填（提交会被 EOS/窗口截断，必须以后者为准）。
        """
        if self.word_filter is not None:
            if logits.dim() != 2 or logits.shape[0] != len(seqs):
                # 绝不静默放行：形状对不上说明这条路径没走掩码（图内采样/TP gather 等）。
                raise RuntimeError(
                    f"禁词约束要求 [请求数, 词表] 的 logits，收到 {tuple(logits.shape)}；"
                    "该采样路径无法应用掩码，请关闭投机图或改用 greedy")
            states = torch.tensor([getattr(seq, "constraint_state", 0) for seq in seqs],
                                  dtype=torch.int64, device=logits.device)
            logits = logits + self._constraint_bias.index_select(0, states)
        if self.path_constraints_enabled:
            logits = self._apply_path_masks(logits, seqs)
        return self._sample_prepared(logits, seqs, is_prefill, prepared)

    def _path_bitmask_applier(self, rows: int):
        """按需扩容的打包位图缓冲（int32，vocab/32 个字）。"""
        if self._path_bitmask is None or self._path_bitmask_rows < rows:
            from flashengine.structured.bitmask import BitmaskApplier

            self._path_bitmask_rows = max(rows, self._path_bitmask_rows)
            self._path_bitmask = BitmaskApplier(
                self._path_bitmask_rows,
                self.config.model_config.vocab_size,
                device=self.device,
            )
        return self._path_bitmask

    def _apply_path_masks(self, logits, seqs):
        """按结构化约束状态落掩码：vLLM 口径的 int32 打包位图 + 图外 apply。

        位图在主机侧按状态填好（每状态缓存），一次 H2D；CUDA 用 Triton kernel 把不允许
        的位置写 -inf，其它后端退回 torch 展开。掩码/采样都在图外——图内采样开启时这条
        路径根本走不到（config.enable_path_constraints 会关掉图内采样）。
        """
        if logits.dim() != 2 or logits.shape[0] != len(seqs):
            raise RuntimeError(
                f"结构化约束要求 [请求数, 词表] 的 logits，收到 {tuple(logits.shape)}；"
                "该采样路径无法应用掩码")
        rows = []
        touched = False
        for seq in seqs:
            constraint = getattr(seq, "path_constraint", None)
            if constraint is None:
                rows.append(None)          # 全允许
                continue
            state = getattr(seq, "path_state", None)
            if state is None:
                state = constraint.initial_state()
            rows.append((constraint, state))
            touched = True
        if not touched:
            return logits
        if logits.shape[1] != self.config.model_config.vocab_size:
            raise RuntimeError(
                f"约束词表大小 {self.config.model_config.vocab_size} 与 logits 词表 "
                f"{logits.shape[1]} 不一致；请检查 tokenizer 与模型 config")
        applier = self._path_bitmask_applier(len(rows))
        applier.fill(rows, device=logits.device)
        return applier.apply(logits, len(rows))

    def _apply_spec_path_masks(self, logits, seqs, draft_tokens):
        """投机 verify 的多行掩码：行 j = 已提交前缀再吃掉 d1..d{j-1}。

        状态不可变，所以"乐观推进"不需要 rollback：推演出来的行状态用完即弃，真正提交
        后由 `_sync_path_states` 用真实 token 推进。行数 = len(seqs) * (k+1)，与
        verify logits 的行序（按序列连续、每序列 0..k）一致。
        """
        k = self.config.spec_num_tokens
        rows_per_seq = k + 1
        if logits.shape[0] != len(seqs) * rows_per_seq:
            raise RuntimeError(
                f"投机约束掩码要求 [{len(seqs)}*{rows_per_seq}, 词表] 的 logits，"
                f"收到 {tuple(logits.shape)}")
        rows = []
        touched = False
        for seq, drafts in zip(seqs, draft_tokens):
            constraint = getattr(seq, "path_constraint", None)
            if constraint is None:
                rows.extend([None] * rows_per_seq)
                continue
            state = getattr(seq, "path_state", None)
            if state is None:
                state = constraint.initial_state()
            states = constraint.spec_states(state, drafts)
            rows.extend((constraint, item) for item in states)
            touched = True
        if not touched:
            return logits
        applier = self._path_bitmask_applier(len(rows))
        applier.fill(rows, device=logits.device)
        return applier.apply(logits, len(rows))

    def _sample_prepared(self, logits, seqs, is_prefill=False, prepared=None):
        if all(seq.temperature <= 1e-10 for seq in seqs):
            return self.backend.greedy_tokens(logits)
        sample = (prepared if prepared is not None
                  else self.prepare_sample(seqs, is_prefill))
        return self.sampler(logits, *sample).tolist()

    @torch.inference_mode()
    def run_prefill_spec(self, seqs: list[Sequence]) -> list[int]:
        # 投机 prefill 同样要按 seq 路由适配器（每 seq 的 chunk token 数展开）。
        self._set_lora_indices(seqs, True, sum(seq.num_scheduled_tokens for seq in seqs))
        try:
            return self.spec_runtime.prefill(seqs)
        finally:
            clear_active_mask()

    def _set_spec_lora_indices(self, seqs: list[Sequence]) -> None:
        """投机整轮 verify 的逐行路由：每 seq 连续 k+1 行（anchor + 提案）。"""
        if self.lora is None:
            clear_active_mask()
            return
        ids = [getattr(seq, "lora_id", 0) for seq in seqs]
        if not any(ids):
            clear_active_mask()
            return
        rows = int(self.config.spec_num_tokens) + 1
        expanded = [sid for sid in ids for _ in range(rows)]
        set_active_mask(self.lora.fill_mask(expanded))

    @torch.inference_mode()
    def _run_prefill_eagle(self, seqs: list[Sequence]) -> list[int]:
        assert self.rank == 0
        input_ids, positions = self.prepare_prefill(seqs)
        hidden, aux = self.model(input_ids, positions)
        logits = self.model.compute_logits(hidden)
        token_ids = self._sample_logits(logits, seqs, True)
        offsets = list(accumulate([0] + [seq.num_scheduled_tokens for seq in seqs]))
        seed = self.draft_model.project_aux(aux)
        shifted = []
        for i, seq in enumerate(seqs):
            off0, off1 = offsets[i], offsets[i + 1]
            prompt_end = seq.num_cached_tokens + seq.num_scheduled_tokens
            tail_token = (
                seq.token_ids[prompt_end]
                if prompt_end < seq.num_tokens
                else token_ids[i]
            )
            shifted.append(torch.cat([input_ids[off0 + 1:off1],
                                      input_ids.new_tensor(tail_token).view(1)]))
        self.draft_model.forward_prefill(positions, seed, torch.cat(shifted))
        self._record_prefill_cache_state(seqs)
        reset_context()
        for i, seq in enumerate(seqs):
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                self.spec_hidden[seq.seq_id] = aux[offsets[i + 1] - 1:offsets[i + 1]].clone()
                seq.spec_cold = True
        return token_ids

    @torch.inference_mode()
    def spec_round(self, seqs: list[Sequence]) -> list[list[int]]:
        self._spec_batch_greedy = all(seq.temperature <= 1e-10 for seq in seqs)
        self._set_spec_lora_indices(seqs)
        constrained = any(
            getattr(seq, "path_constraint", None) is not None for seq in seqs)
        try:
            sampling_compatible = self.graph_sample or self._spec_batch_greedy
            if constrained:
                self.spec_graph_stats["constrained_rounds"] += 1
                bucket = self._bucket_for_spec(len(seqs)) if self.spec_path_graphs else None
                if (sampling_compatible and bucket is not None
                        and (self.spec_runtime.block_draft or not any(seq.spec_cold for seq in seqs))):
                    execute = self._df_round_graph if self.spec_runtime.block_draft else self._spec_round_graph
                    result = execute(seqs, bucket, constrained=True)
                else:
                    execute = self._df_round_eager if self.spec_runtime.block_draft else self._spec_round_eager
                    result = execute(seqs)
            else:
                result = self.spec_runtime.round(seqs, sampling_compatible)
        finally:
            clear_active_mask()
        self._record_spec_acceptance(result)
        return result

    def _record_spec_acceptance(self, result):
        stats = self.spec_accept_stats
        for tokens in result:
            accepted = len(tokens) - 1
            stats["rounds"] += 1
            stats["committed"] += len(tokens)
            stats["accepted"] += accepted
            for position in range(accepted):
                stats["positions"][position] += 1

    def _bucket_for_spec(self, batch_size):
        return _bucket(self.spec_graph_bs, batch_size)

    @torch.inference_mode()
    def context_limited_spec_round(self, seqs):
        # 固定宽度 verify 不应越过窗口；剩余不足一整轮时只消费当前 anchor。
        try:
            self._set_lora_indices(seqs, False, len(seqs))
            ids, positions = self.prepare_decode(seqs)
            if self.state_runtime:
                get_context().gdn_host_slots = tuple(
                    self.state_runtime.get_slot(seq) for seq in seqs)
            hidden, _ = self.model(ids, positions)
            logits = self.model.compute_logits(hidden)
            tokens = self._sample_logits(logits, seqs)
        finally:
            reset_context()
            clear_active_mask()
        result = [[token] for token in tokens]
        within_draft_limit = [tokens for seq, tokens in zip(seqs, result)
                              if not getattr(seq, "draft_page_limit_reached", False)]
        self._record_spec_acceptance(within_draft_limit)
        self.spec_graph_stats["eager_rounds"] += 1
        self.spec_graph_stats["context_limited_rounds"] += bool(within_draft_limit)
        self.spec_graph_stats["draft_page_limit_rounds"] += len(result) - len(within_draft_limit)
        return result

    def _fill_spec_meta(self, seqs):
        # The host blob is CPU/pinned memory. NumPy views avoid a tiny torch
        # dispatch per scalar while preserving the same backing addresses.
        blob = self._sblob
        rows, M, W = self.config.spec_num_tokens + 1, self._pin_M, self._pin_W
        n = len(seqs)
        def iv(name, shape=None):
            return blob.view_i64(name, shape).numpy()
        def fv(name, shape=None):
            return blob.view_f32(name, shape).numpy()
        tokens, topks = iv("chain_tokens"), iv("ctopks")
        temps, topps = fv("ctemps"), fv("ctopps")
        pos, slots = iv("v_pos", (M, rows)), iv("v_slots", (M, rows))
        vtemps, vtopps = fv("v_temps", (M, rows)), fv("v_topps", (M, rows))
        vtopks = iv("v_topks", (M, rows))
        cu, ctx = iv("v_cu_k"), iv("v_ctx_lens", (M, rows))
        tables = iv("btables", (M, W))
        expanded = iv("v_btables_exp", (M, rows, W)) if self._host_expanded_verify_tables() else None
        vocab, dvocab = self.config.model_config.vocab_size, self.draft_config.draft_vocab_size
        pad = self._graph_pad_block()
        chain = None
        if not self.config.spec_is_block_draft:
            k = rows - 1
            chain = [iv(name, (k, M)) for name in
                     ("chain_pos", "chain_ctxlen", "chain_slots")]
        total = 0
        cu[0] = 0
        for i, seq in enumerate(seqs):
            length = len(seq)
            tokens[i] = seq.last_token
            topks[i] = seq.top_k if 0 < seq.top_k < dvocab else dvocab
            temps[i] = seq.temperature
            topps[i] = seq.top_p
            positions = range(length - 1, length - 1 + rows)
            pos[i] = list(positions)
            slots[i] = [self._slot_of(seq, p) for p in positions]
            vtemps[i].fill(seq.temperature)
            vtopps[i].fill(seq.top_p)
            vtopks[i].fill(seq.top_k if seq.top_k > 0 else vocab)
            ctx[i] = list(range(length, length + rows))
            if chain is not None:
                cp, cc, cs = chain
                for step in range(1, rows - 1):
                    p = length + step - 2
                    cp[step, i], cc[step, i] = p, p + 1
                    cs[step, i] = self._slot_of(seq, p)
            total += length + rows - 1
            cu[i + 1] = total
            table = seq.block_table
            tables[i, :len(table)] = table
            tables[i, len(table):].fill(pad)
            if expanded is not None:
                expanded[i] = tables[i]
        if self.word_filter is not None:
            self._sg['cstate'][:n].copy_(torch.tensor(
                [getattr(seq, "constraint_state", 0) for seq in seqs],
                dtype=torch.int64, device=self.device))
        return n

    def _load_spec_carry(self, seqs: list[Sequence], n: int):
        g = self._sg
        g['carry_seed'][:n] = torch.cat([self.spec_carry[seq.seq_id][0] for seq in seqs], dim=0)
        g['drafted_ids'][0][:n] = torch.tensor(
            [self.spec_carry[seq.seq_id][1] for seq in seqs], dtype=torch.int64)

    def _push_spec_meta(self):
        # 链式 decode 的累计长度在 host 展开，图内仅复制固定形状元数据。
        blob = self._sblob
        k, M = self.config.spec_num_tokens, self._pin_M
        if not self.config.spec_is_block_draft:
            lengths = blob.view_i64('chain_ctxlen', (k, M))
            cumulative = blob.view_i64('chain_cu_k', (k, M + 1))
            cumulative[:, 0] = 0
            torch.cumsum(lengths, dim=1, out=cumulative[:, 1:])
        self._sblob.h2d()

    def _profile_add(self, stats, name, elapsed_ms):
        row = stats.setdefault(name, [0, 0.0])
        row[0] += 1
        row[1] += elapsed_ms

    def _readback_tokens(self, tokens):
        """Overlap immutable host preparation with the already enqueued round.

        Never allow a new graph replay or KV mutation before this readback
        completes. The event and pinned buffer are shared only by the runner
        thread, and only reused after the previous event has completed.
        """
        profile = self._host_profile_enabled
        if self._overlap_pending is None or not self._overlap_pending():
            if not profile:
                return tokens.tolist()
            t0 = time.perf_counter()
            self.backend.synchronize()
            t1 = time.perf_counter()
            out = tokens.tolist()
            t2 = time.perf_counter()
            self._profile_add(self._readback_profile_stats, "device_wait", (t1 - t0) * 1000)
            self._profile_add(self._readback_profile_stats, "tolist", (t2 - t1) * 1000)
            return out
        if not _PIN_MEMORY:
            if not profile:
                self._overlap_host()
                return tokens.tolist()
            t0 = time.perf_counter()
            self._overlap_host()
            t1 = time.perf_counter()
            self.backend.synchronize()
            t2 = time.perf_counter()
            out = tokens.tolist()
            t3 = time.perf_counter()
            self._profile_add(self._readback_profile_stats, "overlap_host", (t1 - t0) * 1000)
            self._profile_add(self._readback_profile_stats, "device_wait", (t2 - t1) * 1000)
            self._profile_add(self._readback_profile_stats, "tolist", (t3 - t2) * 1000)
            return out
        key = (tuple(tokens.shape), tokens.dtype)
        host = self._readback_host.get(key)
        if host is None:
            host = torch.empty(tokens.shape, dtype=tokens.dtype,
                               device="cpu", pin_memory=True)
            self._readback_host[key] = host
        if self._readback_event is None:
            self._readback_event = self.backend.new_readback_event()
        if not profile:
            host.copy_(tokens, non_blocking=True)
            self._readback_event.record()
            try:
                self._overlap_host()
            finally:
                self._readback_event.synchronize()
            return host.tolist()
        t0 = time.perf_counter()
        host.copy_(tokens, non_blocking=True)
        self._readback_event.record()
        t1 = time.perf_counter()
        self._overlap_host()
        t2 = time.perf_counter()
        self._readback_event.synchronize()
        t3 = time.perf_counter()
        out = host.tolist()
        t4 = time.perf_counter()
        self._profile_add(self._readback_profile_stats, "queue_copy", (t1 - t0) * 1000)
        self._profile_add(self._readback_profile_stats, "overlap_host", (t2 - t1) * 1000)
        self._profile_add(self._readback_profile_stats, "device_wait", (t3 - t2) * 1000)
        self._profile_add(self._readback_profile_stats, "tolist", (t4 - t3) * 1000)
        return out

    def _readback_spec_commit(self, seqs: list[Sequence]) -> list[list[int]]:
        g = self._sg
        rows = self.config.spec_num_tokens + 1
        block_draft = self.config.spec_is_block_draft
        results = []
        profile = self._host_profile_enabled
        t_start = time.perf_counter() if profile else 0.0
        # Stable per-request staging is queued before the token readback,
        # so host commit never launches a fresh variable-size device clone.
        if block_draft:
            for i, seq in enumerate(seqs):
                source = g['v_aux'][i * rows:(i + 1) * rows]
                buf = self._df_pending_buffers.get(seq.seq_id)
                if buf is None:
                    buf = torch.empty_like(source)
                    self._df_pending_buffers[seq.seq_id] = buf
                buf.copy_(source)
        if profile:
            t_stage = time.perf_counter()
            self._profile_add(self._readback_profile_stats, "stage_copy",
                              (t_stage - t_start) * 1000)
            t_read0 = time.perf_counter()
        row_list = self._readback_tokens(g['commit_buf'][:len(seqs)])
        if profile:
            t_read1 = time.perf_counter()
        for i, (seq, row) in enumerate(zip(seqs, row_list)):
            count = row[rows]
            seq._verified_end = len(seq) - 1 + count
            seq._verified_row = i
            results.append(row[:count])
            base = i * rows
            if block_draft:
                self.spec_ctx_pending[seq.seq_id] = self._df_pending_buffers[seq.seq_id][:count]
            else:
                self.spec_carry[seq.seq_id] = (g['carry_seed'][i:i + 1].clone(), row[rows + 1])
                self.spec_hidden[seq.seq_id] = g['v_aux'][base + count - 1:base + count].clone()
            seq.num_scheduled_tokens = 0
        if block_draft and self.state_runtime and not self.state_runtime.device_commit:
            self.state_runtime.commit_verify(seqs, [len(tokens) for tokens in results])
        if profile:
            self._profile_add(self._readback_profile_stats, "commit_host",
                              (time.perf_counter() - t_read1) * 1000)
        return results

    @torch.inference_mode()
    def _spec_round_eager(self, seqs: list[Sequence]) -> list[list[int]]:
        assert self.rank == 0
        n = len(seqs)
        if n == 0:
            return []
        self.spec_graph_stats["eager_rounds"] += 1
        lens = [len(seq) for seq in seqs]

        draft_vocab = self.draft_config.draft_vocab_size
        temperatures = torch.tensor(
            [seq.temperature for seq in seqs],
            dtype=torch.float32,
            device="cpu",
            pin_memory=_PIN_MEMORY,
        ).to(self.device, non_blocking=True)
        top_ps = torch.tensor(
            [seq.top_p for seq in seqs],
            dtype=torch.float32,
            device="cpu",
            pin_memory=_PIN_MEMORY,
        ).to(self.device, non_blocking=True)
        top_ks_draft = torch.tensor(
            [seq.top_k if 0 < seq.top_k < draft_vocab else draft_vocab for seq in seqs],
            dtype=torch.int64, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        h_seed = torch.cat([self.spec_hidden[seq.seq_id] for seq in seqs], dim=0)
        seed = self.draft_model.project_aux(h_seed)
        slot_dtype = self.backend.graph_slot_mapping_dtype()
        p = torch.tensor(
            [l - 2 for l in lens], dtype=torch.int64, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        ctx = torch.tensor(
            [l - 1 for l in lens], dtype=torch.int32, device="cpu", pin_memory=_PIN_MEMORY
        ).to(self.device, non_blocking=True)
        # 1D slot_indices（Ascend ATB 硬性要求；[n,1] 会 ReshapeAndCache setup failed）
        slots = torch.tensor(
            [self._slot_of(seq, l - 2) for seq, l in zip(seqs, lens)],
            dtype=slot_dtype,
            device="cpu",
            pin_memory=_PIN_MEMORY,
        ).to(self.device, non_blocking=True)
        tokens = torch.tensor(
            [seq.last_token for seq in seqs],
            dtype=torch.int64,
            device="cpu",
            pin_memory=_PIN_MEMORY,
        ).to(self.device, non_blocking=True)
        set_context(False, slot_mapping=slots, context_lens=ctx,
                    block_tables=self.prepare_block_tables(seqs),
                    max_context_len=self._ctx_bound(),
                    block_size=self.block_size)
        row_m_hidden, draft_logits = self.draft_model.forward_decode(p, seed, tokens)
        row_m_hidden = row_m_hidden.clone()
        draft_ids = self.sampler.forward_native(draft_logits, temperatures, top_ps, top_ks_draft)
        draft1 = self.draft_model.map_to_target_ids(draft_ids)

        g = self._sg
        g['carry_seed'][:n] = seed
        g['drafted_ids'][0][:n] = draft1

        self._fill_spec_meta(seqs)
        self._push_spec_meta()
        self._sg_round(n, use_cuda_graph=False, seqs=seqs)
        results = self._readback_spec_commit(seqs)
        for i, seq in enumerate(seqs):
            self.spec_carry[seq.seq_id] = (row_m_hidden[i:i + 1], draft1[i].item())
        reset_context()
        for seq in seqs:
            seq.spec_cold = False
        return results


    def _df_ctx_get_or_alloc(self, seq: Sequence) -> int:
        slot = self.draft_ctx_slots.get(seq.seq_id)
        if slot is None:
            try:
                slot = self._df_ctx_free.pop()
            except KeyError:
                raise RuntimeError(
                    "Draft-context slots are exhausted; live sequences exceeded "
                    f"max_num_seqs={self.config.max_num_seqs}."
                ) from None
            self.draft_ctx_slots[seq.seq_id] = slot
        return slot

    def draft_prefix_tail_validator(self):
        if self._df_ring is not None and self.config.enable_prefix_cache:
            return self._longest_draft_prefix
        return None

    def _longest_draft_prefix(self, candidates, state_validator=None):
        return self._df_ring.longest_restorable_prefix(
            candidates, self.has_dflash_prefix_snapshot, state_validator)

    def _save_ring_prefix_block(self, block_id, block_hash, aux):
        size = aux.numel() * aux.element_size()
        if self.has_dflash_prefix_snapshot(block_id, block_hash):
            return
        old = self._df_prefix_snapshots.pop(block_id, None)
        if old is not None:
            self._df_prefix_snapshot_bytes -= old[3]
        if size > self._df_prefix_snapshot_limit:
            return
        while self._df_prefix_snapshot_bytes + size > self._df_prefix_snapshot_limit:
            _, evicted = self._df_prefix_snapshots.popitem(last=False)
            self._df_prefix_snapshot_bytes -= evicted[3]
            self.df_prefix_snapshot_stats["evicted"] += 1
        # Publish an event-backed host snapshot. Readers wait for this copy
        # before touching its data. No device-wide synchronization on commit.
        event = None
        if (aux.is_cuda and getattr(getattr(self, "backend", None),
                                    "supports_async_prefix_snapshots", False)):
            host = torch.empty(aux.shape, dtype=aux.dtype, device="cpu", pin_memory=True)
            host.copy_(aux.detach(), non_blocking=True)
            event = self.backend.new_readback_event()
            event.record()
        else:
            host = aux.detach().to("cpu", copy=True)
        self._df_prefix_snapshots[block_id] = (block_hash, host, event, size)
        self._df_prefix_snapshot_bytes += size
        self.df_prefix_snapshot_stats["saved"] += 1

    @torch.inference_mode()
    def _save_ring_prefix_aux(self, seq, aux, start=None):
        if not self.config.enable_prefix_cache or not seq.block_table or getattr(seq, "skip_prefix_cache", False):
            return
        start = seq.num_cached_tokens if start is None else start
        end = start + aux.size(0)
        page = self.block_size
        first = max(0, self._df_ring.prefix_start(end) - page)
        partial = self._df_prefix_partial.pop(seq.seq_id, None)
        count, h = self._df_prefix_hash_cursor.get(seq.seq_id, (0, -1))
        if end // page > start // page:
            if count != start // page:
                h = -1
                for i in range(start // page):
                    h = BlockManager.compute_hash(seq.block(i), h, getattr(seq, "lora_id", 0))
                count = start // page
            for i in range(count, end // page):
                h = BlockManager.compute_hash(seq.block(i), h, getattr(seq, "lora_id", 0))
                begin, stop = i * page, (i + 1) * page
                if begin < first or stop <= start:
                    continue
                if begin < start:
                    if partial is None or partial[0] != begin or partial[1] != start - begin:
                        continue
                    buf = partial[2]
                    buf[start - begin:].copy_(aux[:stop - start])
                    piece = buf
                else:
                    piece = aux[begin - start:stop - start]
                self._save_ring_prefix_block(seq.block_table[i], h, piece)
            self._df_prefix_hash_cursor[seq.seq_id] = (end // page, h)
        tail_begin = end // page * page
        if tail_begin < end:
            lo = max(start, tail_begin)
            if tail_begin < start:
                if partial is None or partial[0] != tail_begin or partial[1] != start - tail_begin:
                    return
                buf = partial[2]
            else:
                buf = aux.new_empty((page, *aux.shape[1:]))
            buf[lo - tail_begin:end - tail_begin].copy_(aux[lo - start:])
            self._df_prefix_partial[seq.seq_id] = (tail_begin, end - tail_begin, buf)

    @torch.inference_mode()
    def tp_commit_spec_prefix(self, seq, start, end):
        self.commit_spec_prefix(seq, start, end)
        self.backend.synchronize()

    @torch.inference_mode()
    def commit_spec_prefix(self, seq, start, end):
        if not self.config.enable_prefix_cache or seq.skip_prefix_cache:
            return
        if not self.config.spec_is_block_draft:
            return
        pending = self.spec_ctx_pending.get(seq.seq_id)
        if pending is not None:
            if self._df_ring is not None:
                self._save_ring_prefix_aux(seq, pending[:end - start], start)
            elif end // self.block_size > start // self.block_size:
                # Accepted auxiliary rows must become draft KV before the
                # shared physical page can be published to another request.
                positions = torch.arange(start, end, dtype=torch.int64, device=self.device)
                slot = self.draft_ctx_slots[seq.seq_id]
                if self.dflash_paged:
                    slots = torch.tensor([self._slot_of(seq, i) for i in range(start, end)],
                                         dtype=self.backend.graph_slot_mapping_dtype(), device=self.device)
                else:
                    slots = torch.full((end - start,), slot, dtype=torch.int64, device=self.device)
                self.draft_model.project_context_kv(pending[:end - start], positions, slots)
                if not self.dflash_paged:
                    old = seq.num_scheduled_tokens
                    seq.num_scheduled_tokens = end - start
                    try:
                        self.save_dflash_prefix_snapshots([seq])
                    finally:
                        seq.num_scheduled_tokens = old
        # GDN checkpoints must be taken from the exact accepted row, before
        # another verify batch overwrites scratch. See commit_verify_prefix.
        if self.state_runtime is not None:
            self.state_runtime.commit_verify_prefix(seq, start, end)

    def _project_ring_context(self, aux, positions, slot, start):
        if not aux.size(0):
            return
        if self.dflash_paged:
            slots = torch.tensor(
                [self._df_ring.physical_slot(slot, pos)
                 for pos in range(start, start + aux.size(0))],
                dtype=self.backend.graph_slot_mapping_dtype(), device="cpu",
                pin_memory=_PIN_MEMORY,
            ).to(self.device, non_blocking=True)
        else:
            slots = torch.full((aux.size(0),), slot, dtype=torch.int64, device=self.device)
        self.draft_model.project_context_kv(aux, positions, slots)

    def _restore_ring_prefix(self, seq, slot):
        end = seq.num_cached_tokens
        if not end:
            return
        begin = self._df_ring.prefix_start(end)
        h = -1
        chunks = []
        for i in range(end // self.block_size):
            h = BlockManager.compute_hash(seq.block(i), h, getattr(seq, "lora_id", 0))
            if i * self.block_size < begin:
                continue
            block_id = seq.block_table[i]
            if not self.has_dflash_prefix_snapshot(block_id, h):
                raise RuntimeError("Draft ring prefix missing after cache admission")
            _, snapshot, ready, _ = self._df_prefix_snapshots[block_id]
            if ready is not None:
                ready.synchronize()
            chunks.append(snapshot)
            self._df_prefix_snapshots.move_to_end(block_id)
            self.df_prefix_snapshot_stats["restored"] += 1
        self._df_prefix_hash_cursor[seq.seq_id] = (end // self.block_size, h)
        if chunks:
            aux = torch.cat(chunks, dim=0).to(self.device)
            positions = torch.arange(begin, end, dtype=torch.int64, device=self.device)
            self._project_ring_context(aux, positions, slot, begin)

    def has_dflash_prefix_snapshot(self, block_id: int, block_hash: int) -> bool:
        snapshot = self._df_prefix_snapshots.get(block_id)
        return snapshot is not None and snapshot[0] == block_hash

    def save_dflash_prefix_snapshots(self, seqs: list[Sequence]) -> None:
        if self.dflash_paged or not self.config.enable_prefix_cache:
            return
        for seq in seqs:
            if not seq.block_table or seq.seq_id not in self.draft_ctx_slots:
                continue
            slot = self.draft_ctx_slots[seq.seq_id]
            block_hash = -1
            # 分块 prefill 只保存已经投影的完整块，不能缓存尚未写入的草稿 KV。
            computed = seq.num_cached_tokens + seq.num_scheduled_tokens
            for i in range(computed // self.block_size):
                block_hash = BlockManager.compute_hash(
                    seq.block(i), block_hash, getattr(seq, "lora_id", 0))
                block_id = seq.block_table[i]
                if self.has_dflash_prefix_snapshot(block_id, block_hash):
                    continue
                begin = i * self.block_size
                end = begin + self.block_size
                k = self.draft_model.ctx_k_cache[slot, begin:end].to("cpu").contiguous()
                v = self.draft_model.ctx_v_cache[slot, begin:end].to("cpu").contiguous()
                size = (k.numel() * k.element_size() + v.numel() * v.element_size())
                old = self._df_prefix_snapshots.pop(block_id, None)
                if old is not None:
                    self._df_prefix_snapshot_bytes -= old[3]
                if size > self._df_prefix_snapshot_limit:
                    continue
                while self._df_prefix_snapshot_bytes + size > self._df_prefix_snapshot_limit:
                    _, evicted = self._df_prefix_snapshots.popitem(last=False)
                    self._df_prefix_snapshot_bytes -= evicted[3]
                    self.df_prefix_snapshot_stats["evicted"] += 1
                self._df_prefix_snapshots[block_id] = (block_hash, k, v, size)
                self._df_prefix_snapshot_bytes += size
                self.df_prefix_snapshot_stats["saved"] += 1

    def _restore_dflash_prefix(self, seq: Sequence, slot: int) -> None:
        if self._df_ring is not None:
            self._restore_ring_prefix(seq, slot)
            return
        if not seq.num_cached_tokens or self.dflash_paged:
            return
        block_hash = -1
        for i in range(seq.num_cached_tokens // self.block_size):
            block_hash = BlockManager.compute_hash(
                seq.block(i), block_hash, getattr(seq, "lora_id", 0))
            block_id = seq.block_table[i]
            if not self.has_dflash_prefix_snapshot(block_id, block_hash):
                raise RuntimeError("DFlash prefix snapshot missing after cache admission")
            _, k, v, _ = self._df_prefix_snapshots[block_id]
            self._df_prefix_snapshots.move_to_end(block_id)
            begin = i * self.block_size
            end = begin + self.block_size
            self.draft_model.ctx_k_cache[slot, begin:end].copy_(k)
            self.draft_model.ctx_v_cache[slot, begin:end].copy_(v)
            self.df_prefix_snapshot_stats["restored"] += 1

    def _prefill_profile_mark(self, name, start):
        self.backend.synchronize()
        elapsed = (time.perf_counter() - start) * 1000.0
        row = self._prefill_profile_stats.setdefault(name, [0, 0.0])
        row[0] += 1
        row[1] += elapsed
        return time.perf_counter()

    @torch.inference_mode()
    def _run_prefill_spec_block_draft(self, seqs: list[Sequence]) -> list[int]:
        assert self.rank == 0 or (self.world_size > 1 and self.config.spec_method == "dflash")
        profile = self._host_profile_enabled
        mark_t = time.perf_counter() if profile else 0.0
        input_ids, positions = self.prepare_prefill(seqs)
        if profile:
            mark_t = self._prefill_profile_mark("prepare_prefill", mark_t)
        hidden, aux = self.model(input_ids, positions)
        if profile:
            mark_t = self._prefill_profile_mark("target_forward", mark_t)
        if self.state_runtime:
            self.state_runtime.finish_prefill()
        if profile:
            mark_t = self._prefill_profile_mark("finish_prefill", mark_t)
        logits = self.model.compute_logits(hidden)
        token_ids = self._sample_logits(logits, seqs, True)
        if profile:
            mark_t = self._prefill_profile_mark("logits_sample", mark_t)
        self._record_prefill_cache_state(seqs)
        reset_context()
        if profile:
            mark_t = self._prefill_profile_mark("prefill_meta", mark_t)
        offsets = list(accumulate([0] + [seq.num_scheduled_tokens for seq in seqs]))
        if self._df_ring is not None:
            # Restore all admitted prefixes before inserting any new snapshots.
            # Otherwise a large prefill for the first request can evict a
            # snapshot already promised to another request in this batch.
            for seq in seqs:
                if seq.seq_id in self._df_prefix_restored:
                    continue
                if self.dflash_paged and not seq.block_table:
                    continue
                slot = self._df_ctx_get_or_alloc(seq)
                self._restore_dflash_prefix(seq, slot)
                self._df_prefix_restored.add(seq.seq_id)
        for i, seq in enumerate(seqs):
            if (self.dflash_paged
                    and (not seq.block_table
                         or not self.draft_model.layers[0].self_attn.k_cache.numel())):
                self.spec_ctx_pending[seq.seq_id] = None
                continue
            slot = self._df_ctx_get_or_alloc(seq)
            if seq.seq_id not in self._df_prefix_restored:
                self._restore_dflash_prefix(seq, slot)
                self._df_prefix_restored.add(seq.seq_id)
            p0, p1 = offsets[i], offsets[i + 1]
            if self._df_ring is not None:
                start = seq.num_cached_tokens
                end = start + p1 - p0
                self._save_ring_prefix_aux(seq, aux[p0:p1])
                # Project only the tail that can still be observed after this
                # chunk. No duplicate modulo destinations even for long prefill.
                trim = max(0, self._df_ring.prefix_start(end) - start)
                self._project_ring_context(aux[p0 + trim:p1], positions[p0 + trim:p1],
                                           slot, start + trim)
                if end == seq.num_tokens:
                    self.spec_ctx_pending[seq.seq_id] = None
                continue
            if self.dflash_paged:
                start = seq.num_cached_tokens
                context_slots = torch.tensor(
                    [self._slot_of(seq, p) for p in range(start, start + (p1 - p0))],
                    dtype=self.backend.graph_slot_mapping_dtype(),
                    device="cpu",
                    pin_memory=_PIN_MEMORY,
                ).to(self.device, non_blocking=True)
            else:
                context_slots = torch.full(
                    (p1 - p0,), slot, dtype=torch.int64, device=self.device
                )
            self.draft_model.project_context_kv(
                aux[p0:p1], positions[p0:p1],
                context_slots)
            if seq.num_cached_tokens + seq.num_scheduled_tokens == seq.num_tokens:
                self.spec_ctx_pending[seq.seq_id] = None
        if profile:
            self._prefill_profile_mark("draft_project", mark_t)
        return token_ids

    def _df_sample_from_anchor(self) -> bool:
        return self.draft_model.sample_from_anchor

    def _df_query_rows(self) -> int:
        return self.draft_model.query_rows(self.config.spec_num_tokens)

    def _df_new_events(self, graph=False):
        if not self._df_profile_enabled or self.backend.name != "cuda":
            return None
        try:
            events = tuple(torch.cuda.Event(enable_timing=True, external=True)
                           if graph else torch.cuda.Event(enable_timing=True)
                           for _ in range(9))
        except TypeError:
            if graph:
                return None
            raise
        if graph:
            # Event handles must be materialized before entering capture.
            for event in events:
                event.record()
            self.backend.synchronize()
        return events

    def _df_phase_mark(self, index):
        if self._df_profile_events is not None:
            self._df_profile_events[index].record()

    def _df_profile_collect(self, path, events, metadata_ms, readback_ms,
                            replay_host_ms=0.0, exec_host_ms=0.0):
        if not self._df_profile_enabled:
            return
        row = self._df_profile_stats.setdefault(path, {
            "rounds": 0, "metadata_host": 0., "scatter": 0.,
            "context_kv": 0., "draft": 0., "verify": 0.,
            "accept_commit": 0., "readback_host": 0.,
            "replay_host": 0., "exec_host": 0.})
        row["rounds"] += 1
        row["metadata_host"] += metadata_ms
        row["readback_host"] += readback_ms
        row["replay_host"] += replay_host_ms
        row["exec_host"] += exec_host_ms
        if events is None:
            return
        events[5].synchronize()
        for i, name in enumerate(("scatter", "context_kv", "draft", "verify", "accept_commit")):
            row[name] += events[i].elapsed_time(events[i + 1])
        if len(events) == 9:
            for name, a, b in (("verify_model", 6, 7), ("verify_lm_head", 7, 8),
                               ("verify_sampling", 8, 4)):
                row[name] = row.get(name, 0.) + events[a].elapsed_time(events[b])

    def _capture_spec_body(self, graph, body, bs, pool):
        events = self._df_new_events(graph=True)
        self._df_profile_events = events
        try:
            with self.backend.graph_ctx(graph, pool=pool):
                body(bs)
        finally:
            self._df_profile_events = None
        if events is not None:
            self._df_graph_events[id(graph)] = events

    @torch.inference_mode()
    def _df_round_eager(self, seqs: list[Sequence]) -> list[list[int]]:
        if not seqs:
            return []
        # 图外轮同样按上下文分桶：稠密草稿缓冲只需覆盖本批最长序列 + 本轮 k+1 行。
        need = max(len(seq) for seq in seqs) + self.config.spec_num_tokens
        self._df_ctx_active = (need if self.backend.name in ("cuda", "corex", "ascend310p")
                               else self._select_ctx_width(need))
        self._df_ctx_width = int(self._df_ctx_active or 0)
        self.spec_graph_stats['eager_rounds'] += 1
        profile = self._df_profile_enabled
        start = time.perf_counter() if profile else 0.
        size = self._fill_spec_meta(seqs)
        self._fill_df_meta(seqs)
        self._prepare_df_paged_windows(size, self._graph_pad_block(), graph=False)
        self._df_load_ctx_aux(seqs, size)
        self._push_spec_meta()
        metadata_ms = (time.perf_counter() - start) * 1000 if profile else 0.
        events = self._df_new_events()
        self._df_profile_events = events
        exec_t0 = time.perf_counter() if profile else 0.0
        try:
            self._sg_round(size, use_cuda_graph=False, seqs=seqs)
        finally:
            self._df_profile_events = None
        exec_ms = (time.perf_counter() - exec_t0) * 1000 if profile else 0.0
        start = time.perf_counter() if profile else 0.
        result = self._readback_spec_commit(seqs)
        self._df_profile_collect("eager", events, metadata_ms,
                                 (time.perf_counter() - start) * 1000 if profile else 0.,
                                 exec_host_ms=exec_ms)
        return result
    def _expanded_verify_tables(self):
        return not getattr(self, "_spec_multiquery_verify", not self.paged_context_attn)

    def _host_expanded_verify_tables(self):
        return self._expanded_verify_tables() and not getattr(self, "_spec_device_expand_verify", False)

    def _verify_block_tables(self, g, bs: int, rows: int):
        if self._host_expanded_verify_tables():
            return g['v_btables_exp'][:bs * rows]
        return g['v_btables'][:bs]

    def _prepare_spec_verify_tables(self, g, bs, rows, use_graph, seqs):
        tables = self._verify_block_tables(g, bs, rows)
        if getattr(self, "_spec_device_expand_verify", False):
            if use_graph:
                result = g['v_btables_graph'][:bs * rows]
                width = result.shape[1]
                result.view(bs, rows, width).copy_(
                    tables[:, None, :width].expand(bs, rows, width))
                return result
            width = ((max(map(len, seqs)) + rows - 1 + self.block_size - 1)
                     // self.block_size) if seqs else tables.shape[1]
            return tables[:, None, :width].expand(bs, rows, width).contiguous().view(bs * rows, width)
        if use_graph and 'v_btables_graph' in g:
            result = g['v_btables_graph'][:tables.shape[0]]
            result.copy_(tables[:, :result.shape[1]])
            return result
        if not use_graph and seqs and self._verify_policy.compact_eager_tables:
            width = (max(map(len, seqs)) + rows - 1 + self.block_size - 1) // self.block_size
            return tables[:, :width].contiguous()
        return tables

    def _alloc_df_graph_vars(self, max_bs: int, rows: int) -> dict:
        aux_width = self.config.model_config.hidden_size * len(self.config.spec_aux_layers)
        slot_dtype = self.backend.graph_slot_mapping_dtype()
        return dict(
            df_ctx_aux=torch.zeros(max_bs * rows, aux_width, dtype=self.dtype),
            df_ctx_positions=torch.zeros(max_bs * rows, dtype=torch.int64),
            df_ctx_slots=torch.full(
                (max_bs * rows,), self._graph_pad_slot(), dtype=slot_dtype),
            df_total_lens=torch.full(
                (max_bs,), self._graph_pad_ctx(), dtype=torch.int32),
        )

    def _fill_df_meta(self, seqs: list[Sequence]):
        if self.state_runtime:
            self.state_runtime.prepare_verify(seqs)
        blob = self._sblob
        l1 = blob.view_i64('df_l1').numpy()
        c = blob.view_i64('df_c').numpy()
        cs = blob.view_i64('df_ctxslot').numpy()
        rows = self.config.spec_num_tokens + 1
        query_rows = self._df_query_rows()
        M = self._pin_M
        ctx_pos = blob.view_i64('df_ctx_pos', (M, rows)).numpy()
        ctx_phys = blob.view_i64('df_ctx_phys_slots', (M, rows)).numpy()
        total_lens = blob.view_i64('df_total_lens').numpy()
        query_slots = blob.view_i64('df_query_slots', (M, rows)).numpy()
        for i, seq in enumerate(seqs):
            l1_value = len(seq) - 1
            l1[i] = l1_value
            p = self.spec_ctx_pending.get(seq.seq_id)
            pending_count = 0 if p is None else p.size(0)
            c[i] = pending_count
            cs[i] = self.draft_ctx_slots[seq.seq_id]
            start = l1_value - pending_count
            total_lens[i] = l1_value + query_rows
            for j in range(rows):
                pos = start + j
                ctx_pos[i, j] = pos
                if self.dflash_paged and self._df_ring is not None:
                    ctx_phys[i, j] = self._df_ring.physical_slot(int(cs[i]), pos)
                    query_slots[i, j] = self._df_ring.physical_slot(int(cs[i]), l1_value + j)
                else:
                    ctx_phys[i, j] = (
                        self._slot_of(seq, pos) if self.dflash_paged else int(cs[i])
                    )

    def _df_exceeds_page_limit(self, seq, *, graph=False):
        rows = self._df_query_rows()
        total = len(seq) - 1 + rows
        if graph and 'v_btables_graph' in self._sg:
            verify_total = len(seq) + self.config.spec_num_tokens
            if verify_total > self._df_target_graph_pages * self.block_size:
                return True
        for (_, window), limit in self._df_legacy_limits.items():
            if self._df_ring is not None:
                from flashengine.speculative.draft_ring import window_page_count
                if window_page_count(len(seq) - 1, rows, self.block_size, window) > limit:
                    return True
                continue
            start = 0 if window is None else max(0, total - rows - window + 1) // self.block_size
            needed = (total + self.block_size - 1) // self.block_size - start
            if needed > (min(limit, self._df_legacy_graph_pages) if graph else limit):
                return True
        return False

    def needs_target_only_spec_round(self, seq):
        if getattr(seq, 'draft_page_limit_reached', False):
            return True
        # 块草稿的长上下文阈值：每轮草稿+verify 要扫全上下文，超过阈值后
        # 改用主模型单 token 解码（本序列一经触发保持，避免长短抖动）。
        limit = int(getattr(self.config, 'dflash_max_spec_context', 0) or 0)
        if limit and self.config.spec_method in ('dflash', 'dspark') and len(seq) >= limit:
            return True
        if self._df_legacy_limits and self._df_exceeds_page_limit(seq):
            seq.draft_page_limit_reached = True
            return True
        return False

    def _prepare_df_paged_windows(self, bs: int, pad_block: int, *, graph: bool):
        if not self._df_legacy_limits:
            return
        blob = self._sblob
        tables = blob.view_i64('btables', (self._pin_M, self._pin_W))[:bs]
        lengths = blob.view_i64('df_total_lens')[:bs]
        if self._df_ring is not None:
            ring = self._df_ring
            pad_block = self._df_pad_ctx_slot * ring.pages
            buffers = self._df_ring_host_buffers.get(bs)
            if buffers is None:
                buffers = (torch.empty((bs, ring.pages), dtype=torch.int64, device="cpu"),
                           torch.empty(bs, dtype=torch.int64, device="cpu"))
                self._df_ring_host_buffers[bs] = buffers
            tables, lengths = buffers
            tables.fill_(pad_block)
            ends = blob.view_i64('df_l1')[:bs]
            slots = blob.view_i64('df_ctxslot')[:bs]
            for i, (end, slot) in enumerate(zip(ends.tolist(), slots.tolist())):
                table, relative = ring.page_table(slot, end, self._df_query_rows())
                tables[i, :len(table)] = torch.tensor(table, dtype=torch.int64, device="cpu")
                lengths[i] = relative
        windows = self._df_paged_graph_buffers.setdefault(bs, {}) if graph else {}
        for (causal, window), limit in self._df_legacy_limits.items():
            key = causal, window
            windows[key] = self.backend.prepare_dflash_paged_window(
                tables, lengths, self._df_query_rows(), self.block_size, pad_block,
                causal, window, self.device, buffers=windows.get(key),
                graph_pages=(min(limit, self._df_ring.pages) if self._df_ring is not None
                             else min(limit, self._df_legacy_graph_pages, tables.size(1)))
                            if graph else None,
            )
        if not graph:
            self._df_paged_windows = windows

    def _df_load_ctx_aux(self, seqs: list[Sequence], bs: int):
        g = self._sg
        rows = self.config.spec_num_tokens + 1
        buf = g['df_ctx_aux']
        buf[:bs * rows].zero_()
        for i, seq in enumerate(seqs):
            p = self.spec_ctx_pending.pop(seq.seq_id, None)
            if p is not None:
                buf[i * rows:i * rows + p.size(0)].copy_(p)

    def _df_scatter(self, bs: int):
        g = self._sg
        blob = self._sblob
        rows = self.config.spec_num_tokens + 1
        M = self._pin_M
        g['df_ctx_positions'][:bs * rows].copy_(
            blob.device_view_i64('df_ctx_pos', (M, rows))[:bs].reshape(-1))
        g['df_ctx_slots'][:bs * rows].copy_(
            blob.device_view_i64('df_ctx_phys_slots', (M, rows))[:bs].reshape(-1))
        g['df_total_lens'][:bs].copy_(
            blob.device_view_i64('df_total_lens')[:bs])

    def _df_append_context_graph(self, bs: int):
        g = self._sg
        rows = self.config.spec_num_tokens + 1
        aux = g['df_ctx_aux'][:bs * rows]
        pos = g['df_ctx_positions'][:bs * rows]
        slots = g['df_ctx_slots'][:bs * rows]
        self.draft_model.project_context_kv(aux, pos, slots)

    def _df_draft_block_graph(self, bs: int, use_cuda_graph: bool):
        g = self._sg
        blob = self._sblob
        k = self.config.spec_num_tokens
        rows = k + 1
        query_rows = self._df_query_rows()
        l1 = blob.device_view_i64('df_l1')[:bs]
        block_pos = g['v_positions'][:bs * rows].view(bs, rows)[:, :query_rows]
        query_slots = None
        if self.dflash_paged:
            if self._df_ring is not None:
                slots = blob.device_view_i64('df_query_slots', (self._pin_M, rows))[:bs]
                query_slots = slots[:, :query_rows].contiguous().reshape(-1).to(g['v_slots'].dtype)
            else:
                query_slots = (g['v_slots'][:bs * rows].view(bs, rows)[:, :query_rows]
                               .contiguous().reshape(-1))
        logits = self.draft_model.forward_block(
            g['chain_tokens'][:bs], block_pos,
            blob.device_view_i64('df_ctxslot')[:bs], l1,
            self._draft_ctx_bound(), query_rows,
            query_slots=query_slots,
            block_tables=(g['v_btables'][:bs]
                          if self.dflash_paged and self._df_ring is None else None),
            total_lens=(g['df_total_lens'][:bs]
                        if self.dflash_paged and self._df_ring is None else None),
            sample_from_anchor=self._df_sample_from_anchor(),
            paged_windows=(self._df_paged_graph_buffers.get(bs) if use_cuda_graph
                           else self._df_paged_windows))
        ids = self.draft_model.sample_proposals(
            logits,
            g['chain_tokens'][:bs],
            k,
            g['chain_temps'][:bs],
            g['chain_topps'][:bs],
            g['chain_topks'][:bs],
            lambda values, temps, topps, topks: self._sg_sample(
                values, temps, topps, topks, use_cuda_graph
            ),
        )
        if self.draft_model.reduced_vocab:
            ids = self.draft_model.map_to_target_ids(ids)
        g['drafted_ids'][:k, :bs] = ids.t()

    def _prepare_spec_lora(self, bs: int):
        """把该桶的静态路由掩码绑定成当前 LoRA 上下文（捕获与回放共用）。"""
        if self.lora is None:
            return None
        rows = int(self.config.spec_num_tokens) + 1
        buf = self._spec_lora_mask.get(bs)
        if buf is None:
            buf = torch.zeros(bs * rows, self.lora.cols,
                              dtype=self.lora.dtype, device=self.device)
            self._spec_lora_mask[bs] = buf
        set_active_mask(buf)
        return buf

    def _spec_lora_host(self, rows: int):
        host = self._spec_lora_host_buf.get(rows)
        if host is None:
            host = self.lora.host_mask(rows)
            self._spec_lora_host_buf[rows] = host
        return host

    def _fill_spec_lora(self, seqs: list[Sequence], bucket: int) -> None:
        if self.lora is None:
            return
        rows = int(self.config.spec_num_tokens) + 1
        buf = self._spec_lora_mask.get(bucket)
        if buf is None:
            buf = self._prepare_spec_lora(bucket)
        ids = []
        for seq in seqs:
            ids.extend([getattr(seq, "lora_id", 0)] * rows)
        ids.extend([0] * (bucket * rows - len(ids)))
        host = self._spec_lora_host(bucket * rows)
        self.lora.mask_into(host, ids)
        buf.copy_(host, non_blocking=True)

    def _capture_spec_graphs(self, prepare, body, label):
        from flashengine.parallel.graph import select_spec_capture_buckets
        self.spec_graph_bs = select_spec_capture_buckets(
            self.backend.parallel_policy, self._graph_max_bs,
            self.config.spec_num_tokens, self.world_size, _graph_buckets)
        self.spec_graphs = {}
        self.spec_greedy_graphs = {}
        self.spec_path_graphs = {}
        if self.lora is not None:
            # 图内不能出现 torch.nonzero / 动态形状：LoRA 增量必须走掩码定长路径。
            self.lora.set_static(True)
        self._capturing_spec_graph = True
        try:
            prepare()
            if self._verify_policy.kernel == "legacy_grouped":
                if self.lora is not None or self.path_constraints_enabled:
                    raise ValueError("legacy_grouped does not support LoRA or path constraints")
                self.backend.prepare_legacy_grouped_verify(
                    self._df_target_graph_pages, self.block_size, self._graph_pad_block(), self.device)
            self._push_spec_meta()
            # Target graph coverage is independent of draft ring capacity.
            capture_full = self._df_capture_full
            for bs in reversed(self.spec_graph_bs) if capture_full else ():
                self._prepare_spec_lora(bs)
                self._sg['v_cu_k'][:bs + 1] = self._sg['v_cu_q'][:bs + 1]
                for _ in range(self.backend.graph_warmup_iters()):
                    body(bs)
                    reset_context()
                    self.backend.synchronize()
                graph = self.backend.new_graph()
                self._capture_spec_body(graph, body, bs, self.spec_graph_pool)
                if self.backend.share_spec_graph_pool and self.spec_graph_pool is None:
                    self.spec_graph_pool = self.backend.graph_pool(graph)
                self.spec_graphs[bs] = graph
                reset_context()
                self._push_spec_meta()
                graph.replay()
                self.backend.synchronize()
                self.spec_graph_stats["capture_success"] += 1
            # 上下文分桶：每个窄桶各捕一套整轮图（每桶独立 graph pool），回放按本批长度选桶。
            for width in self._df_ctx_buckets[:-1]:
                self._df_ctx_active = width
                for bs in reversed(self.spec_graph_bs):
                    self._prepare_spec_lora(bs)
                    self._sg['v_cu_k'][:bs + 1] = self._sg['v_cu_q'][:bs + 1]
                    for _ in range(self.backend.graph_warmup_iters()):
                        body(bs)
                        reset_context()
                        self.backend.synchronize()
                    graph = self.backend.new_graph()
                    pool = self._df_ctx_pools.get((width, bs))
                    self._capture_spec_body(graph, body, bs, pool)
                    if pool is None:
                        self._df_ctx_pools[(width, bs)] = self.backend.graph_pool(graph)
                    self.spec_graphs[(bs, width)] = graph
                    reset_context()
                    self._push_spec_meta()
                    graph.replay()
                    self.backend.synchronize()
                    self.spec_graph_stats['capture_success'] += 1
            self._df_ctx_active = None
            # 保留原随机采样图；另捕获纯 argmax 图，不在 replay 中读取设备标量。
            if (self.graph_sample and self.backend.supports_greedy_graph_variants
                    and os.getenv("FLASHENGINE_SPEC_GREEDY_GRAPH", "1") != "0"):
                # Match the sampling graph's context bound and batch bucket.
                # Greedy short-context requests must not pay sampling overhead.
                for key in self.spec_graphs:
                    bs, width = key if isinstance(key, tuple) else (key, 0)
                    if width and not self._verify_policy.greedy_buckets:
                        continue
                    self._df_ctx_active = width or None
                    pool = (self._df_ctx_pools.get((width, bs)) if width
                            else self.spec_graph_pool)
                    try:
                        self._spec_capture_greedy = True
                        self._prepare_spec_lora(bs)
                        for _ in range(self.backend.graph_warmup_iters()):
                            body(bs)
                            reset_context()
                            self.backend.synchronize()
                        graph = self.backend.new_graph()
                        self._capture_spec_body(graph, body, bs, pool)
                        reset_context()
                        graph.replay()
                        self.backend.synchronize()
                        self.spec_greedy_graphs[key] = graph
                        self.spec_graph_stats["greedy_capture_success"] += 1
                    except Exception as exc:
                        print(f"[FlashEngine] Greedy spec graph bucket {key} unavailable; "
                              f"using sampling graph: {type(exc).__name__}: {exc}", flush=True)
                        reset_context()
                    finally:
                        self._spec_capture_greedy = False
                        self._df_ctx_active = None
            if self.path_constraints_enabled:
                try:
                    for key in self.spec_graphs:
                        bs, width = key if isinstance(key, tuple) else (key, 0)
                        self._df_ctx_active = width or None
                        self._prepare_spec_lora(bs)
                        forward = lambda n: self._sg_round(n, forward_only=True)
                        for _ in range(self.backend.graph_warmup_iters()):
                            forward(bs)
                            reset_context()
                            self.backend.synchronize()
                        graph = self.backend.new_graph()
                        # A separate pool is required because the mask and sampler
                        # execute between replay and acceptance.
                        with self.backend.graph_ctx(graph, pool=None):
                            forward(bs)
                        reset_context()
                        graph.replay()
                        self.backend.synchronize()
                        self.spec_path_graphs[key] = graph
                    self._df_ctx_active = None
                except Exception as exc:
                    reset_context()
                    self.backend.synchronize()
                    self.spec_path_graphs.clear()
                    print(f"[FlashEngine] Structured forward graph unavailable: {exc}", flush=True)
                finally:
                    self._df_ctx_active = None
        except Exception as e:
            self.spec_graph_stats["capture_failure"] += 1
            reset_context()
            if self.world_size > 1:
                # Never silently run different graph/eager collective sequences
                # on different ranks.
                raise RuntimeError("TP speculative graph capture failed; use explicit --eager for diagnosis") from e
            try:
                self.backend.synchronize()
            except Exception as sync_error:
                if self._df_legacy_limits:
                    raise e from sync_error
            if self._df_legacy_limits and "507015" in str(e):
                raise
            print(f"[FlashEngine] {label} graph capture failed; falling back to "
                  f"eager speculative rounds: {type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
            self.spec_graphs = None
            self.spec_greedy_graphs.clear()
            self.spec_path_graphs.clear()
            self._df_graph_events.clear()
            self.spec_graph_pool = None
            self._df_ctx_active = None
            self._df_ctx_width = 0
            try:
                self.backend.empty_cache()
            except Exception:
                pass
        finally:
            self._capturing_spec_graph = False

    @torch.inference_mode()
    def capture_df_spec_cudagraph(self):
        def prepare():
            M, W = self._pin_M, self._pin_W
            rows = self.config.spec_num_tokens + 1
            blob = self._sblob
            pad_block = self.backend.graph_capture_block(self.config.num_kvcache_blocks)
            pad_base = pad_block * self.block_size
            pad_slots = torch.arange(
                pad_base, pad_base + rows, dtype=torch.int64, device="cpu")
            pad_positions = torch.arange(rows, dtype=torch.int64, device="cpu")
            pad_context_lens = torch.arange(
                1, rows + 1, dtype=torch.int64, device="cpu")
            blob.view_i64('btables', (M, W)).fill_(pad_block)
            blob.view_i64('v_slots', (M, rows))[:] = pad_slots
            blob.view_i64('v_pos', (M, rows))[:] = pad_positions
            blob.view_i64('v_ctx_lens', (M, rows))[:] = pad_context_lens
            blob.view_i64('v_cu_k')[:] = torch.arange(M + 1, dtype=torch.int64, device="cpu") * rows
            if self._host_expanded_verify_tables():
                blob.view_i64('v_btables_exp', (M, rows, W)).fill_(pad_block)
            blob.view_i64('df_ctx_pos', (M, rows))[:] = pad_positions
            if self._df_ring is not None:
                blob.view_i64('df_l1').zero_()
                blob.view_i64('df_ctxslot').fill_(self._df_pad_ctx_slot)
            if self.dflash_paged:
                draft_pad_slots = pad_slots
                if self._df_ring is not None:
                    draft_pad_slots = pad_positions + self._df_pad_ctx_slot * self._df_ring.capacity
                    blob.view_i64('df_query_slots', (M, rows))[:] = draft_pad_slots
                blob.view_i64('df_ctx_phys_slots', (M, rows))[:] = draft_pad_slots
            else:
                blob.view_i64('df_ctx_phys_slots', (M, rows)).fill_(self._df_pad_ctx_slot)
            blob.view_i64('df_total_lens').fill_(self._df_query_rows())
            for bs in self.spec_graph_bs:
                self._prepare_df_paged_windows(bs, pad_block, graph=True)
        self._capture_spec_graphs(prepare, self._sg_round,
                                  "Block-draft speculative")

    @torch.inference_mode()
    def _reset_spec_padding(self, n: int, bucket: int, block_draft: bool):
        if n >= bucket:
            return
        rows = self.config.spec_num_tokens + 1
        M, W = self._pin_M, self._pin_W
        blob = self._sblob
        pad_block = self._graph_pad_block()
        pad_slot = self._graph_pad_slot()
        slots = blob.view_i64('v_slots', (M, rows))
        contexts = blob.view_i64('v_ctx_lens', (M, rows))
        if block_draft:
            pad_slots = (torch.arange(pad_block * self.block_size,
                                      pad_block * self.block_size + rows,
                                      dtype=torch.int64, device="cpu")
                         if pad_block >= 0 else torch.full((rows,), -1, dtype=torch.int64, device="cpu"))
            positions = torch.arange(rows, dtype=torch.int64, device="cpu")
            slots[n:] = pad_slots
            contexts[n:] = positions + 1
            blob.view_i64('v_pos', (M, rows))[n:] = positions
            blob.view_i64('df_ctx_pos', (M, rows))[n:] = positions
            if self.dflash_paged:
                draft_pad_slots = pad_slots
                if self._df_ring is not None:
                    draft_pad_slots = positions + self._df_pad_ctx_slot * self._df_ring.capacity
                    blob.view_i64('df_query_slots', (M, rows))[n:] = draft_pad_slots
                blob.view_i64('df_ctx_phys_slots', (M, rows))[n:] = draft_pad_slots
            else:
                blob.view_i64('df_ctx_phys_slots', (M, rows))[n:].fill_(self._df_pad_ctx_slot)
            blob.view_i64('df_l1')[n:].zero_()
            blob.view_i64('df_c')[n:].zero_()
            blob.view_i64('df_ctxslot')[n:].fill_(self._df_pad_ctx_slot)
            blob.view_i64('df_total_lens')[n:].fill_(self._df_query_rows())
        else:
            slots[n:].fill_(pad_slot)
            contexts[n:].fill_(self._graph_pad_ctx())
        cu_k = blob.view_i64('v_cu_k')
        if block_draft and self._verify_policy.pad_cumulative:
            cu_k[n + 1:] = cu_k[n] + torch.arange(
                1, M - n + 1, dtype=torch.int64, device="cpu") * rows
        else:
            cu_k[n + 1:] = cu_k[n]
        blob.view_i64('btables', (M, W))[n:].fill_(pad_block)
        if self._host_expanded_verify_tables():
            blob.view_i64('v_btables_exp', (M, rows, W))[n:].fill_(pad_block)

    def _ctx_bound(self) -> int:
        """本批生效的上下文上界：优先用上下文桶宽度，否则整卡 max_model_len。"""
        return self._df_ctx_active or int(self.config.max_model_len)

    def _draft_ctx_bound(self) -> int:
        if self._df_ring is not None:
            return self._df_ring.capacity if self.dflash_paged else self._df_ring.window
        return self._ctx_bound()

    def _select_ctx_width(self, need: int) -> int | None:
        """按本批最长上下文选最小桶；None 表示用整卡宽度（不进窄桶）。"""
        if not self._df_ctx_buckets:
            return None
        full_ctx = self._df_ctx_buckets[-1]
        for width in self._df_ctx_buckets:
            if width >= need:
                return None if width >= full_ctx else width
        return None

    def _replay_path_graph(self, seqs, bucket, key):
        self._push_spec_meta()
        graph = self.spec_path_graphs[key]
        graph.replay()
        g = self._sg
        n = len(seqs)
        k = self.config.spec_num_tokens
        rows = k + 1
        drafts = g['drafted_ids'][:k, :n].t().contiguous().tolist()
        logits = self._apply_spec_path_masks(g['path_logits'][:n * rows], seqs, drafts)
        g['v_token_ids'][:n * rows] = self._sg_sample(
            logits, g['v_temps'][:n * rows], g['v_topps'][:n * rows],
            g['v_topks'][:n * rows], False)
        self._sg_finish_round(n, False)
        stats = self.spec_graph_stats
        stats["replay"] += 1
        stats["constrained_graph_replays"] += 1
        stats["bucket_hits"][bucket] = stats["bucket_hits"].get(bucket, 0) + 1
        return self._readback_spec_commit(seqs)

    def _replay_spec_graph(self, bucket: int):
        self._spec_graph_active = bucket
        self._push_spec_meta()
        width = int(self._df_ctx_width or 0)
        narrow = width > 0 and (bucket, width) in self.spec_graphs
        key = (bucket, width) if narrow else bucket
        greedy = self._spec_batch_greedy and key in self.spec_greedy_graphs
        graphs = self.spec_greedy_graphs if greedy else self.spec_graphs
        graph = graphs[key]
        graph.replay()
        if greedy:
            self.spec_graph_stats["greedy_replays"] += 1
        self.spec_graph_stats["replay"] += 1
        hits = self.spec_graph_stats["bucket_hits"]
        hits[bucket] = hits.get(bucket, 0) + 1
        return graph

    @torch.inference_mode()
    def _df_round_graph(self, seqs: list[Sequence], bucket: int, constrained=False) -> list[list[int]]:
        if (self._df_legacy_limits or 'v_btables_graph' in self._sg) and any(
                self._df_exceeds_page_limit(seq, graph=True) for seq in seqs):
            self.spec_graph_stats['ctx_fallbacks'] = self.spec_graph_stats.get('ctx_fallbacks', 0) + 1
            for seq in seqs:
                seq.draft_graph_limit_fallback = True
            return self._df_round_eager(seqs)
        # 上下文分桶：按本批最长序列（含本轮 k+1 行）选最小桶，宽度与算子上界一起收窄。
        need = max(len(seq) for seq in seqs) + self.config.spec_num_tokens
        from flashengine.speculative.graph_policy import select_captured_context
        selected = select_captured_context(
            self.spec_path_graphs if constrained else self.spec_graphs,
            bucket, need, int(self.config.max_model_len))
        if selected is None:
            # 本批上下文超出已捕获的桶：走 eager 轮（实测比整宽整轮图快 2-3 倍）。
            self._df_ctx_active = None
            self._df_ctx_width = 0
            self.spec_graph_stats["ctx_fallbacks"] = (
                self.spec_graph_stats.get("ctx_fallbacks", 0) + 1)
            return self._df_round_eager(seqs)
        self._df_ctx_active = selected or None
        self._df_ctx_width = selected


        profile = self._df_profile_enabled
        host_start = time.perf_counter() if profile else 0.
        n = self._fill_spec_meta(seqs)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "fill_spec_meta", (t_m - host_start) * 1000)
            t0 = t_m
        self._fill_df_meta(seqs)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "fill_df_meta", (t_m - t0) * 1000)
            t0 = t_m
        self._reset_spec_padding(n, bucket, True)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "reset_padding", (t_m - t0) * 1000)
            t0 = t_m
        self._prepare_df_paged_windows(bucket, self._graph_pad_block(), graph=True)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "paged_windows", (t_m - t0) * 1000)
            t0 = t_m
        self._df_load_ctx_aux(seqs, bucket)
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "load_ctx_aux", (t_m - t0) * 1000)
            t0 = t_m
        self._fill_spec_lora(seqs, bucket)
        metadata_ms = (time.perf_counter() - host_start) * 1000 if profile else 0.
        if profile:
            t_m = time.perf_counter()
            self._profile_add(self._df_meta_profile_stats, "fill_lora", (t_m - t0) * 1000)
        if constrained:
            key = (bucket, selected) if selected else bucket
            return self._replay_path_graph(seqs, bucket, key)
        if self._verify_policy.kernel == "legacy_grouped":
            if bucket != 1 or len(seqs) != 1 or not self._spec_batch_greedy:
                raise ValueError("legacy_grouped requires one greedy sequence")
            self.backend.prepare_legacy_grouped_verify(
                self._df_target_graph_pages, self.block_size, self._graph_pad_block(), self.device, seqs[0])
        replay_t0 = time.perf_counter() if profile else 0.0
        graph = self._replay_spec_graph(bucket)
        replay_ms = (time.perf_counter() - replay_t0) * 1000 if profile else 0.0
        host_start = time.perf_counter() if profile else 0.
        out = self._readback_spec_commit(seqs)
        self._df_profile_collect("graph", self._df_graph_events.get(id(graph)), metadata_ms,
                                 (time.perf_counter() - host_start) * 1000 if profile else 0.,
                                 replay_host_ms=replay_ms)
        return out


    def _alloc_spec_graph_vars(self, max_bs: int, rows: int, k: int) -> dict:
        tc = self.config.model_config
        vocab = tc.vocab_size
        draft_vocab = self.draft_config.draft_vocab_size
        max_num_blocks = self._pin_W
        slot_dtype = self.backend.graph_slot_mapping_dtype()
        pad_block = self._graph_pad_block()
        pad_slot = self._graph_pad_slot()
        buffers = dict(
            chain_tokens=torch.zeros(max_bs, dtype=torch.int64),
            drafted_ids=torch.zeros(k, max_bs, dtype=torch.int64),
            chain_temps=torch.ones(max_bs, dtype=torch.float32),
            chain_topps=torch.ones(max_bs, dtype=torch.float32),
            chain_topks=torch.full((max_bs,), draft_vocab, dtype=torch.int64),
            v_input_ids=torch.zeros(max_bs * rows, dtype=torch.int64),
            v_positions=torch.zeros(max_bs * rows, dtype=torch.int64),
            v_cu_q=(torch.arange(max_bs + 1, dtype=torch.int32) * rows),
            v_cu_k=torch.zeros(max_bs + 1, dtype=torch.int32),
            v_slots=torch.full((max_bs * rows,), pad_slot, dtype=slot_dtype),
            v_btables=torch.full((max_bs, max_num_blocks), pad_block, dtype=torch.int32),
            v_ctx_lens=torch.full((max_bs * rows,), self._graph_pad_ctx(), dtype=torch.int32),
            v_btables_exp=torch.full((max_bs * rows, max_num_blocks if self._host_expanded_verify_tables() else 0), pad_block, dtype=torch.int32),
            v_temps=torch.ones(max_bs * rows, dtype=torch.float32),
            v_topps=torch.ones(max_bs * rows, dtype=torch.float32),
            v_topks=torch.full((max_bs * rows,), vocab, dtype=torch.int64),
            v_aux=torch.zeros(max_bs * rows, tc.hidden_size * len(self.config.spec_aux_layers), dtype=self.dtype),
            v_token_ids=torch.zeros(max_bs * rows, dtype=torch.int64),
            commit_buf=torch.full((max_bs, rows + 2), -1, dtype=torch.int64),
            v_ar_f=torch.arange(rows, dtype=torch.float32),
            v_ar_clamp=torch.arange(rows, dtype=torch.int64).clamp(max=k),
            d_pad=torch.zeros(max_bs, rows, dtype=torch.int64),
            neg1_tok=torch.full((max_bs, rows), -1, dtype=torch.int64),
            accept_m=torch.zeros(max_bs, dtype=torch.int64),
            # 禁词约束：每序列当前状态、verify 每行状态（掩码用 bias 表 gather）。
            cstate=torch.zeros(max_bs, dtype=torch.int64),
            row_state=torch.zeros(max_bs * rows, dtype=torch.int64),
        )
        if self.path_constraints_enabled and not self.config.enforce_eager:
            buffers['path_logits'] = torch.empty((max_bs * rows, vocab), dtype=self.dtype)
        if not self.config.spec_is_block_draft:
            buffers.update(
                carry_seed=torch.zeros(max_bs, tc.hidden_size, dtype=self.dtype),
                chain_pos=torch.zeros(k, max_bs, dtype=torch.int64),
                chain_slots=torch.full((k, max_bs), pad_slot, dtype=slot_dtype),
                chain_ctxlen=torch.full((k, max_bs), self._graph_pad_ctx(), dtype=torch.int32),
                chain_cu_q=torch.arange(max_bs + 1, dtype=torch.int32),
                chain_cu_k=torch.zeros(k, max_bs + 1, dtype=torch.int32),
                v_shift_idx=torch.cat([
                    torch.arange(1, k + 1, dtype=torch.int64),
                    torch.tensor([k], dtype=torch.int64)]),
            )
        if (self._verify_policy.graph_pages is not None
                and (self._df_target_graph_pages < max_num_blocks
                     or self._spec_device_expand_verify)):
            table_rows = max_bs * rows if self._expanded_verify_tables() else max_bs
            buffers['v_btables_graph'] = torch.full(
                (table_rows, self._df_target_graph_pages), pad_block, dtype=torch.int32)
        return buffers

    def _sg_sample(self, logits, temps, topps, topks, use_cuda_graph: bool):
        # 图内分支保留主项目的 greedy 图变体标记（_spec_capture_greedy）；
        # 图外分支用整批 greedy 判定（与 _spec_batch_greedy 同值）。
        if ((use_cuda_graph and (self._spec_capture_greedy or not self.graph_sample))
                or (not use_cuda_graph and self._spec_batch_greedy)):
            return logits.argmax(dim=-1)
        return self.sampler.forward_native(logits, temps, topps, topks)

    def _sg_scatter(self, bs: int):
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        blob = self._sblob
        M, W = self._pin_M, self._pin_W
        g['chain_tokens'][:bs].copy_(blob.device_view_i64('chain_tokens')[:bs])
        if not self.config.spec_is_block_draft:
            cp = blob.device_view_i64('chain_pos', (k, M))
            cc = blob.device_view_i64('chain_ctxlen', (k, M))
            cs = blob.device_view_i64('chain_slots', (k, M))
            for i in range(k):
                g['chain_pos'][i][:bs].copy_(cp[i, :bs])
                g['chain_ctxlen'][i][:bs].copy_(cc[i, :bs])
                g['chain_slots'][i][:bs].copy_(cs[i, :bs])
                g['chain_cu_k'][i, :bs + 1].copy_(
                    blob.device_view_i64('chain_cu_k', (k, M + 1))[i, :bs + 1])
        g['v_positions'][:bs * rows].copy_(blob.device_view_i64('v_pos')[:bs * rows])
        g['v_slots'][:bs * rows].copy_(blob.device_view_i64('v_slots')[:bs * rows])
        g['v_cu_k'][:bs + 1].copy_(blob.device_view_i64('v_cu_k')[:bs + 1])
        g['chain_topks'][:bs].copy_(blob.device_view_i64('ctopks')[:bs])
        g['v_topks'][:bs * rows].copy_(blob.device_view_i64('v_topks')[:bs * rows])
        bt = blob.device_view_i64('btables', (M, W))
        g['v_btables'][:bs].copy_(bt[:bs])
        g['v_ctx_lens'][:bs * rows].copy_(
            blob.device_view_i64('v_ctx_lens')[:bs * rows])
        if self._host_expanded_verify_tables():
            g['v_btables_exp'][:bs * rows].copy_(
                blob.device_view_i64('v_btables_exp', (M * rows, W))[:bs * rows])
        g['chain_temps'][:bs].copy_(blob.device_view_f32('ctemps')[:bs])
        g['chain_topps'][:bs].copy_(blob.device_view_f32('ctopps')[:bs])
        g['v_temps'][:bs * rows].copy_(blob.device_view_f32('v_temps')[:bs * rows])
        g['v_topps'][:bs * rows].copy_(blob.device_view_f32('v_topps')[:bs * rows])

    def _sg_draft_chain(self, bs: int, use_cuda_graph: bool):
        g = self._sg
        k = self.config.spec_num_tokens
        seed = g['carry_seed'][:bs]
        for i in range(1, k):
            set_context(False,
                        slot_mapping=g['chain_slots'][i][:bs],
                        context_lens=g['chain_ctxlen'][i][:bs],
                        block_tables=g['v_btables'][:bs],
                        cu_seqlens_q=g['chain_cu_q'][:bs + 1],
                        cu_seqlens_k=g['chain_cu_k'][i, :bs + 1],
                        max_context_len=self._ctx_bound(),
                        use_cuda_graph=use_cuda_graph,
                        block_size=self.block_size)
            seed, logits = self.draft_model.forward_decode(
                g['chain_pos'][i][:bs], seed, g['drafted_ids'][i - 1][:bs])
            ids = self._sg_sample(
                logits, g['chain_temps'][:bs], g['chain_topps'][:bs], g['chain_topks'][:bs],
                use_cuda_graph)
            g['drafted_ids'][i][:bs] = self.draft_model.map_to_target_ids(ids)

    def _spec_constraint_rows(self, bs: int):
        """按草稿 token 在图内推进禁词自动机，得到 verify 每行的状态索引。

        行 0 用已提交前缀的状态；行 j 的状态 = 前缀再吃掉 d1..d{j-1}。草稿里出现被禁
        token 时该行沿用它上一个状态（那些行的 argmax 一定被丢弃，不影响正确性）。
        """
        if self.word_filter is None:
            return
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        view = g['row_state'][:bs * rows].view(bs, rows)
        current = g['cstate'][:bs]
        view[:, 0] = current
        flat = self._constraint_next
        vocab = self.config.model_config.vocab_size
        for step in range(k):
            token = g['drafted_ids'][step][:bs]
            advanced = flat.index_select(0, current * vocab + token)
            current = torch.where(advanced >= 0, advanced.to(torch.int64), current)
            view[:, step + 1] = current

    def _sg_verify(self, bs: int, use_cuda_graph: bool = True, seqs=None, forward_only=False):
        g = self._sg
        rows = self.config.spec_num_tokens + 1
        block_tables = self._prepare_spec_verify_tables(g, bs, rows, use_cuda_graph, seqs)
        multiquery = getattr(self, "_spec_multiquery_verify", False)
        verify_lens = g['v_ctx_lens'][:bs * rows]
        if multiquery:
            verify_lens = verify_lens.view(bs, rows)[:, -1].contiguous()
        set_context(True,
                    cu_seqlens_q=g['v_cu_q'][:bs + 1],
                    cu_seqlens_k=g['v_cu_k'][:bs + 1],
                    max_seqlen_q=rows,
                    max_seqlen_k=self._ctx_bound(),
                    slot_mapping=g['v_slots'][:bs * rows],
                    context_lens=verify_lens,
                    block_tables=block_tables,
                    block_size=self.block_size,
                    spec_verify_rows=rows,
                    spec_verify_kernel=self._verify_policy.kernel,
                    spec_verify_graph=use_cuda_graph)
        if self.state_runtime:
            self.state_runtime.bind_verify(get_context(), bs)
        self._df_phase_mark(6)
        hidden, aux = self.model(g['v_input_ids'][:bs * rows], g['v_positions'][:bs * rows])
        self._df_phase_mark(7)
        logits = self.backend.linear(
            hidden, getattr(self.model.lm_head, "weight_nz", self.model.lm_head.weight))
        if self.world_size > 1:
            from flashengine.layers.embed_head import gather_vocab_logits
            logits = gather_vocab_logits(logits)
        if self.word_filter is not None:
            # 采样前加偏置：gather 一次 [bs*rows, 词表]，图内完成，不经主机。
            logits = logits + self._constraint_bias.index_select(
                0, g['row_state'][:bs * rows])
        g['v_aux'][:bs * rows].copy_(aux)
        self._df_phase_mark(8)
        if forward_only:
            if g['path_logits'].dtype != logits.dtype:
                raise RuntimeError('Structured graph logits dtype mismatch')
            g['path_logits'][:bs * rows].copy_(logits)
            return
        constrained = seqs is not None and any(
            getattr(seq, "path_constraint", None) is not None for seq in seqs[:bs])
        if not use_cuda_graph and constrained:
            # 多行语法掩码：每行状态 = 已提交前缀 + 前面已"乐观接受"的草稿 token。
            # 草稿 token 在设备侧产生，这里只回拷 k 个整数，代价可忽略。
            ck = self.config.spec_num_tokens
            draft_rows = g['drafted_ids'][:ck, :bs].to("cpu").tolist()
            drafts_per_seq = [[draft_rows[step][i] for step in range(ck)]
                              for i in range(bs)]
            logits = self._apply_spec_path_masks(logits, seqs[:bs], drafts_per_seq)
        greedy = ((use_cuda_graph and (self._spec_capture_greedy or not self.graph_sample))
                  or (not use_cuda_graph and self._spec_batch_greedy))
        sample = self._sg_sample
        if not greedy and self._verify_sampler == "flashinfer":
            sample = lambda logits, t, p, k, graph: self.sampler.forward_verify_native(logits,t,p,k)
        g['v_token_ids'][:bs * rows] = sample(
            logits, g['v_temps'][:bs * rows], g['v_topps'][:bs * rows], g['v_topks'][:bs * rows],
            use_cuda_graph)

    def _sg_acceptance(self, bs: int):
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        t = g['v_token_ids'][:bs * rows].view(bs, rows)
        g['d_pad'][:bs, :k].copy_(g['drafted_ids'][:k, :bs].transpose(0, 1))
        g['d_pad'][:bs, k].zero_()
        d = g['d_pad'][:bs, :k]
        match = t[:, :k] == d
        # 310P: avoid AI-CPU cumprod (crashes under current driver/CANN).
        # Equivalent to (match.cumprod(-1).sum(-1)): index of first mismatch (or k if all matched).
        _idx = torch.arange(k, device=match.device).expand_as(match)
        m_f = torch.where(match, torch.full_like(_idx, k), _idx).min(dim=-1).values.to(torch.float32)
        m = m_f.to(torch.int64)
        g['accept_m'][:bs] = m
        t_m = t.gather(1, m[:, None])
        ar_f = g['v_ar_f'][:rows]
        gathered = g['d_pad'][:bs].gather(1, g['v_ar_clamp'][:rows].expand(bs, rows))
        out = torch.where(ar_f.expand(bs, rows) < m_f[:, None], gathered, t_m.expand(bs, rows))
        g['commit_buf'][:bs, :rows] = torch.where(
            ar_f.expand(bs, rows) <= m_f[:, None], out, g['neg1_tok'][:bs])
        g['commit_buf'][:bs, rows] = (m_f + 1.0).to(torch.int64)

    def _sg_refill(self, bs: int, use_cuda_graph: bool = True):
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        seed_r = self.draft_model.project_aux(g['v_aux'][:bs * rows])
        t = g['v_token_ids'][:bs * rows].view(bs, rows)
        m_idx = g['accept_m'][:bs]
        ids_r = _refill_ids(t, m_idx, rows, k, ar_f=g['v_ar_f'][:rows], shift_idx=g['v_shift_idx'][:rows])
        set_context(True,
                    cu_seqlens_q=g['v_cu_q'][:bs + 1],
                    cu_seqlens_k=g['v_cu_k'][:bs + 1],
                    max_seqlen_q=rows,
                    max_seqlen_k=self._ctx_bound(),
                    slot_mapping=g['v_slots'][:bs * rows],
                    context_lens=g['v_ctx_lens'][:bs * rows],
                    block_tables=self._verify_block_tables(g, bs, rows),
                    block_size=self.block_size)
        h = self.draft_model.forward_prefill(
            g['v_positions'][:bs * rows], seed_r, ids_r)
        h_m = h.view(bs, rows, -1).gather(
            1, m_idx[:, None, None].expand(bs, 1, h.size(-1))).squeeze(1)
        logits = self.backend.linear(self.draft_model.norm(h_m), self.draft_model.lm_head.weight)
        ids = self._sg_sample(
            logits, g['chain_temps'][:bs], g['chain_topps'][:bs], g['chain_topks'][:bs],
            use_cuda_graph)
        g['drafted_ids'][0][:bs] = self.draft_model.map_to_target_ids(ids)
        g['carry_seed'][:bs] = h_m
        g['commit_buf'][:bs, rows + 1] = g['drafted_ids'][0][:bs]

    def _sg_round(self, bs: int, use_cuda_graph: bool = True, seqs=None, forward_only=False):
        g = self._sg
        k = self.config.spec_num_tokens
        rows = k + 1
        block_draft = self.config.spec_is_block_draft
        self._df_phase_mark(0)
        self._sg_scatter(bs)
        if block_draft:
            self._df_scatter(bs)
            self._df_phase_mark(1)
            self._df_append_context_graph(bs)
            self._df_phase_mark(2)
            self._df_draft_block_graph(bs, use_cuda_graph)
            self._df_phase_mark(3)
        else:
            self._sg_draft_chain(bs, use_cuda_graph)
        v = g['v_input_ids'][:bs * rows].view(bs, rows)
        v[:, 0] = g['chain_tokens'][:bs]
        v[:, 1:].copy_(g['drafted_ids'][:k, :bs].t())
        self._spec_constraint_rows(bs)
        self._sg_verify(bs, use_cuda_graph, seqs, forward_only)
        self._df_phase_mark(4)
        if forward_only:
            return
        self._sg_finish_round(bs, use_cuda_graph)

    def _sg_finish_round(self, bs, use_cuda_graph):
        g = self._sg
        block_draft = self.config.spec_is_block_draft
        self._sg_acceptance(bs)
        if block_draft:
            if self.state_runtime:
                self.state_runtime.commit_verify_device(g['commit_buf'], bs)
        else:
            self._sg_refill(bs, use_cuda_graph)
        self._df_phase_mark(5)

    @torch.inference_mode()
    def capture_spec_cudagraph(self):
        def prepare():
            k = self.config.spec_num_tokens
            rows = k + 1
            M, W = self._pin_M, self._pin_W
            blob = self._sblob
            blob.view_i64('chain_ctxlen', (k, M)).fill_(self._graph_pad_ctx())
            blob.view_i64('chain_slots', (k, M)).fill_(self._graph_pad_slot())
            blob.view_i64('btables', (M, W)).fill_(self._graph_pad_block())
            blob.view_i64('v_slots', (M, rows)).fill_(self._graph_pad_slot())
            blob.view_i64('v_ctx_lens').fill_(1)
            if self._host_expanded_verify_tables():
                blob.view_i64('v_btables_exp', (M, rows, W)).fill_(self._graph_pad_block())
        self._capture_spec_graphs(
            prepare, self._sg_round,
            "Speculative")

    @torch.inference_mode()
    def _spec_round_graph(self, seqs: list[Sequence], bucket: int, constrained=False) -> list[list[int]]:
        if constrained and bucket not in self.spec_path_graphs:
            return self._spec_round_eager(seqs)
        n = self._fill_spec_meta(seqs)
        self._reset_spec_padding(n, bucket, False)
        if n < bucket:
            k = self.config.spec_num_tokens
            M = self._pin_M
            blob = self._sblob
            blob.view_i64('chain_pos', (k, M))[:, n:].fill_(-1)
            blob.view_i64('chain_ctxlen', (k, M))[:, n:].fill_(self._graph_pad_ctx())
            blob.view_i64('chain_slots', (k, M))[:, n:].fill_(self._graph_pad_slot())
        self._load_spec_carry(seqs, n)
        if constrained:
            return self._replay_path_graph(seqs, bucket, bucket)
        self._replay_spec_graph(bucket)
        return self._readback_spec_commit(seqs)

    @torch.inference_mode()
    def capture_cudagraph(self):
        try:
            if self.state_runtime:
                self.state_runtime.prepare_capture()
            config = self.config
            tc = config.model_config
            max_bs = self._graph_max_bs
            max_num_blocks = self._pin_W
            io = torch.zeros(2 * max_bs, dtype=torch.int64)
            sc = torch.zeros(max_bs, dtype=self.backend.graph_slot_mapping_dtype())
            pad_slot = self._graph_pad_slot()
            capture_block = self.backend.graph_capture_block(
                config.num_kvcache_blocks
            )
            capture_ctx = self.backend.graph_capture_context_len()
            if capture_ctx > 0 and capture_block >= 0:
                for module in self.model.modules():
                    k_cache = getattr(module, "k_cache", None)
                    v_cache = getattr(module, "v_cache", None)
                    if (isinstance(k_cache, torch.Tensor)
                            and isinstance(v_cache, torch.Tensor)
                            and k_cache.numel() and v_cache.numel()):
                        k_cache[capture_block].zero_()
                        v_cache[capture_block].zero_()
            sc.fill_(pad_slot)
            ctx = torch.zeros(max_bs, dtype=torch.int32)
            ctx.fill_(capture_ctx)
            input_ids, positions = io[:max_bs], io[max_bs:]
            slot_mapping, context_lens = sc, ctx
            block_tables = torch.full(
                (max_bs, max_num_blocks), capture_block, dtype=torch.int32
            )
            cu_seqlens_q = torch.arange(max_bs + 1, dtype=torch.int32)
            cu_seqlens_k = (
                torch.arange(max_bs + 1, dtype=torch.int32) * capture_ctx
            )
            outputs = torch.zeros(max_bs, tc.hidden_size, dtype=self.dtype)
            temperatures = torch.ones(max_bs, dtype=torch.float32)
            top_ps = torch.ones(max_bs, dtype=torch.float32)
            top_ks = torch.full((max_bs,), tc.vocab_size, dtype=torch.int64)
            token_ids = torch.zeros(max_bs, dtype=torch.int64)
            self.graph_bs = _graph_buckets(max_bs)
            self.graphs = {}
            self.graph_pool = None
            ids_d = self._dblob.device_view_i64('ids')
            pos_d = self._dblob.device_view_i64('pos')
            slots_d = self._dblob.device_view_i64('slots')
            ctx_d = self._dblob.device_view_i64('ctx')
            ctx_cu_d = self._dblob.device_view_i64('ctx_cu')
            bt_d = self._dblob.device_view_i64('bt', (max_bs, max_num_blocks))
            topks_d = self._dblob.device_view_i64('topks')
            temps_d = self._dblob.device_view_f32('temperatures')
            topps_d = self._dblob.device_view_f32('top_ps')
            self._dblob.view_i64('slots')[:max_bs] = pad_slot
            self._dblob.view_i64('ctx')[:max_bs] = capture_ctx
            self._dblob.view_i64('ctx_cu')[:max_bs + 1].copy_(
                torch.arange(max_bs + 1, dtype=torch.int64) * capture_ctx
            )
            self._dblob.view_i64(
                'bt', (max_bs, max_num_blocks)
            ).fill_(capture_block)
            self._dblob.h2d()

            def scatter(bs):
                input_ids[:bs].copy_(ids_d[:bs])
                positions[:bs].copy_(pos_d[:bs])
                slot_mapping[:bs].copy_(slots_d[:bs])
                context_lens[:bs].copy_(ctx_d[:bs])
                cu_seqlens_k[:bs + 1].copy_(ctx_cu_d[:bs + 1])
                block_tables[:bs].copy_(bt_d[:bs])
                top_ks[:bs].copy_(topks_d[:bs])
                temperatures[:bs].copy_(temps_d[:bs])
                top_ps[:bs].copy_(topps_d[:bs])

            for bs in reversed(self.graph_bs):
                graph = self.backend.new_graph()
                set_context(
                    False,
                    slot_mapping=slot_mapping[:bs],
                    context_lens=context_lens[:bs],
                    block_tables=block_tables[:bs],
                    cu_seqlens_q=cu_seqlens_q[:bs + 1],
                    cu_seqlens_k=cu_seqlens_k[:bs + 1],
                    max_context_len=config.max_model_len,
                    use_cuda_graph=True,
                    block_size=self.block_size,
                )
                if self.state_runtime:
                    self.state_runtime.bind_decode(get_context(), bs)
                scatter(bs)
                for _ in range(self.backend.graph_warmup_iters()):
                    hidden = self.model(input_ids[:bs], positions[:bs])    # warmup
                    if self.graph_sample:
                        token_ids[:bs] = self.sampler(
                            self.model.compute_logits(hidden), temperatures[:bs], top_ps[:bs], top_ks[:bs])
                    self.backend.synchronize()
                with self.backend.graph_ctx(graph, pool=self.graph_pool):
                    scatter(bs)
                    hidden = self.model(input_ids[:bs], positions[:bs])    # capture
                    if self.graph_sample:
                        token_ids[:bs] = self.sampler(
                            self.model.compute_logits(hidden), temperatures[:bs], top_ps[:bs], top_ks[:bs])
                    else:
                        outputs[:bs].copy_(hidden)
                if self.graph_pool is None:
                    self.graph_pool = self.backend.graph_pool(graph)
                self.graphs[bs] = graph
                if (self.graph_sample and self.backend.supports_greedy_graph_variants
                        and os.getenv("FLASHENGINE_DECODE_GREEDY_GRAPH", "1") != "0"):
                    try:
                        greedy_graph = self.backend.new_graph()
                        with self.backend.graph_ctx(greedy_graph, pool=self.graph_pool):
                            scatter(bs)
                            greedy_hidden = self.model(input_ids[:bs], positions[:bs])
                            token_ids[:bs].copy_(self.model.compute_logits(greedy_hidden).argmax(dim=-1))
                        self.backend.synchronize()
                        self.decode_greedy_graphs[bs] = greedy_graph
                    except Exception as exc:
                        print(f"[FlashEngine] Greedy decode graph bucket {bs} unavailable; "
                              f"using sampling graph: {type(exc).__name__}: {exc}", flush=True)
                self.backend.synchronize()
                reset_context()

            self.graph_vars = dict(
                block_tables=block_tables,
                outputs=outputs,
                top_ks=top_ks,
                token_ids=token_ids,
                input_ids=input_ids,
                positions=positions,
                slot_mapping=slot_mapping,
                context_lens=context_lens,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                temperatures=temperatures,
                top_ps=top_ps,
            )
        except Exception as e:
            print(
                "[FlashEngine] Decode graph capture failed; falling back to eager mode: "
                f"{type(e).__name__}: {e}",
                flush=True,
            )
            traceback.print_exc()
            reset_context()
            self.backend.synchronize()
            self.graphs = None
            self.decode_greedy_graphs.clear()
            self.graph_pool = None
            self.backend.empty_cache()
