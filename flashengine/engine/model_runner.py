import gc
import os
import pickle
import time

import torch
import torch.distributed as dist
from multiprocessing.synchronize import Event
from multiprocessing.shared_memory import SharedMemory

from flashengine.backends.graph import DecodeGraphPlan
from flashengine.utils.pinned import PIN_MEMORY as _PIN_MEMORY

from flashengine.config import Config
from flashengine.engine.graph_meta import (
    MetaBlob, bucket_for, decode_blob_layout, pad_decode_meta, spec_blob_layout,
)
from flashengine.engine.sequence import Sequence
from flashengine.engine.memory import MemoryBudgetError, plan_kv_memory, audit_weight_storage, graph_memory_delta
from flashengine.layers.sampler import Sampler
from flashengine.utils.context import set_context, get_context, reset_context
# 只导入无依赖的上下文模块，避免与 layers/backends 形成循环。
from flashengine.speculative.draft_execution import SpecDraftMixin
from flashengine.speculative.graph_execution import SpecGraphMixin
from flashengine.lora.context import (
    clear_active_mask,
    get_active_mask,
    set_active_mask,
)

class ModelRunner(SpecGraphMixin, SpecDraftMixin):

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
        default_dtype = torch.get_default_dtype()
        self._setup_runtime(config, rank, event)
        self._load_models(config)
        self._setup_features(config, rank)
        self._setup_parallel(config, rank)
        self._prepare_runtime_buffers(config)
        self._capture_graphs(config)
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


    def _setup_runtime(self, config: Config, rank: int, event: Event | list[Event]):
        self.startup_stats: dict[str, float] = {}
        self.config = config
        self.block_size = config.kvcache_block_size
        self.enforce_eager = config.enforce_eager
        self.world_size = config.tensor_parallel_size
        self.rank = rank
        self.event = event
        self.backend = config.backend_impl
        # 权重构建/装载只依赖 config 声明的 rank/world_size；HCCL 进程组延后
        # 到两 rank 都完成装载、进入 warmup 前再初始化，避免 rank1 还在导入
        # torch_npu/flashengine 时 rank0 空等，并让两 rank 的磁盘读取错开。
        from flashengine.parallel.context import set_parallel_override
        set_parallel_override(rank, self.world_size)
        self.parallel = None
        self._store_dir = None
        self._owns_process_group = False
        self.require_native_decode_graph = os.getenv("FLASHENGINE_REQUIRE_DECODE_GRAPH") == "1"
        if self.require_native_decode_graph and (
            not self.backend.supports_native_decode_graph or config.spec_model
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
                full_ctx, self._df_ring is not None, ladder)
        from flashengine.speculative.graph_policy import capture_full_context
        self._df_capture_full = capture_full_context(
            self._df_ctx_buckets, os.environ.get("FLASHENGINE_DFLASH_CTX_FULL"))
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
        from flashengine.speculative.block_state import BlockDraftWorkspace
        from flashengine.speculative.prefix_cache import DraftPrefixCache
        self.block_draft_state = BlockDraftWorkspace(config.max_num_seqs)
        self.draft_prefix_cache = DraftPrefixCache(self)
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
        self._dblob = MetaBlob(*decode_blob_layout(M, W), device=self.device)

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
        if self.backend.default_dtype is not None and self.backend.default_dtype != config.model_config.dtype:
            print(
                f"[FlashEngine] Backend {self.backend.name} requires "
                f"dtype={self.backend.default_dtype}; model dtype={config.model_config.dtype}. "
                "Weights will be converted while loading.",
                flush=True,
            )
        torch.set_default_dtype(self.dtype)
        torch.set_default_device(self.device)


    def _load_models(self, config: Config):
        model_load_t0 = time.perf_counter()
        self.target_adapter = config.target_adapter
        build_t0 = time.perf_counter()
        self.model = self.target_adapter.build(config.hf_config)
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
            self.backend.supports_early_target_optimize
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


    def _setup_features(self, config: Config, rank: int):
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
        if self.backend.supports_flashinfer_verify_sampler and self._verify_sampler == "flashinfer":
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


    def _setup_parallel(self, config: Config, rank: int):
        from flashengine.parallel.context import ParallelContext, clear_parallel_override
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


    def _prepare_runtime_buffers(self, config: Config):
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
            i64_segments, f32_segments = spec_blob_layout(
                M, W, k,
                block_draft=self.config.spec_is_block_draft,
                host_expanded_tables=self._host_expanded_verify_tables(),
            )
            self._sblob = MetaBlob(i64_segments, f32_segments, device=self.device)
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


    def _capture_graphs(self, config: Config):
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
        self.draft_prefix_cache.reset_stats()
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
                "graph_timing_supported": self.backend.supports_graph_timing,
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
            "draft_prefix": self.draft_prefix_cache.snapshot_stats(),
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
            self.block_draft_state.clear()
            self.draft_prefix_cache.clear_requests()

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
            bucket = bucket_for(self.graph_bs, n)
            if bucket is not None:
                with torch.inference_mode():
                    pad_decode_meta(
                        blob, n, bucket,
                        pad_block=self._graph_pad_block(),
                        pad_slot=self._graph_pad_slot(),
                        pad_ctx=self._graph_pad_ctx(),
                    )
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

        graph_bs = bucket_for(self.graph_bs, bs)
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







    def _profile_add(self, stats, name, elapsed_ms):
        row = stats.setdefault(name, [0, 0.0])
        row[0] += 1
        row[1] += elapsed_ms





    def draft_prefix_tail_validator(self):
        if self._df_ring is not None and self.config.enable_prefix_cache:
            return self._longest_draft_prefix
        return None

    def _longest_draft_prefix(self, candidates, state_validator=None):
        return self._df_ring.longest_restorable_prefix(
            candidates, self.has_dflash_prefix_snapshot, state_validator)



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
        pending = self.block_draft_state.pending(seq.seq_id)
        if pending is not None:
            if self._df_ring is not None:
                self.draft_prefix_cache.save_ring_aux(seq, pending[:end - start], start)
            elif end // self.block_size > start // self.block_size:
                # Accepted auxiliary rows must become draft KV before the
                # shared physical page can be published to another request.
                positions = torch.arange(start, end, dtype=torch.int64, device=self.device)
                slot = self.block_draft_state.slots[seq.seq_id]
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



    def has_dflash_prefix_snapshot(self, block_id: int, block_hash: int) -> bool:
        return self.draft_prefix_cache.has_snapshot(block_id, block_hash)

    def save_dflash_prefix_snapshots(self, seqs: list[Sequence]) -> None:
        self.draft_prefix_cache.save_dense(seqs)

    def _restore_dflash_prefix(self, seq: Sequence, slot: int) -> None:
        self.draft_prefix_cache.restore(seq, slot)

    def _prefill_profile_mark(self, name, start):
        self.backend.synchronize()
        elapsed = (time.perf_counter() - start) * 1000.0
        row = self._prefill_profile_stats.setdefault(name, [0, 0.0])
        row[0] += 1
        row[1] += elapsed
        return time.perf_counter()
