import atexit
import os
import socket
from uuid import uuid4
from threading import Lock, Thread
from dataclasses import fields
from time import perf_counter
from tqdm.auto import tqdm
from transformers import AutoTokenizer
import torch.distributed as dist

from flashengine.config import Config, collect_eos_token_ids
from flashengine.sampling_params import SamplingParams
from flashengine.engine.sequence import Sequence
from flashengine.engine.scheduler import Scheduler
from flashengine.engine.model_runner import ModelRunner
from flashengine.engine.observer import EngineObserver
from flashengine.engine.requests import EngineRequests


_ENGINE_SLOT = Lock()


def _worker_config(model, config_kwargs, shm_name, hccl_port, rank):
    # Reconstruct process-local backend instead of pickling runtime operator handles.
    config = Config(model, **config_kwargs)
    config.shm_name = shm_name
    config.hccl_port = hccl_port
    Sequence.block_size = config.kvcache_block_size
    return config


def _tp_worker_run(config, rank, event):
    ModelRunner(config, rank, event)


def _tp_worker(model, config_kwargs, shm_name, hccl_port, rank, event):
    config = _worker_config(model, config_kwargs, shm_name, hccl_port, rank)
    _tp_worker_run(config, rank, event)


def _spec_context_note(config) -> str:
    """启动摘要里标出块草稿的上下文阈值（超过后只跑主模型单 token 解码）。"""
    limit = int(getattr(config, "dflash_max_spec_context", 0) or 0)
    if not limit or getattr(config, "spec_method", None) not in ("dflash", "dspark"):
        return ""
    return f", target-only above {limit} tok"


class LLMEngine(EngineRequests):

    def __init__(self, model, **kwargs):
        # 在 Config/Sequence/后端全局状态产生副作用前拒绝同进程第二份引擎。
        if not _ENGINE_SLOT.acquire(blocking=False):
            raise RuntimeError("每个引擎必须在独立进程中运行")
        if dist.is_initialized():
            _ENGINE_SLOT.release()
            raise RuntimeError("当前进程已有分布式进程组，请在独立进程中创建引擎")
        self._owns_engine_slot = True
        self._closed = False
        self._atexit_callback = self.close
        atexit.register(self._atexit_callback)
        try:
            self._initialize(model, **kwargs)
        except Exception:
            self.close()
            raise

    def _initialize(self, model, **kwargs):
        engine_t0 = perf_counter()
        config_t0 = perf_counter()
        config_fields = {field.name for field in fields(Config) if field.init}
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        self.config = None
        self.ps = []
        self.events = []
        early_socket = False
        shm_name = f"flashengine-{uuid4().hex}"
        hccl_port = 0
        # Ascend310P socket transport: spawn TP workers before main Config
        # build. Workers import torch_npu and build their own Config in
        # parallel with rank0, removing the ~Config-build skew that used to
        # stall HCCL init and desynchronize weight page-cache access.
        tp_size = int(config_kwargs.get("tensor_parallel_size", 1) or 1)
        if tp_size > 1:
            from flashengine.backends import backend_supports, detect_backend
            requested = config_kwargs.get("backend", "auto")
            backend_name = (detect_backend() if requested in (None, "", "auto")
                            else str(requested).lower())
            if backend_supports(backend_name, "supports_early_tp_workers"):
                device_ids = tuple(config_kwargs.get("device_ids", ()) or ())
                if not device_ids:
                    device_ids = tuple(range(tp_size))
                if len(device_ids) == tp_size and len(set(device_ids)) == tp_size:
                    hccl_port = int(config_kwargs.get("hccl_port", 0) or 0)
                    if hccl_port == 0:
                        with socket.socket() as listener:
                            listener.bind(("127.0.0.1", 0))
                            hccl_port = listener.getsockname()[1]
                    from flashengine.parallel.worker import spawn_socket_workers
                    spawn_socket_workers(
                        tp_size, device_ids, model, config_kwargs, shm_name,
                        hccl_port, self.ps, self.events)
                    early_socket = True
        config = Config(model, **config_kwargs)
        if not early_socket:
            config.shm_name = shm_name
            if config.tensor_parallel_size > 1 and config.hccl_port == 0:
                with socket.socket() as listener:
                    listener.bind(("127.0.0.1", 0))
                    config.hccl_port = listener.getsockname()[1]
        else:
            config.shm_name = shm_name
            config.hccl_port = hccl_port
        config_build_s = perf_counter() - config_t0
        self.config = config
        print(
            f"[FlashEngine] Initializing engine for model {config.model} "
            f"on backend {config.backend if config.backend != 'auto' else 'auto-detect'}...",
            flush=True,
        )
        Sequence.block_size = config.kvcache_block_size
        # Load the tokenizer in parallel with worker startup/model loading
        # (CPU-only) so the 1.5-2.5 s board load is not on the critical path.
        tokenizer_load_s = 0.0
        tokenizer_box: dict = {}

        def _load_tokenizer():
            nonlocal tokenizer_load_s
            tokenizer_t0 = perf_counter()
            try:
                tokenizer_box["tokenizer"] = AutoTokenizer.from_pretrained(
                    config.model, use_fast=True)
            except BaseException as exc:
                tokenizer_box["error"] = exc
            finally:
                tokenizer_load_s = perf_counter() - tokenizer_t0

        tokenizer_thread = Thread(
            target=_load_tokenizer, name="flashengine-tokenizer", daemon=True)
        tokenizer_thread.start()
        workers_t0 = perf_counter()
        if early_socket:
            from flashengine.parallel.worker import wait_socket_workers
            # 不在此处等 worker ready：rank0 立刻进入 ModelRunner 构建/装载，
            # rank1 在后台导入并装载；两 rank 在 HCCL init 处自然汇合。
            worker_ready_wait = True
        else:
            from flashengine.parallel.worker import start_workers
            start_workers(config, model, config_kwargs, ModelRunner, self.ps, self.events)
            worker_ready_wait = False
        workers_start_s = perf_counter() - workers_t0
        runner_t0 = perf_counter()
        self.model_runner = ModelRunner(config, 0, self.events)
        runner_init_s = perf_counter() - runner_t0
        if worker_ready_wait:
            ready_t0 = perf_counter()
            wait_socket_workers(self.ps)
            self._workers_ready_s = perf_counter() - ready_t0
        else:
            self._workers_ready_s = 0.0
        self.observer: EngineObserver | None = None
        self._step_impl = (
            self._step_spec if self.model_runner.spec_enabled else self._step_standard
        )
        tokenizer_thread.join()
        if "error" in tokenizer_box:
            raise tokenizer_box["error"]
        self.tokenizer = tokenizer_box["tokenizer"]
        config.eos = self.tokenizer.eos_token_id
        # 检查点可能声明多个结束符（ASR 用 {151643, 151645}），tokenizer 只给主 eos。
        config.eos_ids = collect_eos_token_ids(
            config.model, config.hf_config, config.eos
        )
        scheduler_t0 = perf_counter()
        self.scheduler = Scheduler(config)
        self.scheduler.block_manager.cache_hit_validator = (
            self.model_runner.prefix_cache_validator()
        )
        self.scheduler.block_manager.prefix_tail_validator = (
            self.model_runner.draft_prefix_tail_validator()
        )
        self.scheduler.block_manager.prefix_state_validator = (
            self.model_runner.state_runtime.has_prefix
            if self.model_runner.state_runtime else None
        )
        if self.model_runner.state_runtime is not None:
            # KV 块的会话租约同步给 GDN 快照缓存：快照先被淘汰的话，
            # 即使 KV 块还在，prefix_state_validator 也会把整段前缀判成未命中。
            self.scheduler.block_manager.lease_listener = (
                self.model_runner.state_runtime.pin
            )
        if config.tensor_parallel_size > 1 and config.backend_impl.parallel_policy.transport == "socket":
            # Scheduler is rank zero; query rank-local draft/recurrent snapshots via
            # the control channel. Do not run device collectives from the scheduler.
            manager = self.scheduler.block_manager
            runner = self.model_runner
            if manager.cache_hit_validator is not None:
                manager.cache_hit_validator = lambda block_id, h: runner.call("tp_prefix_block_valid", block_id, h)
            if manager.prefix_state_validator is not None:
                manager.prefix_state_validator = lambda block_id, h: runner.call("tp_prefix_state_valid", block_id, h)
            if manager.prefix_tail_validator is not None:
                manager.prefix_tail_validator = lambda candidates, _validator: runner.call("tp_prefix_tail_mask", candidates)
            if manager.lease_listener is not None:
                manager.lease_listener = lambda block_id, h, expiry: runner.call("tp_pin_prefix", block_id, h, expiry)
                manager.lease_listener_batch = lambda items: runner.call("tp_pin_prefix_many", items)
        self.scheduler.on_preempt = self._on_preempt_release
        # Enqueue GPU work first, then prepare immutable hashes for the next
        # waiting request while the graph is running. Commit remains ordered.
        # prepare_waiting_prefix 只做纯 CPU 的不可变 token hash（不调用 device
        # validator/collective），TP>1 下同样是 host-only，可与 NPU 执行重叠。
        self.model_runner._overlap_host = self.scheduler.prepare_waiting_prefix
        self.model_runner._overlap_pending = self.scheduler.has_waiting_prefix_work
        scheduler_setup_s = perf_counter() - scheduler_t0
        runtime_warmup_t0 = perf_counter()
        self.generate(
            ["warmup"],
            SamplingParams(temperature=0.0, max_tokens=2),
            use_tqdm=False,
        )
        self._warmup_lora_prefill(config)
        runtime_warmup_s = perf_counter() - runtime_warmup_t0
        self.reset_measurement_stats()
        self._print_startup_summary(
            config,
            tokenizer_load_s=tokenizer_load_s,
            runtime_warmup_s=runtime_warmup_s,
            engine_startup_s=perf_counter() - engine_t0,
            breakdown=(
                ("Config build", config_build_s),
                ("TP workers spawn", workers_start_s),
                ("ModelRunner init", runner_init_s),
                ("  Parallel context", self.model_runner.startup_stats.get("parallel_context_s", 0.0)),
                ("  Model build", self.model_runner.startup_stats.get("model_build_s", 0.0)),
                ("  Target load", self.model_runner.startup_stats.get("target_load_s", 0.0)),
                ("  Draft/state init", self.model_runner.startup_stats.get("draft_init_s", 0.0)),
                ("  Weight layout optimize", self.model_runner.startup_stats.get("weight_optimize_s", 0.0)),
                ("  Weight storage audit", self.model_runner.startup_stats.get("weight_audit_s", 0.0)),
                ("  Model warmup", self.model_runner.startup_stats.get("model_warmup_s", 0.0)),
                ("  Static buffers", self.model_runner.startup_stats.get("static_buffer_s", 0.0)),
                ("  KV-cache allocation", self.model_runner.startup_stats.get("kv_cache_allocation_s", 0.0)),
                ("  Linear validation", self.model_runner.startup_stats.get("linear_validation_s", 0.0)),
                ("  Graph capture", self.model_runner.startup_stats.get("graph_capture_s", 0.0)),
                ("  Pre-HCCL sync", self.model_runner.startup_stats.get("pre_hccl_sync_s", 0.0)),
                ("  ModelRunner total", self.model_runner.startup_stats.get("model_runner_total_s", 0.0)),
                ("TP workers ready wait", self._workers_ready_s),
                ("Tokenizer loading", tokenizer_load_s),
                ("Scheduler setup", scheduler_setup_s),
                ("Runtime warmup", runtime_warmup_s),
            ),
        )

    def _warmup_lora_prefill(self, config):
        """用真实适配器预热 LoRA 前向，避免服务端第一条请求白等算子编译。

        310P 上 aclnn 的小 GEMM 按**行数**各自编译：LoRA 每个 binding 两次 GEMM，
        Qwen3.5-9B 有 248 个 binding，一个没见过的前向行数首次要花约 0.4-0.5 s
        （实测 spec 单请求 TTFT 因此比纯 DFlash 多 450 ms）。上面那条 "warmup"
        只有 1 行，覆盖不到真实提示长度，所以这里再跑几个代表长度；只做前向、
        max_tokens=1，不写 KV 之外的任何状态，也不影响后续前缀缓存。
        """
        manager = getattr(self.model_runner, "lora", None)
        if not getattr(config, "enable_lora", False) or manager is None or not manager.slots:
            return
        from flashengine.lora import LoRARequest

        name = sorted(manager.slots)[0]
        request = LoRARequest(lora_name=name)
        seed = self.tokenizer.encode("warmup") or [0]
        # 短到长各一次：短提示覆盖闲聊，长提示覆盖 RAG/系统提示词。
        for length in (16, max(64, config.max_model_len // 2)):
            length = min(length, max(1, config.max_model_len - 2))
            prompt = (seed * (length // len(seed) + 1))[:length]
            try:
                self.generate(
                    [prompt],
                    # max_tokens 必须 >1：投机走图前有一轮 eager 冷轮，那个
                    # 形状（rows=k+1）才是首次真编译的来源，只预填充不会再触发。
                    SamplingParams(temperature=0.0, max_tokens=4),
                    use_tqdm=False,
                    lora_requests=[request],
                )
            except Exception as exc:  # 预热失败不应挡住启动
                print(f"[FlashEngine] LoRA warmup skipped ({length} tokens): {exc}",
                      flush=True)
                break

    def _print_startup_summary(
        self,
        config: Config,
        *,
        tokenizer_load_s: float,
        runtime_warmup_s: float,
        engine_startup_s: float,
        breakdown: tuple[tuple[str, float], ...] = (),
    ):
        runner = self.model_runner
        architecture = ((getattr(config.hf_config, "architectures", None) or [None])[0]
                        or getattr(config.model_config, "model_type", None)
                        or type(runner.model).__name__)
        backend_info = runner.backend.runtime_info()
        stats = runner.startup_stats
        usable_kv_blocks = len(self.scheduler.block_manager.blocks)
        kv_capacity_tokens = usable_kv_blocks * config.kvcache_block_size
        fields = [
            ("Model ID", config.model),
            ("Architecture", architecture),
            ("Backend", runner.backend.name),
            ("DType", str(runner.dtype).removeprefix("torch.")),
            ("Limits", f"len={config.max_model_len}, seqs={config.max_num_seqs}, "
             f"batch_tokens={config.max_num_batched_tokens}, tp={config.tensor_parallel_size}"),
            ("KV cache", f"{usable_kv_blocks} x {config.kvcache_block_size} = "
             f"{kv_capacity_tokens:,} tokens"),
            ("Prefix cache", "enabled" if config.enable_prefix_cache else "disabled"),
            ("Speculative", f"{config.spec_method or 'off'} "
             f"(k={config.spec_num_tokens if runner.spec_enabled else 0}"
             f"{_spec_context_note(config)})"),
            ("Graph", f"{runner.graph_mode()} buckets={runner.graph_buckets() or 'n/a'}"),
            ("Backend runtime", ", ".join(f"{k}={v}" for k, v in backend_info.items())),
        ]
        fields.extend(runner.startup_details())
        print("[FlashEngine] Engine configuration:", flush=True)
        for key, value in fields:
            print(f"[FlashEngine]   {key}: {value}", flush=True)

        print("[FlashEngine] Startup timings:", flush=True)
        timings = (
            ("Model loading", stats["model_load_s"]),
            ("Model warmup", stats["model_warmup_s"]),
            ("KV-cache allocation", stats["kv_cache_allocation_s"]),
            ("Graph capture", stats["graph_capture_s"]),
            ("Tokenizer loading", tokenizer_load_s),
            ("Runtime warmup", runtime_warmup_s),
        )
        for label, seconds in timings:
            print(f"[FlashEngine]   {label}: {seconds:.3f} s", flush=True)
        if breakdown and os.environ.get("FLASHENGINE_STARTUP_PROFILE", "0") == "1":
            print("[FlashEngine] Startup profile (FLASHENGINE_STARTUP_PROFILE=1):", flush=True)
            for label, seconds in breakdown:
                print(f"[FlashEngine]   {label}: {seconds:.3f} s", flush=True)
        print(f"[FlashEngine] Engine ready in {engine_startup_s:.3f} s", flush=True)
        # KV 池过小是大面积抢占的直接原因（310P 上重启 server 不释放 NPU 显存，
        # 上次运行的残留会把 util 预算吃掉，池子缩到几十个块，表现为「并发就卡」）。
        need_tokens = config.max_num_seqs * min(config.max_model_len, 256)
        if kv_capacity_tokens < need_tokens:
            print(f"[FlashEngine] [WARN] KV 池只有 {kv_capacity_tokens} tokens，"
                  f"不足 {config.max_num_seqs} 并发 × 256 tokens（需 {need_tokens}）；"
                  f"调度会大面积抢占。请先重启容器释放残留显存，再调高 --gpu-mem-util "
                  f"或调低 --max-num-seqs/--max-model-len。", flush=True)

    def close(self):
        if getattr(self, "_closed", False):
            return
        try:
            self._close()
        finally:
            if getattr(self, "_owns_engine_slot", False):
                self._owns_engine_slot = False
                _ENGINE_SLOT.release()

    def _close(self):
        self._closed = True
        callback = getattr(self, "_atexit_callback", None)
        if callback is not None:
            try:
                atexit.unregister(callback)
            except Exception:
                pass

        runner = getattr(self, "model_runner", None)
        if runner is not None:
            scheduler = getattr(self, "scheduler", None)
            if scheduler is not None:
                for seq in (*scheduler.waiting, *scheduler.running):
                    try:
                        self.cancel_request(seq)
                    except Exception as exc:
                        print(f"[FlashEngine] Warning: request cleanup failed: {exc}", flush=True)
                # 状态验证器是绑定方法；卸载时断开，避免间接持有整份模型与状态池。
                scheduler.block_manager.cache_hit_validator = None
                scheduler.block_manager.prefix_state_validator = None
                scheduler.block_manager.prefix_tail_validator = None
                scheduler.block_manager.lease_listener = None
                scheduler.block_manager.lease_listener_batch = None
                scheduler.on_preempt = None
                scheduler.waiting.clear()
                scheduler.running.clear()
            try:
                runner.call("exit")
            except Exception as exc:
                print(f"[FlashEngine] Warning: model runner shutdown failed: {exc}", flush=True)
            finally:
                del self.model_runner

        for process in getattr(self, "ps", []):
            if runner is None and process.is_alive():
                process.terminate()
            process.join(timeout=30)
            if process.is_alive():
                print(
                    f"[FlashEngine] Warning: worker process {process.pid} did not exit; "
                    "terminating it.",
                    flush=True,
                )
                process.terminate()
                process.join(timeout=5)
        self.ps = []
        self.events = []

    def exit(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _on_preempt_release(self, seq):
        self.model_runner.call("drop_seq_state", seq.seq_id)

    def _notify_schedule(self, seqs, is_prefill):
        if self.observer is not None:
            self.observer.on_schedule(seqs, is_prefill, perf_counter())

    def step(self):
        return self._step_impl()

    def _step_standard(self):
        seqs, is_prefill = self.scheduler.schedule()
        self._notify_schedule(seqs, is_prefill)
        num_tokens = sum(seq.num_scheduled_tokens for seq in seqs) if is_prefill else -len(seqs)
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        self._sync_constraint_states(seqs)
        self._sync_path_states(seqs)
        self._drop_finished_spec_state(seqs)
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        return outputs, num_tokens

    def _sync_constraint_states(self, seqs):
        """按真实生成历史回填禁词自动机状态；提交被 EOS/窗口截断或发生重算都以它为准。"""
        masker = getattr(self.model_runner, "word_filter", None)
        if masker is None:
            return
        for seq in seqs:
            generated = seq.token_ids[seq.num_prompt_tokens:]
            done = getattr(seq, "constraint_committed", 0)
            base = getattr(seq, "constraint_base_state", 0)
            restart = len(generated) < done
            state = base if restart else getattr(seq, "constraint_state", base)
            start = 0 if restart else done
            for token in generated[start:]:
                try:
                    state = masker.advance(state, token)
                except ValueError as exc:
                    seq.output_error = f"禁词约束状态错误：{exc}"
                    break
            seq.constraint_state = state
            seq.constraint_committed = len(generated)
            if seq.is_finished and masker.utf8_safe and masker._split(state)[1] != 0:
                seq.output_error = "约束输出在不完整 UTF-8 字符处结束，已停止返回结果"

    def _sync_path_states(self, seqs):
        """按真实生成历史回填结构化约束状态（与禁词状态同一口径）。"""
        if not getattr(self.config, "enable_path_constraints", False):
            return
        for seq in seqs:
            constraint = getattr(seq, "path_constraint", None)
            if constraint is None:
                continue
            generated = seq.token_ids[seq.num_prompt_tokens:]
            done = getattr(seq, "path_committed", 0)
            restart = len(generated) < done
            state = constraint.initial_state() if restart else seq.path_state
            start = 0 if restart else done
            try:
                for token in generated[start:]:
                    state = constraint.advance(state, token)
            except ValueError as exc:
                seq.output_error = f"结构化约束状态错误：{exc}"
            seq.path_state = state
            seq.path_committed = len(generated)

    def _step_spec(self):
        seqs, is_prefill = self.scheduler.schedule()
        if is_prefill:
            self._notify_schedule(seqs, is_prefill)
            num_tokens = sum(seq.num_scheduled_tokens for seq in seqs)
            token_ids = self.model_runner.call("run_prefill_spec", seqs)
            self.model_runner.call("after_spec_prefill", seqs)
            self.scheduler.postprocess(seqs, token_ids, True)
            self._sync_constraint_states(seqs)
            self._sync_path_states(seqs)
            self._drop_finished_spec_state(seqs)
            return self._collect_outputs(seqs), num_tokens
        num_draft = self.model_runner.config.spec_num_tokens
        active, capped = self.scheduler.prepare_spec_round(
            num_draft, self.model_runner.needs_target_only_spec_round,
        )
        if capped:
            self._drop_finished_spec_state(capped)
        if not active:
            return self._collect_outputs(capped), 0
        self._notify_schedule(active, False)
        # 约束请求同样参加投机轮：ModelRunner.spec_round 检测到 path_constraint 时改走
        # eager 轮（verify logits 出图后按多行位图落掩码再采样/接受），无约束批继续用
        # 整轮 spec 图。两者的提交契约一致，这里不再按约束拆分。
        normal, limited = [], []
        for seq in active:
            target_only = self.model_runner.needs_target_only_spec_round(seq)
            if target_only or self.config.max_model_len - len(seq) < num_draft + 1:
                limited.append(seq)
            else:
                normal.append(seq)
        by_id = {}
        if normal:
            by_id.update(zip((seq.seq_id for seq in normal), self.model_runner.call("spec_round", normal)))
        if limited:
            by_id.update(zip((seq.seq_id for seq in limited), self.model_runner.call("context_limited_spec_round", limited)))
        committed = [by_id[seq.seq_id] for seq in active]
        if self.observer is not None:
            self.observer.on_commit(active, committed, perf_counter())
        normal_ids = {seq.seq_id for seq in normal}
        def publish(seq, start, end):
            if seq.seq_id not in normal_ids:
                return False
            if not getattr(self.config, "spec_is_block_draft", False):
                return False
            hook = getattr(self.model_runner, "commit_spec_prefix", None)
            if hook is not None:
                if self.config.tensor_parallel_size > 1:
                    # The shared scheduler must not publish a page until every
                    # rank has materialized accepted draft KV on that page.
                    if (self.config.enable_prefix_cache and not seq.skip_prefix_cache
                            and end // self.config.kvcache_block_size > start // self.config.kvcache_block_size):
                        self.model_runner.call("tp_commit_spec_prefix", seq, start, end)
                else:
                    hook(seq, start, end)
            return True
        finished = self.scheduler.commit_spec(active, committed, publish)
        self._sync_constraint_states(active)
        self._sync_path_states(active)
        self._drop_finished_spec_state(finished)
        num_tokens = -sum(len(tokens) for tokens in committed)
        return self._collect_outputs(capped + active), num_tokens

    def step_spec(self):
        return self._step_spec()

    def _drop_finished_spec_state(self, seqs):
        for seq in seqs:
            if seq.is_finished:
                self.model_runner.call("drop_seq_state", seq.seq_id)

    def _collect_outputs(self, seqs):
        return [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]

    def is_finished(self):
        return self.scheduler.is_finished()

    @property
    def eos_token_id(self):
        return getattr(self.config, "eos", None)

    @property
    def eos_token_ids(self) -> tuple[int, ...]:
        ids = tuple(getattr(self.config, "eos_ids", ()) or ())
        if ids:
            return ids
        eos = self.eos_token_id
        return (eos,) if eos is not None else ()

    @property
    def preemption_count(self) -> int:
        return self.scheduler.stats["preemptions"]

    def lora_slot_map(self) -> dict[str, int]:
        """已注册 LoRA 适配器的公开名称到槽位映射。"""
        manager = getattr(getattr(self, "model_runner", None), "lora", None)
        if manager is None:
            return {}
        return {
            name: manager.slot_of(name)
            for name, _ in getattr(self.config, "lora_modules", ())
        }

    def scheduler_snapshot(self) -> dict:
        """调度与 KV 的公开只读观测，不向调用方暴露内部容器。"""
        block_manager = self.scheduler.block_manager
        return {
            "scheduler": self.scheduler.get_stats(),
            "cache": {
                **block_manager.get_prefix_stats(),
                "used_blocks": len(block_manager.used_block_ids),
                "total_blocks": len(block_manager.blocks),
                # 会话租约 / 深度加权驱逐的命中计数（BS=1 Agent 负载观测用）。
                "evict": block_manager.get_evict_stats(),
                "lease": {
                    "ttl_s": block_manager.lease_ttl,
                    "trunk_blocks": block_manager.lease_trunk_blocks,
                    "depth_alpha": block_manager.depth_alpha,
                },
            },
        }

    def runtime_snapshot(self) -> dict:
        runner = self.model_runner.runtime_snapshot()
        observed = self.scheduler_snapshot()
        return {
            "memory": self.model_runner.memory_snapshot(),
            "engine": {
                "model": self.config.model,
                "backend": self.model_runner.backend.name,
                "backend_info": self.model_runner.backend.runtime_info(),
                "dtype": str(self.model_runner.dtype),
                "graph_mode": runner["mode"],
                "enforce_eager": self.config.enforce_eager,
                "max_model_len": self.model_runner.config.max_model_len,
                "max_num_seqs": self.model_runner.config.max_num_seqs,
                "max_num_batched_tokens": self.model_runner.config.max_num_batched_tokens,
                "chunked_prefill": self.model_runner.config.enable_chunked_prefill,
                "max_num_partial_prefills": self.config.max_num_partial_prefills,
                "prefix_cache": self.model_runner.config.enable_prefix_cache,
                "block_size": self.config.kvcache_block_size,
                "tensor_parallel_size": self.config.tensor_parallel_size,
                "spec_model": self.config.spec_model,
            },
            "scheduler": observed["scheduler"],
            "cache": observed["cache"],
            **runner,
        }

    def reset_measurement_stats(self):
        self.model_runner.reset_measurement_stats()
        if hasattr(self, "scheduler"):
            self.scheduler.block_manager.reset_prefix_stats()

    def execution_path(self, temperature: float) -> str:
        return self.model_runner.execution_path(temperature)

    def synchronize(self):
        """供压测边界使用，服务每步不额外同步。"""
        self.model_runner.backend.synchronize()

    def _trim_stop_tokens(self, token_ids: list[int]) -> list[int]:
        """去掉末尾的终止 token（如 <|im_end|> / <|endoftext|>），只影响文本解码。

        `completion_token_ids` 本身保留终止 token（调度与统计口径不变），仅返回文本时
        裁剪，避免把 `<|im_end|>` 之类的特殊标记写进用户可见的转写/回答里。
        """
        if not token_ids:
            return token_ids
        stops = set(getattr(self.config, "eos_ids", ()) or ())
        stops.add(self.config.eos)
        end = len(token_ids)
        while end > 0 and token_ids[end - 1] in stops:
            end -= 1
        return token_ids[:end]

    def generate(
        self,
        prompts: list[str] | list[list[int]],
        sampling_params: SamplingParams | list[SamplingParams],
        use_tqdm: bool = True,
        audio: dict | list[dict | None] | None = None,
        lora_requests=None,
        constraint=None,
    ) -> list[dict]:
        if not isinstance(sampling_params, list):
            sampling_params = [sampling_params] * len(prompts)
        if len(sampling_params) != len(prompts):
            raise ValueError("prompts 与 sampling_params 的数量必须一致")
        if audio is None:
            audios = [None] * len(prompts)
        elif isinstance(audio, dict):
            audios = [audio] * len(prompts)
        else:
            audios = list(audio)
            if len(audios) != len(prompts):
                raise ValueError("prompts 与 audio 的数量必须一致")
        if lora_requests is None:
            loras = [None] * len(prompts)
        elif not isinstance(lora_requests, list):
            loras = [lora_requests] * len(prompts)
        else:
            loras = list(lora_requests)
            if len(loras) != len(prompts):
                raise ValueError("prompts 与 lora_requests 的数量必须一致")
        if constraint is None:
            constraints = [None] * len(prompts)
        elif isinstance(constraint, (list, tuple)):
            constraints = list(constraint)
            if len(constraints) != len(prompts):
                raise ValueError("prompts 与 constraint 的数量必须一致")
        else:
            constraints = [constraint] * len(prompts)
        pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True, disable=not use_tqdm)
        submitted = []
        try:
            for prompt, sp, item_audio, item_lora, item_constraint in zip(
                    prompts, sampling_params, audios, loras, constraints):
                submitted.append(self.add_request(
                    prompt, sp, audio=item_audio, lora_request=item_lora,
                    constraint=item_constraint))
            outputs = {}
            prefill_throughput = decode_throughput = 0.
            while not self.is_finished():
                t = perf_counter()
                output, num_tokens = self.step()
                if num_tokens > 0:
                    prefill_throughput = num_tokens / (perf_counter() - t)
                else:
                    decode_throughput = -num_tokens / (perf_counter() - t)
                pbar.set_postfix({"Prefill": f"{int(prefill_throughput)}tok/s",
                                  "Decode": f"{int(decode_throughput)}tok/s"})
                for seq_id, token_ids in output:
                    outputs[seq_id] = token_ids
                    pbar.update(1)
                for seq in submitted:
                    error = getattr(seq, "output_error", None)
                    if error is not None:
                        raise RuntimeError(error)
            return [{"text": self.tokenizer.decode(
                         outputs[s.seq_id] if s.ignore_eos else self._trim_stop_tokens(outputs[s.seq_id])),
                     "token_ids": outputs[s.seq_id]} for s in submitted]
        except Exception:
            for seq in submitted:
                self.cancel_request(seq)
            raise
        finally:
            pbar.close()
