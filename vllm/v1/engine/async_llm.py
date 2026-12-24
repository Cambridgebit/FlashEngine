"""vLLM V1 ``AsyncLLM``-compatible engine backed by FlashEngine.

The Triton ``vllm`` Python backend only relies on the public Python surface
implemented here: ``AsyncEngineArgs.create_engine_config``, ``AsyncLLM.from_vllm_config``,
``AsyncLLM.generate`` (async generator of ``RequestOutput``), ``abort``,
``get_supported_tasks``, ``reset_mm_cache``, ``encode`` and ``shutdown``.
"""

import asyncio
import os
import threading
import time
from typing import Any, AsyncGenerator, Optional

from vllm.config import VllmConfig
from vllm.engine.arg_utils import build_flash_engine_options
from vllm.outputs import CompletionOutput, RequestOutput
from vllm.sampling_params import SamplingParams
from vllm.v1.metrics.loggers import StatLoggerBase
from vllm.v1.metrics.stats import (
    FinishedRequestStats,
    IterationStats,
    SchedulerStats,
)


class _PendingRequest:
    __slots__ = ("cancel_event",)

    def __init__(self) -> None:
        self.cancel_event = threading.Event()


def _create_flash_engine(model: str, options: dict):
    """Factory kept as a module symbol so tests can substitute a fake engine."""
    from flashengine import LLM

    return LLM(model, **options)


def _normalize_prompt(prompt: Any):
    """Return ``(engine_prompt, prompt_text)`` for FlashEngine.

    ``engine_prompt`` is either a raw string or a list of token ids, matching
    ``LLMEngine.add_request``. Prompt templates are *not* applied here: Triton
    clients (e.g. ``send_llm.sh`` / BLS models) already render them.
    """
    if isinstance(prompt, str):
        return prompt, prompt
    if isinstance(prompt, dict):
        if prompt.get("multi_modal_data"):
            raise ValueError(
                "FlashEngine vLLM compat does not support multimodal prompt data"
            )
        token_ids = prompt.get("prompt_token_ids")
        if token_ids is not None:
            ids = [int(token) for token in token_ids]
            if not ids:
                raise ValueError("prompt_token_ids must not be empty")
            text = prompt.get("prompt")
            return ids, text if isinstance(text, str) else None
        text = prompt.get("prompt")
        if isinstance(text, str):
            return text, text
        raise ValueError("prompt dict must contain prompt or prompt_token_ids")
    if isinstance(prompt, (list, tuple)):
        ids = [int(token) for token in prompt]
        if not ids:
            raise ValueError("prompt token ids must not be empty")
        return ids, None
    # Duck-typed TokensPrompt-like objects.
    token_ids = getattr(prompt, "prompt_token_ids", None)
    if token_ids is not None:
        ids = [int(token) for token in token_ids]
        if not ids:
            raise ValueError("prompt_token_ids must not be empty")
        prompt_text = getattr(prompt, "prompt", None)
        return ids, prompt_text if isinstance(prompt_text, str) else None
    raise TypeError(f"Unsupported prompt type for FlashEngine: {type(prompt).__name__}")


def _to_flash_sampling(sampling_params: Any):
    from flashengine.sampling_params import SamplingParams as FlashSamplingParams

    if isinstance(sampling_params, dict):
        sampling_params = SamplingParams(**sampling_params)
    if not isinstance(sampling_params, SamplingParams):
        raise TypeError(
            f"sampling_params must be vllm.sampling_params.SamplingParams, got {type(sampling_params).__name__}"
        )
    if os.environ.get("FLASHENGINE_VLLM_COMPAT_DEBUG_SAMPLING") == "1":
        print(f"[FlashEngine] vllm-compat sampling_params: {sampling_params!r}", flush=True)

    n = getattr(sampling_params, "n", 1)
    if n not in (None, 1):
        raise ValueError("FlashEngine vLLM compat supports n=1 only")
    best_of = getattr(sampling_params, "best_of", None)
    if best_of not in (None, 1):
        raise ValueError("FlashEngine vLLM compat supports best_of=1 only")

    max_tokens = getattr(sampling_params, "max_tokens", 16)
    max_tokens = 16 if max_tokens is None else int(max_tokens)
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")

    temperature = getattr(sampling_params, "temperature", 1.0)
    temperature = 1.0 if temperature is None else float(temperature)
    top_p = getattr(sampling_params, "top_p", 1.0)
    top_p = 1.0 if top_p is None else float(top_p)
    top_k = getattr(sampling_params, "top_k", -1)
    top_k = 0 if top_k is None or int(top_k) < 0 else int(top_k)
    ignore_eos = bool(getattr(sampling_params, "ignore_eos", False))

    return FlashSamplingParams(
        temperature=temperature,
        max_tokens=max_tokens,
        top_p=top_p,
        top_k=top_k,
        ignore_eos=ignore_eos,
    )


class AsyncLLM:
    """Drop-in replacement for vLLM's V1 ``AsyncLLM`` using FlashEngine."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        *,
        usage_context: Any = None,
        stat_loggers: Optional[list] = None,
        enable_log_requests: bool = False,
        aggregate_engine_logging: bool = False,
        disable_log_stats: bool = False,
    ):
        from flashengine.serving import EngineService

        self.vllm_config = vllm_config
        self.usage_context = usage_context
        self.enable_log_requests = enable_log_requests
        self.aggregate_engine_logging = aggregate_engine_logging
        self.disable_log_stats = disable_log_stats

        model, engine_options, service_options = build_flash_engine_options(vllm_config)
        self.model = model
        self.engine_options = engine_options
        self._service = EngineService(
            lambda: _create_flash_engine(model, dict(engine_options)),
            **service_options,
        )

        self._closed = False
        self._lock = threading.Lock()
        self._pending: dict[str, _PendingRequest] = {}
        self._stat_loggers: list[StatLoggerBase] = []
        for factory in stat_loggers or []:
            if factory is None:
                continue
            try:
                if hasattr(factory, "record"):
                    logger = factory
                else:
                    logger = factory(vllm_config, 0)
            except TypeError:
                logger = factory(vllm_config, engine_index=0)
            if logger is not None:
                self._stat_loggers.append(logger)
        for logger in self._stat_loggers:
            try:
                logger.log_engine_initialized()
            except Exception:
                pass
        print(
            f"[FlashEngine] vLLM-compatible AsyncLLM ready: model={model} "
            f"max_model_len={vllm_config.model_config.max_model_len}",
            flush=True,
        )

    @classmethod
    def from_vllm_config(
        cls,
        vllm_config: VllmConfig,
        usage_context: Any = None,
        stat_loggers: Optional[list] = None,
        enable_log_requests: bool = False,
        aggregate_engine_logging: bool = False,
        disable_log_stats: bool = False,
        **kwargs,
    ) -> "AsyncLLM":
        return cls(
            vllm_config=vllm_config,
            usage_context=usage_context,
            stat_loggers=stat_loggers,
            enable_log_requests=enable_log_requests,
            aggregate_engine_logging=aggregate_engine_logging,
            disable_log_stats=disable_log_stats,
        )

    async def get_supported_tasks(self) -> tuple[str, ...]:
        # FlashEngine currently serves text generation only.
        return ("generate",)

    async def reset_mm_cache(self) -> None:
        return None

    async def check_health(self) -> None:
        if self._closed:
            raise RuntimeError("FlashEngine AsyncLLM is shut down")
        fatal = getattr(self._service, "_fatal", None)
        if fatal is not None:
            raise RuntimeError(str(fatal))
        thread = getattr(self._service, "_thread", None)
        if thread is not None and not thread.is_alive():
            raise RuntimeError("FlashEngine driver thread is not running")

    async def abort(self, request_id: str) -> None:
        with self._lock:
            pending = self._pending.get(request_id)
        if pending is not None:
            pending.cancel_event.set()

    async def encode(
        self,
        prompt: Any,
        pooling_params: Any,
        request_id: str,
        **kwargs,
    ) -> AsyncGenerator[Any, None]:
        raise NotImplementedError("FlashEngine vLLM compat does not support embeddings")
        yield  # pragma: no cover - makes this an async generator

    async def generate(
        self,
        prompt: Any,
        sampling_params: Any,
        request_id: str,
        *,
        lora_request: Any = None,
        **kwargs,
    ) -> AsyncGenerator[RequestOutput, None]:
        if self._closed:
            raise RuntimeError("FlashEngine AsyncLLM is shut down")
        if lora_request is not None:
            raise NotImplementedError(
                "FlashEngine vLLM compat does not support per-request LoRA adapters"
            )

        engine_prompt, prompt_text = _normalize_prompt(prompt)
        flash_sampling = _to_flash_sampling(sampling_params)

        loop = asyncio.get_running_loop()
        event_queue: asyncio.Queue = asyncio.Queue()
        pending = _PendingRequest()
        with self._lock:
            if request_id in self._pending:
                raise ValueError(f"Duplicate in-flight request_id: {request_id}")
            self._pending[request_id] = pending

        def on_event(result, error, final):
            try:
                loop.call_soon_threadsafe(
                    event_queue.put_nowait, (result, error, bool(final))
                )
            except RuntimeError:
                # Event loop already closed during shutdown.
                pass

        try:
            self._service.submit(
                engine_prompt,
                flash_sampling,
                stream=True,
                callback=on_event,
                cancelled=pending.cancel_event.is_set,
            )
        except Exception:
            with self._lock:
                self._pending.pop(request_id, None)
            raise

        self._notify_scheduler()

        started_at = time.monotonic()
        first_token_at = None
        last_token_at = None
        inter_token_latencies: list[float] = []
        token_ids: list[int] = []
        previous_token_count = 0
        prompt_tokens = 0
        finished = False

        try:
            while True:
                result, error, final = await event_queue.get()
                if error is not None:
                    if pending.cancel_event.is_set() or isinstance(error, InterruptedError):
                        return
                    raise error
                if result is None:
                    if final:
                        break
                    continue

                now = time.monotonic()
                new_ids = [int(token) for token in (result.get("token_ids") or [])]
                token_ids.extend(new_ids)
                completion_tokens = int(result.get("completion_tokens", len(token_ids)))
                if completion_tokens > len(token_ids):
                    token_ids.extend([0] * (completion_tokens - len(token_ids)))
                elif len(token_ids) > completion_tokens:
                    del token_ids[completion_tokens:]

                new_count = len(token_ids) - previous_token_count
                previous_token_count = len(token_ids)
                if new_count > 0:
                    if first_token_at is None:
                        first_token_at = now
                    if last_token_at is not None:
                        interval = max(0.0, now - last_token_at)
                        inter_token_latencies.extend([interval / new_count] * new_count)
                    elif new_count > 1:
                        inter_token_latencies.extend([0.0] * (new_count - 1))
                    last_token_at = now

                if result.get("prompt_tokens"):
                    prompt_tokens = int(result["prompt_tokens"])
                is_finished = bool(
                    final or result.get("finished") or result.get("finish_reason")
                )
                finish_reason = result.get("finish_reason") or None
                if not is_finished:
                    finish_reason = None
                text = result.get("text", "")

                output = CompletionOutput(
                    index=0,
                    text=text,
                    token_ids=list(token_ids),
                    cumulative_logprob=None,
                    logprobs=None,
                    finish_reason=finish_reason,
                )
                request_output = RequestOutput(
                    request_id=request_id,
                    prompt=prompt_text,
                    prompt_token_ids=[0] * prompt_tokens,
                    outputs=[output],
                    finished=is_finished,
                )
                yield request_output

                if is_finished:
                    finished = True
                    self._record_finished(
                        request_id=request_id,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=len(token_ids),
                        started_at=started_at,
                        first_token_at=first_token_at,
                        finished_at=now,
                        inter_token_latencies=inter_token_latencies,
                    )
                    break
        finally:
            with self._lock:
                self._pending.pop(request_id, None)
            if not finished:
                pending.cancel_event.set()
            self._notify_scheduler()

    def _notify_scheduler(self) -> None:
        if not self._stat_loggers:
            return
        with self._lock:
            active = len(self._pending)
        scheduler_stats = SchedulerStats(
            num_waiting_reqs=0,
            num_running_reqs=active,
        )
        for logger in list(self._stat_loggers):
            try:
                logger.record(
                    scheduler_stats=scheduler_stats,
                    iteration_stats=None,
                    mm_cache_stats=None,
                )
            except Exception:
                pass

    def _record_finished(
        self,
        *,
        request_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        started_at: float,
        first_token_at: Optional[float],
        finished_at: float,
        inter_token_latencies: list[float],
    ) -> None:
        if not self._stat_loggers:
            return
        e2e = max(0.0, finished_at - started_at)
        ttft = max(0.0, (first_token_at or finished_at) - started_at)
        finished = FinishedRequestStats(
            e2e_latency=e2e,
            num_prompt_tokens=prompt_tokens,
            num_generation_tokens=completion_tokens,
            request_id=request_id,
        )
        iteration_stats = IterationStats(
            num_generation_tokens=completion_tokens,
            num_prompt_tokens=prompt_tokens,
            time_to_first_tokens_iter=[ttft],
            inter_token_latencies_iter=list(inter_token_latencies),
            finished_requests=[finished],
            n_params_iter=[1],
        )
        with self._lock:
            running = max(0, len(self._pending) - 1)
        scheduler_stats = SchedulerStats(
            num_waiting_reqs=0,
            num_running_reqs=running,
        )
        for logger in list(self._stat_loggers):
            try:
                logger.record(
                    scheduler_stats=scheduler_stats,
                    iteration_stats=iteration_stats,
                    mm_cache_stats=None,
                )
            except Exception:
                pass

    def shutdown(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            pending = list(self._pending.values())
        for item in pending:
            item.cancel_event.set()
        service = getattr(self, "_service", None)
        if service is not None:
            try:
                service.close()
            except Exception as exc:
                print(f"[FlashEngine] AsyncLLM shutdown warning: {exc}", flush=True)
