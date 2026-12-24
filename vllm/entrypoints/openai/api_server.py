"""Compatibility helper imported by older Triton vLLM backend revisions."""

from contextlib import asynccontextmanager
from typing import Optional

from vllm.usage.usage_lib import UsageContext


@asynccontextmanager
async def build_async_engine_client_from_engine_args(
    engine_args,
    *,
    usage_context: UsageContext = UsageContext.OPENAI_API_SERVER,
    disable_frontend_multiprocessing: bool = False,
    stat_loggers: Optional[list] = None,
    logger=None,
):
    vllm_config = engine_args.create_engine_config(usage_context=usage_context)
    from vllm.v1.engine.async_llm import AsyncLLM

    async_llm = AsyncLLM.from_vllm_config(
        vllm_config=vllm_config,
        usage_context=usage_context,
        stat_loggers=stat_loggers,
        enable_log_requests=bool(getattr(engine_args, "enable_log_requests", False)),
        aggregate_engine_logging=bool(
            getattr(engine_args, "aggregate_engine_logging", False)
        ),
        disable_log_stats=bool(getattr(engine_args, "disable_log_stats", False)),
    )
    try:
        await async_llm.reset_mm_cache()
        yield async_llm
    finally:
        async_llm.shutdown()
