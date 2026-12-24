"""vLLM usage context enum (only values are used by callers)."""

from enum import Enum


class UsageContext(Enum):
    UNSPECIFIED = "unspecified"
    LLM_CLASS = "llm_class"
    ENGINE = "engine"
    API_SERVER = "api_server"
    OPENAI_API_SERVER = "openai_api_server"
    OPENAI_BATCH_RUNNER = "openai_batch_runner"
    OPENAI_REALTIME_SERVER = "openai_realtime_server"
    OPENAI_EMBEDDING_SERVER = "openai_embedding_server"
    OPENAI_SCORE_SERVER = "openai_score_server"
