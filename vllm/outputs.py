"""vLLM output containers returned by the FlashEngine compatibility engine."""

from dataclasses import dataclass, field
from typing import Any, Generic, Optional, TypeVar

T = TypeVar("T")


@dataclass
class CompletionOutput:
    index: int
    text: str
    token_ids: list[int] = field(default_factory=list)
    cumulative_logprob: Optional[float] = None
    logprobs: Any = None
    finish_reason: Optional[str] = None
    stop_reason: Any = None


@dataclass
class RequestOutput:
    request_id: str
    prompt: Optional[str] = None
    prompt_token_ids: Optional[list[int]] = None
    outputs: list[CompletionOutput] = field(default_factory=list)
    finished: bool = False
    metrics: Any = None
    lora_request: Any = None
    encoder_prompt: Any = None
    encoder_prompt_token_ids: Optional[list[int]] = None
    num_cached_tokens: Optional[int] = None
    kv_transfer_params: Any = None


@dataclass
class EmbeddingOutput:
    embedding: list[float]
    index: int = 0


@dataclass
class PoolingRequestOutput(Generic[T]):
    request_id: str
    outputs: Any
    prompt_token_ids: Optional[list[int]] = None
    finished: bool = True
    metrics: Any = None


@dataclass
class EmbeddingRequestOutput(PoolingRequestOutput):
    @classmethod
    def from_base(cls, output: PoolingRequestOutput) -> "EmbeddingRequestOutput":
        embeddings = output.outputs
        if isinstance(embeddings, (list, tuple)) and embeddings and not isinstance(
            embeddings[0], EmbeddingOutput
        ):
            return cls(
                request_id=output.request_id,
                outputs=EmbeddingOutput(embedding=list(embeddings[0])),
                prompt_token_ids=output.prompt_token_ids,
                finished=output.finished,
                metrics=output.metrics,
            )
        return cls(
            request_id=output.request_id,
            outputs=embeddings,
            prompt_token_ids=output.prompt_token_ids,
            finished=output.finished,
            metrics=output.metrics,
        )
