"""vLLM SamplingParams subset (real classes, stdlib annotations).

The Triton vLLM backend introspects ``SamplingParams.__annotations__`` to cast
JSON request parameters, so annotations in this module must stay real typing
objects (never postpone them with ``from __future__ import annotations``).
"""

from typing import Any, Optional, Union


class StructuredOutputsParams:
    def __init__(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __repr__(self):
        fields = ", ".join(f"{k}={v!r}" for k, v in sorted(self.__dict__.items()))
        return f"StructuredOutputsParams({fields})"


class GuidedDecodingParams(StructuredOutputsParams):
    """Legacy name used by older Triton vLLM backend revisions."""


class SamplingParams:
    n: int = 1
    best_of: Optional[int] = None
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = -1
    min_p: float = 0.0
    seed: Optional[int] = None
    stop: Optional[Union[str, list[str]]] = None
    stop_token_ids: Optional[list[int]] = None
    ignore_eos: bool = False
    max_tokens: Optional[int] = 16
    min_tokens: int = 0
    logprobs: Optional[int] = None
    prompt_logprobs: Optional[int] = None
    detokenize: bool = True
    skip_special_tokens: bool = True
    spaces_between_special_tokens: bool = True
    include_stop_str_in_output: bool = False
    truncate_prompt_tokens: Optional[int] = None
    output_kind: Any = None
    structured_outputs: Optional[StructuredOutputsParams] = None
    guided_decoding: Optional[GuidedDecodingParams] = None
    logit_bias: Optional[dict] = None
    allowed_token_ids: Optional[list[int]] = None
    bad_words: Optional[list[str]] = None
    use_beam_search: bool = False
    extra_args: Optional[dict] = None

    def __init__(
        self,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = -1,
        max_tokens: Optional[int] = 16,
        min_tokens: int = 0,
        stop: Optional[Union[str, list[str]]] = None,
        stop_token_ids: Optional[list[int]] = None,
        ignore_eos: bool = False,
        n: int = 1,
        best_of: Optional[int] = None,
        seed: Optional[int] = None,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        min_p: float = 0.0,
        logprobs: Optional[int] = None,
        prompt_logprobs: Optional[int] = None,
        detokenize: bool = True,
        skip_special_tokens: bool = True,
        spaces_between_special_tokens: bool = True,
        include_stop_str_in_output: bool = False,
        truncate_prompt_tokens: Optional[int] = None,
        output_kind: Any = None,
        structured_outputs: Optional[StructuredOutputsParams] = None,
        guided_decoding: Optional[GuidedDecodingParams] = None,
        logit_bias: Optional[dict] = None,
        allowed_token_ids: Optional[list[int]] = None,
        bad_words: Optional[list[str]] = None,
        use_beam_search: bool = False,
        extra_args: Optional[dict] = None,
        **kwargs,
    ):
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.max_tokens = max_tokens
        self.min_tokens = min_tokens
        self.stop = stop
        self.stop_token_ids = stop_token_ids
        self.ignore_eos = ignore_eos
        self.n = n
        self.best_of = best_of
        self.seed = seed
        self.presence_penalty = presence_penalty
        self.frequency_penalty = frequency_penalty
        self.repetition_penalty = repetition_penalty
        self.min_p = min_p
        self.logprobs = logprobs
        self.prompt_logprobs = prompt_logprobs
        self.detokenize = detokenize
        self.skip_special_tokens = skip_special_tokens
        self.spaces_between_special_tokens = spaces_between_special_tokens
        self.include_stop_str_in_output = include_stop_str_in_output
        self.truncate_prompt_tokens = truncate_prompt_tokens
        self.output_kind = output_kind
        self.structured_outputs = structured_outputs
        self.guided_decoding = guided_decoding
        self.logit_bias = logit_bias
        self.allowed_token_ids = allowed_token_ids
        self.bad_words = bad_words
        self.use_beam_search = use_beam_search
        self.extra_args = extra_args
        for key, value in kwargs.items():
            setattr(self, key, value)

    def __repr__(self):
        fields = ", ".join(
            f"{key}={getattr(self, key)!r}" for key in sorted(vars(self))
        )
        return f"SamplingParams({fields})"
