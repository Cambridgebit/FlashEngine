"""vLLM input prompt containers."""

from typing import Any, Optional


class TokensPrompt(dict):
    """Typed-dict equivalent for token-id prompts.

    Used as ``TokensPrompt(prompt_token_ids=[...])`` by the Triton backend;
    behaves like a mapping and stores ``prompt_token_ids`` under the key vLLM
    uses.
    """

    def __init__(
        self,
        *,
        prompt_token_ids,
        prompt: Optional[str] = None,
        multi_modal_data: Optional[dict] = None,
        mm_processor_kwargs: Optional[dict] = None,
        cache_salt: Optional[str] = None,
        **kwargs,
    ):
        super().__init__(
            prompt_token_ids=list(prompt_token_ids),
            prompt=prompt,
            multi_modal_data=multi_modal_data,
            mm_processor_kwargs=mm_processor_kwargs,
            cache_salt=cache_salt,
            **kwargs,
        )

    @property
    def prompt_token_ids(self):
        return self["prompt_token_ids"]


PromptType = Any
