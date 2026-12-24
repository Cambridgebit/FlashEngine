"""vLLM engine protocol (typing surface used by the Triton backend)."""

from typing import Any, AsyncGenerator


class EngineClient:
    """Marker base for the vLLM EngineClient protocol."""

    async def generate(
        self,
        prompt: Any,
        sampling_params: Any,
        request_id: str,
        **kwargs,
    ) -> AsyncGenerator[Any, None]:
        raise NotImplementedError

    async def encode(self, prompt: Any, pooling_params: Any, request_id: str, **kwargs):
        raise NotImplementedError

    async def abort(self, request_id: str) -> None:
        raise NotImplementedError
