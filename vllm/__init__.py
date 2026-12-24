"""vLLM-compatible Python facade backed by FlashEngine.

This package intentionally uses the ``vllm`` name so an existing Triton
``vllm_backend`` (which imports ``vllm.*``) can run unmodified on top of
FlashEngine by putting this repository root in front of the real vLLM package
on ``sys.path`` / ``PYTHONPATH``.

Only the public API surface consumed by Triton's vLLM Python backend is
implemented; the actual engine, scheduler, KV cache and sampling live in
``flashengine``.
"""

import sys as _sys
from pathlib import Path as _Path

_REPO_ROOT = str(_Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in _sys.path:
    _sys.path.append(_REPO_ROOT)

__version__ = "0.26.0"
__all__ = ["LLM", "LLMEngine", "SamplingParams"]


def __getattr__(name):
    if name == "SamplingParams":
        from vllm.sampling_params import SamplingParams

        return SamplingParams
    if name in ("LLM", "LLMEngine"):
        import flashengine

        return getattr(flashengine, name)
    raise AttributeError(name)
