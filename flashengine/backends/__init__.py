import os

import torch


_backend = None


def detect_backend():
    env = os.getenv("FLASHENGINE_BACKEND", "auto").lower()

    if env != "auto":
        return env

    if getattr(torch, "corex", False) is True:
        return "corex"

    if hasattr(torch, "npu") and torch.npu.is_available():
        return "ascend310p"

    return "cuda"


def validate_backend_identity(requested: str) -> None:
    if _backend is not None and requested.lower() != _backend.name:
        raise RuntimeError(
            f"Backend {_backend.name} is already initialized in this process; "
            f"cannot switch to {requested}. Start a new process."
        )


def get_backend(requested: str | None = None):
    global _backend

    if requested is not None:
        validate_backend_identity(requested)
    if _backend is not None:
        return _backend

    name = detect_backend() if requested is None else requested.lower()

    if name == "cuda":
        from .cuda import CUDABackend

        _backend = CUDABackend()

    elif name == "corex":
        from .corex import CoreXBackend

        _backend = CoreXBackend()

    elif name == "ascend310p":
        from .ascend import Ascend310PBackend

        _backend = Ascend310PBackend()

    else:
        raise RuntimeError(
            f"Unsupported FlashEngine backend: {name}"
        )

    return _backend


def backend_supports(requested: str, capability: str) -> bool:
    """???????????????????????????"""
    name = detect_backend() if requested in (None, "", "auto") else requested.lower()
    if name == "cuda":
        from .cuda import CUDABackend as cls
    elif name == "corex":
        from .corex import CoreXBackend as cls
    elif name == "ascend310p":
        from .ascend import Ascend310PBackend as cls
    else:
        return False
    return bool(getattr(cls, capability, False))
