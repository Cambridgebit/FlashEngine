import torch
from torch import nn
import torch.nn.functional as F
from flashengine.backends import get_backend


class RMSNorm(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.backend = get_backend()
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.backend.rms_norm(x, self.weight, self.eps)
        return self.backend.add_rms_norm(x, residual, self.weight, self.eps)


class GemmaRMSNorm(nn.Module):
    'Gemma 式 RMSNorm：out = rmsnorm(x) * (1 + weight)，weight 检查点存零基增量。'
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.backend = get_backend()
    def _gemma_norm(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x = x * (1.0 + self.weight.float())
        return x.to(orig_dtype)
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if x.is_cuda and getattr(self.backend, "supports_fused_qwen35_norm", False):
            return self.backend.qwen35_norm(x, self.weight, self.eps, residual=residual)
        if residual is None:
            return self._gemma_norm(x)
        summed = x + residual
        return self._gemma_norm(summed), summed


class RMSNormGated(nn.Module):
    '门控 RMSNorm（GDN 输出归一化）：out = rmsnorm(x) * silu(z)（norm_before_gate=True）。'
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        activation: str = "silu",
    ) -> None:
        super().__init__()
        self.eps = eps
        assert activation in ("silu", "swish", "sigmoid"), f"不支持的 gate 激活 {activation}"
        self.activation = activation
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.backend = get_backend()
    def forward(self, x: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and getattr(self.backend, "supports_fused_qwen35_norm", False):
            return self.backend.qwen35_norm(x, self.weight, self.eps, gate=gate, activation=self.activation)
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        x = self.weight * x.to(orig_dtype)
        act = F.sigmoid if self.activation == "sigmoid" else F.silu
        x = x * act(gate.to(torch.float32))
        return x.to(orig_dtype)
