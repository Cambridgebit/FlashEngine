import torch
from torch import nn


class Sampler(nn.Module):
    def __init__(self, *, device_rng: bool = True):
        super().__init__()
        self.fast_top_p = True
        self.device_rng = device_rng
        # Graph capture cannot allocate or copy a random tensor on the capture
        # stream.  Callers that capture sampling set this to a fixed device
        # tensor and refresh its contents before each replay.
        self.uniform_override = None
    def _exponential_noise(self, reference):
        # CUDA RNG 可捕获且每次 replay 推进；CPU 随机数不会进入设备图。
        if self.device_rng:
            return torch.empty_like(reference).exponential_().clamp_min_(1e-10)
        return torch.empty(reference.shape, dtype=reference.dtype, device="cpu").exponential_().clamp_min_(1e-10).to(reference.device)
    def _filter_logits(self, logits, t, top_ps, top_ks):
        scaled = logits.float() / t.unsqueeze(dim=1)
        sorted_logits, sorted_idx = scaled.sort(dim=-1, descending=True)
        ranks = torch.arange(sorted_logits.size(-1), device=logits.device)
        sorted_logits.masked_fill_(ranks.unsqueeze(0) >= top_ks.unsqueeze(1), float("-inf"))
        probs = sorted_logits.softmax(dim=-1)
        cumulative = probs.cumsum(dim=-1)
        before = torch.cat((torch.zeros_like(cumulative[:, :1]), cumulative[:, :-1]), dim=-1)
        sorted_logits.masked_fill_(before >= top_ps.unsqueeze(1), float("-inf"))
        return sorted_logits, sorted_idx
    @staticmethod
    def _no_filter_needed(top_ps, top_ks, vocab: int) -> bool:
        """True when top-k/top-p would keep the full vocabulary.

        In that case the filtering sort/softmax/cumsum is a pure no-op and
        Gumbel-max can sample directly over the logits (large win on NPU for
        the 16-row DFlash verify batch).
        """
        if top_ps is not None:
            p = top_ps.float().reshape(-1)
            if bool((p < 1.0).any().item()):
                return False
        if top_ks is not None:
            k = top_ks.reshape(-1)
            if bool(((k > 0) & (k < vocab)).any().item()):
                return False
        return True

    def _cdf_sample_npu(self, logits, t):
        scaled = logits.float() / t.unsqueeze(dim=1)
        probs = torch.softmax(scaled, dim=-1)
        cdf = torch.cumsum(probs, dim=-1)
        if self.uniform_override is not None:
            u = self.uniform_override
        else:
            u = torch.rand((logits.shape[0], 1), dtype=torch.float32, device="cpu").to(logits.device)
        return torch.searchsorted(cdf, u).squeeze(1).clamp_max(logits.size(-1) - 1)

    def _forward_cdf_npu(self, logits, t, greedy):
        """Inverse-CDF sampling on NPU using only ``rows`` CPU uniforms.

        ``torch`` CPU exponential_/sort over [rows, vocab] is prohibitively slow
        on 310P (single OMP thread + slow AICore sort).  When top-k/top-p do
        not filter anything, sampling from softmax(logits / T) is equivalent to
        a single search on the cumulative distribution, so only one uniform per
        row is needed; softmax/cumsum/searchsorted all run in ~1ms after warmup.
        """
        sampled = self._cdf_sample_npu(logits, t)
        return torch.where(greedy, logits.argmax(dim=-1), sampled)

    def _forward_no_filter(self, logits, t, greedy, nongreedy=False):
        if logits.device.type == "npu" and not self.device_rng:
            if nongreedy:
                return self._cdf_sample_npu(logits, t)
            return self._forward_cdf_npu(logits, t, greedy)
        scaled = logits.float() / t.unsqueeze(dim=1)
        noise = self._exponential_noise(scaled).log_().neg_()
        sampled = (scaled + noise).argmax(dim=-1)
        if nongreedy:
            return sampled
        return torch.where(greedy, logits.argmax(dim=-1), sampled)

    def _forward_fast(self, logits, t, greedy, top_ps, top_ks, no_filter=None):
        if no_filter is None:
            no_filter = self._no_filter_needed(top_ps, top_ks, logits.size(-1))
        if no_filter:
            return self._forward_no_filter(logits, t, greedy)
        sorted_logits, sorted_idx = self._filter_logits(logits, t, top_ps, top_ks)
        noise = self._exponential_noise(sorted_logits).log_().neg_()
        selected = (sorted_logits + noise).argmax(dim=-1, keepdim=True)
        sampled = sorted_idx.gather(1, selected).squeeze(1)
        return torch.where(greedy, logits.argmax(dim=-1), sampled)
    def _forward_legacy(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor,
        top_ks: torch.Tensor,
    ):
        greedy = temperatures <= 1e-10
        t = torch.where(greedy, torch.ones_like(temperatures), temperatures)
        sorted_logits, sorted_idx = self._filter_logits(logits, t, top_ps, top_ks)
        probs = sorted_logits.softmax(dim=-1)
        selected = (probs / self._exponential_noise(probs)).argmax(dim=-1, keepdim=True)
        sample_ids = sorted_idx.gather(1, selected).squeeze(1)
        greedy_ids = logits.argmax(dim=-1)
        return torch.where(greedy, greedy_ids, sample_ids)
    def forward_verify_native(self, logits, temperatures, top_ps, top_ks):
        greedy = temperatures <= 1e-10
        t = torch.where(greedy, torch.ones_like(temperatures), temperatures)
        scaled = logits.float() / t[:, None]
        ks = top_ks.clamp(1, logits.shape[-1]).to(torch.int32)
        ids = self.verify_native_op(scaled, ks, top_ps,
                                    filter_apply_order="top_k_first", check_nan=False)
        return torch.where(greedy, logits.argmax(dim=-1), ids.to(torch.int64))
    def forward_native(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor,
        top_ks: torch.Tensor,
        no_filter: bool | None = None,
        nongreedy: bool = False,
    ):
        if self.fast_top_p:
            if nongreedy:
                if no_filter is None:
                    no_filter = self._no_filter_needed(top_ps, top_ks, logits.size(-1))
                if no_filter:
                    return self._forward_no_filter(logits, temperatures, None, nongreedy=True)
            greedy = temperatures <= 1e-10
            t = torch.where(greedy, torch.ones_like(temperatures), temperatures)
            return self._forward_fast(logits, t, greedy, top_ps, top_ks, no_filter)
        return self._forward_legacy(logits, temperatures, top_ps, top_ks)
    def forward(
        self,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        top_ps: torch.Tensor,
        top_ks: torch.Tensor,
        no_filter: bool | None = None,
        nongreedy: bool = False,
    ):
        return self.forward_native(logits, temperatures, top_ps, top_ks, no_filter, nongreedy)
