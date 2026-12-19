"""Fixed per-depth statistics for signed gains in the target's physical unit."""

import torch
from torch import nn


class DepthGainMAD(nn.Module):
    def __init__(self, depth):
        super().__init__()
        for name in ("mean", "mad", "scale"):
            self.register_buffer(name, torch.full((depth - 1,), float("nan"), dtype=torch.double))
        self.register_buffer("sample_count", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def fit(self, gains):
        if gains.ndim != 2 or gains.shape[1:] != self.mean.shape or not len(gains):
            raise ValueError("Expected nonempty training gains of shape [N, K-1]")
        gains = gains.to(device="cpu", dtype=torch.double)
        if not torch.isfinite(gains).all():
            raise FloatingPointError("Non-finite training gains")
        mean = gains.mean(0)
        mad = (gains - mean).abs().mean(0)
        self.mean.copy_(mean)
        self.mad.copy_(mad)
        self.scale.copy_(mad.clamp_min(1e-8))
        self.sample_count.fill_(len(gains))

    def encode(self, gains):
        return ((gains - self.mean) / self.scale).to(gains.dtype)

    def decode_step(self, score, depth):
        return score * self.scale[depth - 1] + self.mean[depth - 1]
