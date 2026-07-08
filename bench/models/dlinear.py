"""Canonical LTSF-Linear baselines: DLinear, NLinear, RLinear.

All three are channel-shared (``individual=False`` in the reference repo): one
weight set is applied across every channel. The harness feeds channel-independent
windows shaped ``[B, L, 1]`` and each model returns ``[B, H]``.

DLinear param count at L=336, H=96 is exactly ``2*(336*96 + 96) = 64704`` — two
``Linear(L, H)`` heads (seasonal + trend); the moving-average decomposition and
RevIN normalisation add no (or negligible) parameters. This is the C1 validation
anchor (spec §5.3).

Source lineage: Zeng et al., "Are Transformers Effective for Time Series
Forecasting?" (LTSF-Linear); RevIN from Kim et al. 2022.
"""

import torch
import torch.nn as nn

from bench.models import count_params  # re-export (single canonical definition)

__all__ = ["DLinear", "NLinear", "RLinear", "count_params"]


class _MovingAvg(nn.Module):
    """Moving-average smoother that preserves sequence length.

    Ends are padded by replicating the first/last step (canonical LTSF-Linear
    Autoformer-style decomposition), then a stride-1 ``AvgPool1d`` is applied.
    Parameter-free.
    """

    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=1, padding=0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: [B, L, C]
        pad = (self.kernel_size - 1) // 2
        front = x[:, 0:1, :].repeat(1, pad, 1)
        end = x[:, -1:, :].repeat(1, self.kernel_size - 1 - pad, 1)
        x = torch.cat([front, x, end], dim=1)
        x = self.avg(x.permute(0, 2, 1)).permute(0, 2, 1)
        return x


class _SeriesDecomp(nn.Module):
    """Split a series into (seasonal residual, trend/moving-average)."""

    def __init__(self, kernel_size: int):
        super().__init__()
        self.moving_avg = _MovingAvg(kernel_size)

    def forward(self, x: torch.Tensor):  # x: [B, L, C]
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class DLinear(nn.Module):
    """Decomposition-Linear. Channel-shared seasonal + trend Linear(L, H)."""

    def __init__(self, L: int, H: int, kernel: int = 25):
        super().__init__()
        self.L = L
        self.H = H
        self.decomposition = _SeriesDecomp(kernel)
        self.Linear_Seasonal = nn.Linear(L, H)
        self.Linear_Trend = nn.Linear(L, H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, 1] -> [B, H]
        seasonal, trend = self.decomposition(x)          # each [B, L, 1]
        seasonal = self.Linear_Seasonal(seasonal.permute(0, 2, 1))  # [B, 1, H]
        trend = self.Linear_Trend(trend.permute(0, 2, 1))           # [B, 1, H]
        out = seasonal + trend                                       # [B, 1, H]
        return out.squeeze(1)                                        # [B, H]


class NLinear(nn.Module):
    """Normalisation-Linear. Subtract the last input value, Linear, add it back."""

    def __init__(self, L: int, H: int):
        super().__init__()
        self.L = L
        self.H = H
        self.Linear = nn.Linear(L, H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, 1] -> [B, H]
        seq_last = x[:, -1:, :].detach()                 # [B, 1, 1]
        x = x - seq_last
        out = self.Linear(x.permute(0, 2, 1))            # [B, 1, H]
        out = out + seq_last                             # broadcast add
        return out.squeeze(1)                            # [B, H]


class _RevIN(nn.Module):
    """Reversible instance normalisation with learnable affine (Kim et al. 2022)."""

    def __init__(self, num_features: int = 1, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.affine_weight = nn.Parameter(torch.ones(num_features))
        self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:  # x: [B, T, C]
        if mode == "norm":
            self._mean = x.mean(dim=1, keepdim=True).detach()
            self._stdev = torch.sqrt(
                x.var(dim=1, keepdim=True, unbiased=False) + self.eps
            ).detach()
            x = (x - self._mean) / self._stdev
            return x * self.affine_weight + self.affine_bias
        if mode == "denorm":
            x = (x - self.affine_bias) / self.affine_weight
            return x * self._stdev + self._mean
        raise ValueError(f"unknown RevIN mode {mode!r}")


class RLinear(nn.Module):
    """RevIN + a single shared Linear(L, H) head (often the strongest LTSF linear)."""

    def __init__(self, L: int, H: int, num_features: int = 1):
        super().__init__()
        self.L = L
        self.H = H
        self.revin = _RevIN(num_features)
        self.Linear = nn.Linear(L, H)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, 1] -> [B, H]
        x = self.revin(x, "norm")                        # [B, L, 1]
        out = self.Linear(x.permute(0, 2, 1)).permute(0, 2, 1)  # [B, H, 1]
        out = self.revin(out, "denorm")                  # [B, H, 1]
        return out.squeeze(-1)                           # [B, H]
