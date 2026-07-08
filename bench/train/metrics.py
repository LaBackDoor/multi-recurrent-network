"""Forecast metrics for the bench harness.

All metrics operate in *standardized* (z-scored) space — the LTSF convention
(research plan §4.1.1). ``per_origin_se`` produces the per-forecast-origin
squared-error series that the Diebold–Mariano test consumes, pooled across
channels (channels are parallel forecasts at one origin, not temporal
neighbours — see spec §8).
"""

from typing import Optional

import numpy as np
import torch
from torch.utils.data import DataLoader


def mse(pred: torch.Tensor, true: torch.Tensor) -> float:
    return torch.mean((pred - true) ** 2).item()


def mae(pred: torch.Tensor, true: torch.Tensor) -> float:
    return torch.mean(torch.abs(pred - true)).item()


@torch.no_grad()
def per_origin_se(
    model: torch.nn.Module,
    dataset,
    device: torch.device,
    n_channels: Optional[int] = None,
    batch_size: int = 256,
) -> np.ndarray:
    """Per-forecast-origin squared error, averaged across channels.

    The dataset iterates in channel-major order (channel outer, window-start
    inner) with ``dataset.n_windows_per_channel`` windows per channel. We run
    the model over the whole dataset with ``shuffle=False`` (order preserved),
    take the mean SE over the H horizon for each window, reshape to
    ``[n_channels, n_win]`` and average over channels.

    Returns:
        array of length ``dataset.n_windows_per_channel``.
    """
    if n_channels is None:
        n_channels = getattr(dataset, "n_channels", None)
    if n_channels is None:
        raise ValueError("n_channels not given and dataset exposes no .n_channels")
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    per_window = []
    for X, y in loader:
        X = X.to(device)
        y = y.to(device)
        pred = model(X)  # [B, H]
        target = y.squeeze(-1)  # [B, H, 1] -> [B, H]
        se = ((pred - target) ** 2).mean(dim=1)  # [B]
        per_window.append(se.cpu().numpy())
    flat = np.concatenate(per_window)  # [n_channels * n_win], channel-major
    n_win = dataset.n_windows_per_channel
    assert flat.shape[0] == n_channels * n_win, (
        f"expected {n_channels * n_win} windows, got {flat.shape[0]}"
    )
    return flat.reshape(n_channels, n_win).mean(axis=0)  # [n_win]
