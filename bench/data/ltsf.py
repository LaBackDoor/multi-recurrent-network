"""Channel-independent LTSF windowing + train-only standardization (spec sec 4.3-4.4).

The ETT frame is loaded as ``[n, 7]`` float32 (date dropped). A ``StandardScaler``
is fit on the **train slice only** and applied to the full series, so val/test
are transformed with train mu/sigma (no leakage). ``LTSFWindowDataset`` yields
one ``(X:[L,1], y:[H,1])`` pair per (channel, window-start), enumerated in
**channel-major** order (channel outer loop, window-start inner) with no internal
shuffling -- downstream per-origin metrics depend on this exact layout.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


def load_ett_frame(path: str) -> np.ndarray:
    """Load an ETT CSV as a float32 ``[n, 7]`` array with the date column dropped.

    Args:
        path: Path to an ETT CSV (columns ``date`` + 7 variates).

    Returns:
        A ``[n, 7]`` ``float32`` numpy array of the 7 variates in column order.
    """
    df = pd.read_csv(path)
    df = df.drop(columns=["date"])
    return df.values.astype(np.float32)


def fit_scaler(raw: np.ndarray, train_start: int, train_stop: int) -> StandardScaler:
    """Fit a per-channel ``StandardScaler`` on the train slice ONLY.

    Args:
        raw: Full ``[n, 7]`` series (unstandardized).
        train_start: Inclusive start row of the train slice.
        train_stop: Exclusive stop row of the train slice.

    Returns:
        A fitted ``StandardScaler`` whose ``mean_``/``scale_`` come solely from
        ``raw[train_start:train_stop]``. Apply it to the *full* series with
        ``scaler.transform(raw)`` so val/test use train mu/sigma.
    """
    n = len(raw)
    if not (0 <= train_start < train_stop <= n):
        raise ValueError(
            f"invalid train slice [{train_start}:{train_stop}] for {n}-row series"
        )
    # Tripwire: a misconfigured runner passing (0, len(raw)) would fit on the
    # whole series and leak val/test statistics. The canonical ETT train slice
    # is ~50% of the series, so >75% is a strong misconfiguration signal.
    if train_stop - train_start > int(0.75 * n):
        raise ValueError(
            f"train slice [{train_start}:{train_stop}] covers >75% of the "
            f"{n}-row series; refusing to fit the scaler (likely leakage)"
        )
    scaler = StandardScaler()
    scaler.fit(raw[train_start:train_stop])
    return scaler


class LTSFWindowDataset(Dataset):
    """Channel-independent sliding-window dataset over ALL 7 channels.

    For channel ``c`` and each valid start ``i`` in ``range(start, stop-L-H+1)``:
    ``X = series[i:i+L, c]`` -> ``[L, 1]`` and ``y = series[i+L:i+L+H, c]`` ->
    ``[H, 1]`` (the H steps immediately after X). Items are enumerated in
    **channel-major** order: all windows of channel 0, then channel 1, ... The
    ordering is fixed and never shuffled internally (a train DataLoader may
    shuffle externally); ``n_windows_per_channel`` is the per-channel count.
    """

    def __init__(self, series_scaled: np.ndarray, start: int, stop: int, L: int, H: int):
        self.series = np.ascontiguousarray(series_scaled, dtype=np.float32)
        n = self.series.shape[0]
        assert 0 <= start, f"start must be >= 0, got {start}"
        assert stop <= n, f"stop {stop} exceeds series length {n}"
        assert stop - start >= L + H, (
            f"split [{start}:{stop}] too short for L={L} + H={H}"
        )
        self.start = start
        self.stop = stop
        self.L = L
        self.H = H
        self.n_channels = self.series.shape[1]
        # Valid window starts leave room for both the L input and the H target.
        self.starts = list(range(start, stop - L - H + 1))
        self.n_windows_per_channel = len(self.starts)

    def __len__(self) -> int:
        return self.n_windows_per_channel * self.n_channels

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # Channel-major decode: channel is the outer index, window-start inner.
        c = idx // self.n_windows_per_channel
        w = idx % self.n_windows_per_channel
        i = self.starts[w]
        L, H = self.L, self.H
        X = self.series[i:i + L, c:c + 1]  # [L, 1]
        y = self.series[i + L:i + L + H, c:c + 1]  # [H, 1], the H steps after X
        return (
            torch.from_numpy(np.ascontiguousarray(X)),
            torch.from_numpy(np.ascontiguousarray(y)),
        )
