"""Tests for channel-independent LTSF windowing + train-only scaler.

Leakage-critical (spec sec 4.3-4.4):
  * StandardScaler is fit on the train slice ONLY, then applied to the full
    series -- val/test are transformed with train mu/sigma.
  * The dataset iterates ALL 7 channels x all valid starts in CHANNEL-MAJOR
    order (channel outer, window-start inner) with no internal shuffling;
    per-origin metrics downstream rely on this exact layout.
  * Each window's H target sits immediately after its L input and stays fully
    inside the split (no spill past ``stop``).
"""
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from bench.data.ltsf import load_ett_frame, fit_scaler, LTSFWindowDataset
from bench.data.splits import informer_ett_borders

CSV = "data/ett/ETTh1.csv"


def test_scaler_train_only_no_leakage():
    raw = load_ett_frame(CSV)
    assert raw.shape == (17420, 7)
    sc = fit_scaler(raw, 0, 8640)
    # train stats differ from a full-series fit (proves train-only)
    full = StandardScaler().fit(raw)
    assert not np.allclose(sc.mean_, full.mean_)


def test_load_ett_frame_is_float32_and_drops_date():
    raw = load_ett_frame(CSV)
    assert raw.dtype == np.float32
    assert raw.shape == (17420, 7)  # date column dropped -> 7 variates


def test_window_shapes_and_target_offset():
    raw = load_ett_frame(CSV)
    sc = fit_scaler(raw, 0, 8640)
    s = sc.transform(raw).astype("float32")
    (tr_s, tr_e, _), _, _ = informer_ett_borders(17420, 336, 96, "h")
    ds = LTSFWindowDataset(s, tr_s, tr_e, 336, 96)
    X, y = ds[0]
    assert X.shape == (336, 1) and y.shape == (96, 1)
    assert X.dtype == torch.float32 and y.dtype == torch.float32
    # y is the H steps immediately after X, channel 0
    assert torch.allclose(y[:, 0], torch.tensor(s[336:336 + 96, 0]))
    assert torch.allclose(X[:, 0], torch.tensor(s[0:336, 0]))
    assert ds.n_windows_per_channel == 8640 - 336 - 96 + 1
    assert len(ds) == ds.n_windows_per_channel * 7


def test_scaler_transforms_use_train_stats_for_val_test():
    raw = load_ett_frame(CSV)
    sc = fit_scaler(raw, 0, 8640)
    # scaler stats equal the train-slice stats ...
    assert np.allclose(sc.mean_, raw[0:8640].mean(axis=0), atol=1e-3)
    # ... and are NOT the val/test-local stats (would-be leakage)
    val_local_mean = raw[8640 - 336:8640 + 2880].mean(axis=0)
    assert not np.allclose(sc.mean_, val_local_mean)


def test_channel_major_ordering():
    raw = load_ett_frame(CSV)
    sc = fit_scaler(raw, 0, 8640)
    s = sc.transform(raw).astype("float32")
    ds = LTSFWindowDataset(s, 0, 8640, 336, 96)
    npc = ds.n_windows_per_channel
    # first item of channel 1 is at dataset index npc (channel outer, start inner)
    X, y = ds[npc]
    assert torch.allclose(X[:, 0], torch.tensor(s[0:336, 1]))
    assert torch.allclose(y[:, 0], torch.tensor(s[336:336 + 96, 1]))
    # the very last item is channel 6, last window start
    Xl, _ = ds[len(ds) - 1]
    last_start = 8640 - 336 - 96
    assert torch.allclose(Xl[:, 0], torch.tensor(s[last_start:last_start + 336, 6]))


def test_last_window_target_stays_within_split():
    raw = load_ett_frame(CSV)
    sc = fit_scaler(raw, 0, 8640)
    s = sc.transform(raw).astype("float32")
    start, stop, L, H = 0, 8640, 336, 96
    ds = LTSFWindowDataset(s, start, stop, L, H)
    npc = ds.n_windows_per_channel
    # last window of channel 0 -> its target is the final H rows of the split
    X, y = ds[npc - 1]
    last_start = stop - L - H  # 8208
    assert torch.allclose(X[:, 0], torch.tensor(s[last_start:last_start + L, 0]))
    assert torch.allclose(y[:, 0], torch.tensor(s[stop - H:stop, 0]))  # no spill past stop


def test_val_split_windows_only_touch_val_region():
    raw = load_ett_frame(CSV)
    sc = fit_scaler(raw, 0, 8640)
    s = sc.transform(raw).astype("float32")
    (_, _, _), (va_s, va_e, va_ft), _ = informer_ett_borders(17420, 336, 96, "h")
    ds = LTSFWindowDataset(s, va_s, va_e, 336, 96)
    # first val window's target begins exactly at the first val target index
    X, y = ds[0]
    assert torch.allclose(X[:, 0], torch.tensor(s[va_s:va_s + 336, 0]))
    assert torch.allclose(y[:, 0], torch.tensor(s[va_ft:va_ft + 96, 0]))
    assert ds.n_windows_per_channel == (va_e - va_s) - 336 - 96 + 1
