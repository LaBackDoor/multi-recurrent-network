import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from bench.train.metrics import mae, mse, per_origin_se


def test_mse_and_mae_basic():
    assert abs(mse(torch.zeros(4, 96), torch.ones(4, 96)) - 1.0) < 1e-6
    assert abs(mae(torch.zeros(4, 96), 2.0 * torch.ones(4, 96)) - 2.0) < 1e-6


class _FakeDS(Dataset):
    """2 channels, 3 windows each, channel-major. y encodes (channel, origin)."""

    n_windows_per_channel = 3
    n_channels = 2

    def __init__(self):
        self.items = [(c, o) for c in range(2) for o in range(3)]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        c, o = self.items[i]
        X = torch.zeros(4, 1)
        y = torch.full((5, 1), float(c * 10 + o))  # H=5
        return X, y


class _ZeroModel(nn.Module):
    def forward(self, x):
        return torch.zeros(x.shape[0], 5)


def test_per_origin_se_pools_over_channels():
    se = per_origin_se(_ZeroModel(), _FakeDS(), torch.device("cpu"))
    # channel 0 SE over origins: 0,1,4 ; channel 1: 100,121,144
    # pooled per origin: mean(0,100)=50, mean(1,121)=61, mean(4,144)=74
    assert np.allclose(se, [50.0, 61.0, 74.0])
