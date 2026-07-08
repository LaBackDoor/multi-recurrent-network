import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from bench.train.loop import fit


class _TinyModel(nn.Module):
    """[B, L, 1] -> [B, H] linear map, matching the harness model interface."""

    def __init__(self, L, H):
        super().__init__()
        self.lin = nn.Linear(L, H)

    def forward(self, x):
        return self.lin(x.squeeze(-1))


def _loaders(L=8, H=4, n=64):
    torch.manual_seed(0)
    X = torch.randn(n, L, 1)
    W = torch.randn(L, H)
    y = (X.squeeze(-1) @ W).unsqueeze(-1)  # linear target, learnable
    ds = TensorDataset(X, y)
    return DataLoader(ds, batch_size=16), DataLoader(ds, batch_size=16)


def test_fit_reduces_val_loss():
    tr, va = _loaders()
    m = _TinyModel(8, 4)
    crit = nn.MSELoss()
    with torch.no_grad():
        init = sum(crit(m(X), y.squeeze(-1)).item() for X, y in va) / len(va)
    res = fit(m, tr, va, lr=1e-2, max_epochs=50, patience=10, device=torch.device("cpu"))
    assert res["best_val"] < init
    assert res["state_dict"] is not None


def test_early_stopping_triggers():
    tr, va = _loaders()
    m = _TinyModel(8, 4)
    # lr=0 -> params never move -> val is constant -> early stop after `patience`
    # (keeps the real backward+step path intact, unlike freezing params).
    res = fit(
        m, tr, va, lr=0.0, max_epochs=1000, patience=3, device=torch.device("cpu")
    )
    assert res["epochs_run"] <= 5  # stops ~patience after epoch 1, not 1000
