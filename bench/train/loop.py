"""Training loop: Adam + ReduceLROnPlateau + grad clipping + early stopping.

Mirrors the repo harness (spec §6). Keeps only the best-val checkpoint (in
memory) and restores it into ``model`` before returning.
"""

import copy
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    *,
    lr: float,
    max_epochs: int = 200,
    patience: int = 20,
    sched_patience: int = 10,
    min_delta: float = 1e-5,
    clip: float = 1.0,
    device: torch.device,
) -> dict:
    """Train with early stopping on val MSE; restore best-val weights.

    ``patience`` (early stop) and ``sched_patience`` (LR scheduler) are in epochs;
    callers scale them with batch size so a large batch's fewer updates/epoch do
    not tighten them (see experiments/kt1/config._recipe).

    Returns ``{"best_val", "epochs_to_best", "epochs_run", "state_dict"}``.
    """
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=sched_patience, min_lr=1e-6
    )
    criterion = nn.MSELoss()

    best_val = float("inf")
    best_state: Optional[dict] = None
    epochs_to_best = 0
    epochs_run = 0
    bad = 0

    for epoch in range(max_epochs):
        epochs_run = epoch + 1
        model.train()
        for X, y in train_loader:
            X = X.to(device)
            y = y.to(device).squeeze(-1)
            optimizer.zero_grad()
            loss = criterion(model(X), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()

        model.eval()
        vtot, nb = 0.0, 0
        with torch.no_grad():
            for X, y in val_loader:
                X = X.to(device)
                y = y.to(device).squeeze(-1)
                vtot += criterion(model(X), y).item()
                nb += 1
        val = vtot / max(nb, 1)
        scheduler.step(val)

        if val < best_val - min_delta:
            best_val = val
            best_state = copy.deepcopy(model.state_dict())
            epochs_to_best = epoch + 1
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    return {
        "best_val": best_val,
        "epochs_to_best": epochs_to_best,
        "epochs_run": epochs_run,
        "state_dict": best_state,
    }
