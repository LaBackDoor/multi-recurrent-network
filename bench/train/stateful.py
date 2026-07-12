"""Stateful carried-state TBPTT training + eval for KT-R (spec §5).

The current LTSF harness resets state per window, so no model carries history past
the window -- under it the KT-R beyond-window premise is void by construction. This
module trains on one long sequence (split into parallel streams for batching), with
``state.detach()`` between fixed-length segments (truncated BPTT), and evaluates
statefully with a burn-in so un-warmed early states don't bias the metric. The SAME
segment / burn-in / carry rule is used for every recurrent model (asymmetric carry
would be its own hollow-win confound).

A "stateful model" is any object exposing:
    init_state(batch_size) -> state
    forward_seq(X: [B, T, D], state) -> (pred: [B, T], new_state)
    detach_state(state) -> state
Adapters wrap MRN / MR-KAN / GRU / LSTM to this interface (see bench.models).
"""

from __future__ import annotations

import copy
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


def make_streams(
    X: np.ndarray, y: np.ndarray, n_streams: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Split a long sequence into ``n_streams`` contiguous streams for batched TBPTT.

    Each stream carries its own state across the epoch; splitting contiguously (not
    interleaved) keeps each stream's temporal structure intact. The remainder is
    dropped. Returns (Xs: [S, T', D], ys: [S, T']).
    """
    n = X.shape[0]
    seg = n // n_streams
    if seg < 2:
        raise ValueError(f"sequence too short ({n}) for {n_streams} streams")
    Xs = np.stack([X[i * seg : (i + 1) * seg] for i in range(n_streams)])
    ys = np.stack([y[i * seg : (i + 1) * seg] for i in range(n_streams)])
    return Xs, ys


@torch.no_grad()
def run_stateful(
    model,
    X: torch.Tensor,
    y: torch.Tensor,
    *,
    burn_in: int,
    segment: int,
    device: torch.device,
) -> np.ndarray:
    """Carry state across a batch of sequences; return per-step SE AFTER burn_in.

    X: [B, N, D], y: [B, N]. Returns [B, N - burn_in] squared errors (the first
    ``burn_in`` steps are excluded -- their state is not yet warmed).
    """
    model.eval()
    B, N, _ = X.shape
    state = model.init_state(B)
    se_parts = []
    idx = 0
    while idx < N:
        j = min(idx + segment, N)
        pred, state = model.forward_seq(X[:, idx:j].to(device), state)
        se = (pred - y[:, idx:j].to(device)) ** 2  # [B, seg]
        # keep only steps at/after burn_in
        start = max(0, burn_in - idx)
        if start < (j - idx):
            se_parts.append(se[:, start:].cpu())
        state = model.detach_state(state)
        idx = j
    return torch.cat(se_parts, dim=1).numpy()  # [B, N - burn_in]


def per_sequence_se(
    model, X: np.ndarray, y: np.ndarray, *, burn_in: int, segment: int, device
) -> np.ndarray:
    """Mean SE per independent sequence (the paired-statistics unit). Returns [B]."""
    Xt = torch.as_tensor(X, dtype=torch.float32)
    yt = torch.as_tensor(y, dtype=torch.float32)
    return run_stateful(model, Xt, yt, burn_in=burn_in, segment=segment, device=device).mean(axis=1)


def _eval_mse(model, X, y, *, burn_in, segment, device) -> float:
    return float(run_stateful(model, X, y, burn_in=burn_in, segment=segment, device=device).mean())


def fit_stateful(
    model,
    train_X: np.ndarray,
    train_y: np.ndarray,
    val_X: np.ndarray,
    val_y: np.ndarray,
    *,
    lr: float,
    max_epochs: int = 100,
    patience: int = 15,
    sched_patience: int = 8,
    segment: int = 256,
    n_streams: int = 8,
    burn_in: int = 2048,
    val_burn_in: Optional[int] = None,
    clip: float = 1.0,
    min_delta: float = 1e-6,
    device: torch.device,
) -> dict:
    """Truncated-BPTT training on one long sequence; early-stop on stateful val MSE.

    Training loss is over the whole stream (transient included, seen consistently
    every epoch); the *validation* metric is post-burn-in (spec §5). Early stopping
    uses val MSE, not eNMSE -- models never see the frozen eNMSE constants at train
    time (spec §4.1), and MSE is monotone in eNMSE so selection is identical.
    Returns {"best_val_mse", "epochs_to_best", "epochs_run", "state_dict"}.
    """
    model.to(device)
    Xs_np, ys_np = make_streams(train_X, train_y, n_streams)
    Xs = torch.as_tensor(Xs_np, dtype=torch.float32, device=device)
    ys = torch.as_tensor(ys_np, dtype=torch.float32, device=device)
    val_Xt = torch.as_tensor(val_X, dtype=torch.float32)
    val_yt = torch.as_tensor(val_y, dtype=torch.float32)
    if val_Xt.dim() == 2:  # single val sequence -> add batch dim
        val_Xt, val_yt = val_Xt.unsqueeze(0), val_yt.unsqueeze(0)

    vbi = burn_in if val_burn_in is None else val_burn_in
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=sched_patience, min_lr=1e-6
    )
    T = Xs.shape[1]
    best_val, best_state, epochs_to_best, epochs_run, bad = float("inf"), None, 0, 0, 0
    val_hist: list = []   # per-epoch stateful val MSE (learning curve)
    lr_hist: list = []    # per-epoch lr after scheduler.step (schedule-anneal audit)

    for epoch in range(max_epochs):
        epochs_run = epoch + 1
        model.train()
        state = model.init_state(n_streams)
        idx = 0
        while idx < T:
            j = min(idx + segment, T)
            state = model.detach_state(state)  # truncate BPTT at the segment boundary
            optimizer.zero_grad()
            pred, state = model.forward_seq(Xs[:, idx:j], state)
            loss = torch.mean((pred - ys[:, idx:j]) ** 2)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            optimizer.step()
            idx = j

        val_mse = _eval_mse(model, val_Xt, val_yt, burn_in=vbi, segment=segment, device=device)
        scheduler.step(val_mse)
        val_hist.append(val_mse)
        lr_hist.append(float(optimizer.param_groups[0]["lr"]))
        if val_mse < best_val - min_delta:
            best_val, epochs_to_best, bad = val_mse, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return {
        "best_val_mse": best_val,
        "epochs_to_best": epochs_to_best,
        "epochs_run": epochs_run,
        "state_dict": best_state,
        "val_mse_history": val_hist,
        "lr_history": lr_hist,
    }
