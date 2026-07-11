"""Tests for the stateful TBPTT protocol (spec §5): state carries across segments,
gradients truncate at segment boundaries, eval burn-in excludes un-warmed steps,
and training reduces val loss deterministically."""

import numpy as np
import torch
import torch.nn as nn

from bench.train.stateful import (
    fit_stateful,
    make_streams,
    per_sequence_se,
    run_stateful,
)

CPU = torch.device("cpu")


class DummyEMA(nn.Module):
    """A minimal stateful model: state = leaky EMA of sum(X); pred = w * EMA.

    forward_seq keeps the segment's graph (new_state has grad); the caller detaches
    between segments. One learnable scalar w so training has something to fit."""

    def __init__(self, alpha=0.9, w0=1.0):
        super().__init__()
        self.alpha = alpha
        self.w = nn.Parameter(torch.tensor(float(w0)))

    def init_state(self, B):
        return torch.zeros(B, device=self.w.device)

    def forward_seq(self, X, state):
        step = X.sum(-1)  # [B, T]
        s = state
        outs = []
        for t in range(X.shape[1]):
            s = self.alpha * s + (1 - self.alpha) * step[:, t]
            outs.append(s)
        ema = torch.stack(outs, dim=1)  # [B, T]
        return self.w * ema, s

    def detach_state(self, s):
        return s.detach()


def _reference_ema(step, alpha):
    out = np.empty_like(step)
    s = 0.0
    for t in range(len(step)):
        s = alpha * s + (1 - alpha) * step[t]
        out[t] = s
    return out


def test_make_streams_splits_contiguously():
    X = np.arange(20).reshape(10, 2).astype("float32")
    y = np.arange(10).astype("float32")
    Xs, ys = make_streams(X, y, 2)
    assert Xs.shape == (2, 5, 2) and ys.shape == (2, 5)
    assert np.array_equal(Xs[0], X[:5]) and np.array_equal(Xs[1], X[5:])


def test_state_carries_across_segments():
    """If state is carried, running the model in small segments reproduces the EMA
    computed over the whole sequence; a per-segment reset would diverge at boundaries."""
    torch.manual_seed(0)
    m = DummyEMA(alpha=0.9)
    X = torch.randn(1, 37, 3)
    step = X[0].sum(-1).numpy()
    ref = _reference_ema(step, 0.9)  # continuous EMA
    y = torch.tensor(ref, dtype=torch.float32).unsqueeze(0)  # target == true EMA, w=1
    se = run_stateful(m, X, y, burn_in=0, segment=8, device=CPU)  # segment < len
    assert se.shape == (1, 37)
    assert se.max() < 1e-10, "state not carried across segment boundaries"


def test_detach_truncates_gradient_at_segment_boundary():
    m = DummyEMA(alpha=0.9)
    # WITH detach: grad must NOT reach the first segment's input
    x1 = torch.randn(1, 4, 2, requires_grad=True)
    x2 = torch.randn(1, 4, 2, requires_grad=True)
    _, s = m.forward_seq(x1, m.init_state(1))
    p2, _ = m.forward_seq(x2, m.detach_state(s))
    p2.sum().backward()
    assert x1.grad is None, "gradient leaked across the detached boundary"
    assert x2.grad is not None

    # WITHOUT detach: the carried state DOES propagate grad back to segment 1
    x1b = torch.randn(1, 4, 2, requires_grad=True)
    x2b = torch.randn(1, 4, 2, requires_grad=True)
    _, sb = m.forward_seq(x1b, m.init_state(1))
    p2b, _ = m.forward_seq(x2b, sb)  # no detach
    p2b.sum().backward()
    assert x1b.grad is not None, "state should carry gradient when not detached"


def test_burn_in_excludes_early_steps():
    m = DummyEMA(alpha=0.9)
    N, burn = 50, 20
    X = torch.randn(1, N, 2)
    # make the first `burn` steps have huge error, the rest exact
    _, _ = m.init_state(1), None
    y = torch.zeros(1, N)
    with torch.no_grad():
        pred_full, _ = m.forward_seq(X, m.init_state(1))
    y[:, burn:] = pred_full[:, burn:]  # rest matches -> ~0 error post burn-in
    y[:, :burn] = 999.0  # huge error in burn-in region
    se = run_stateful(m, X, y, burn_in=burn, segment=16, device=CPU)
    assert se.shape == (1, N - burn)
    assert se.max() < 1e-8, "burn-in steps must be excluded from the returned SE"


def test_per_sequence_se_shape():
    m = DummyEMA()
    X = np.random.default_rng(0).standard_normal((5, 100, 2)).astype("float32")
    y = np.zeros((5, 100), dtype="float32")
    se = per_sequence_se(m, X, y, burn_in=10, segment=32, device=CPU)
    assert se.shape == (5,)


def test_fit_reduces_val_loss_and_is_deterministic():
    rng = np.random.default_rng(1)
    Xtr = rng.standard_normal((6000, 2)).astype("float32")
    Xva = rng.standard_normal((2000, 2)).astype("float32")
    tgt_w = 3.0

    def target(X):
        ema = _reference_ema(X.sum(-1), 0.9)
        return (tgt_w * ema).astype("float32")

    ytr, yva = target(Xtr), target(Xva)

    def run():
        torch.manual_seed(0)
        m = DummyEMA(alpha=0.9, w0=1.0)
        res = fit_stateful(
            m, Xtr, ytr, Xva, yva, lr=0.05, max_epochs=40, patience=10,
            segment=128, n_streams=4, burn_in=200, device=CPU,
        )
        return res, float(m.w.item())

    r1, w1 = run()
    r2, w2 = run()
    assert r1["best_val_mse"] < 1.0, "training did not reduce val MSE"
    assert abs(w1 - tgt_w) < 0.3, f"w did not converge toward {tgt_w}: {w1}"
    assert r1["best_val_mse"] == r2["best_val_mse"] and w1 == w2, "not deterministic"
