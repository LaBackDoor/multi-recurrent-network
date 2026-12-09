"""KT-R models: mechanism-family adapters + gate baselines (spec §6).

Two families for the D-input, 1-output, per-step synthetic task:

* **Stateful recurrent** (init_state / forward_seq / detach_state): the MRN/MR-KAN
  cores wrapped by ``CoreStateful``; chrono-initialized GRU/LSTM (``TorchRNNStateful``);
  and the leaky ``ESN`` (driven statefully, readout fit by ridge, not Adam). These
  train under ``bench.train.stateful``.
* **Window models** (forward on a [B, L, D] window -> [B]): ``WindowLinear`` and a
  small dilated ``TCN``. They train on windowed pairs and are the structural checks
  (must land near the finite-window floor, spec §4.4).

Chrono initialization (Tallec & Ollivier 2018) is the DEFAULT for the gate GRU/LSTM:
a forget/update-gate bias spread over timescales up to ``chrono_tmax`` lets a gated
RNN represent long integration without learning it through truncated BPTT -- the
deadliest hollow-win confound (spec §8b).
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.mrn import MRN
from src.model.kan import MRKAN
from sample.timeseries import init_baseline_weights

from bench.models import count_params
from bench.models.recurrent import memory_ratios
from bench.models.mrn_mlp_mem import build_mrkan_v1, build_mrn_mlp_mem

__all__ = [
    "CoreStateful", "TorchRNNStateful", "LRUStateful", "ESN", "WindowLinear", "TCN",
    "build_ktr_mrn", "build_ktr_mrkan", "build_ktr_mrn_mlp_mem",
    "build_gru", "build_lstm", "build_lru", "build_esn", "build_window_linear", "build_tcn",
    "fit_esn",
]


# --------------------------------------------------------------------------- #
# Mechanism-family adapters (MRN / MR-KAN cores)                              #
# --------------------------------------------------------------------------- #
class CoreStateful(nn.Module):
    """Adapt an MRN/MR-KAN core (D-in, 1-out, seq-to-seq) to the stateful interface.

    The cores return ``(out[B,T,1], state)`` from ``forward(x, states=, return_state=
    True)`` and their States expose ``.detach()`` -- so one adapter serves both."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def init_state(self, batch_size: int):
        return self.core.init_state(batch_size)

    def forward_seq(self, X, state):
        out, new_state = self.core(X, states=state, return_state=True)  # [B,T,1]
        return out.squeeze(-1), new_state

    def detach_state(self, state):
        return state.detach()


def build_ktr_mrn(
    D: int, hidden: List[int], K: int, *,
    rate_schedule: str = "geometric", memory_init: str = "uniform",
    device: Optional[torch.device] = None,
) -> CoreStateful:
    """MRN core [D, *hidden, 1] with K-item banks; thesis FF init; stateful adapter."""
    device = device or torch.device("cpu")
    core = MRN(
        nn_structure=[D] + list(hidden) + [1],
        memory_structure=[K] * (len(hidden) + 1),
        memory_rates=memory_ratios(K, rate_schedule),
        memory_weight_init=memory_init,
        device=device,
    )
    init_baseline_weights(core)
    return CoreStateful(core)


def build_ktr_mrkan(
    D: int, hidden: List[int], K: int, *,
    grid_size: int = 3, rate_schedule: str = "geometric",
    device: Optional[torch.device] = None,
) -> CoreStateful:
    """MR-KAN core [D, *hidden, 1], geometric memory. Needs MRKAN(memory_rates=...)
    (Task 3 wiring)."""
    device = device or torch.device("cpu")
    core = MRKAN(
        nn_structure=[D] + list(hidden) + [1],
        memory_structure=[K] * (len(hidden) + 1),
        kan_grid_range=(-3.0, 3.0),
        kan_grid_size=grid_size,
        memory_rates=memory_ratios(K, rate_schedule),
        device=device,
    )
    return CoreStateful(core)


def _mlp_fused_compute_context(self, memory, target_layer):
    """Bank.compute_context override for MLPEdge banks: batched (fused) MLP context.

    The stock fused path stacks KAN spline weights, so it can't run MLPEdges; this
    routes multi-item MLP banks through ``fused_mlp_context`` (numerically exact,
    ~3-4x fewer kernel launches) while keeping the per-item modules as the source of
    truth. Bound per-instance so it survives .to()/state_dict/load_state_dict."""
    from bench.models.edges import fused_mlp_context
    per_item = self.memory_kans[str(target_layer)]
    if self.num_items == 0:
        return torch.zeros(memory.shape[0], self.target_layer_sizes[target_layer],
                           device=memory.device, dtype=memory.dtype)
    if self.num_items == 1:
        return per_item[0](memory[:, 0, :])
    return fused_mlp_context(per_item, memory)


def build_ktr_mrn_mlp_mem(
    D: int, hidden: List[int], K: int, *, mlp_hidden: int,
    grid_size: int = 3, rate_schedule: str = "geometric", fused_mlp: bool = True,
    device: Optional[torch.device] = None,
) -> CoreStateful:
    """Same-locus MLP-readout control on the identical geometric memory. ``fused_mlp``
    (default True) batches the K per-item MLP memory edges -- MR-KAN already runs fused,
    so this brings the control to matched scheduling (and ~3x speed)."""
    import types
    device = device or torch.device("cpu")
    core = MRKAN(
        nn_structure=[D] + list(hidden) + [1],
        memory_structure=[K] * (len(hidden) + 1),
        kan_grid_range=(-3.0, 3.0), kan_grid_size=grid_size,
        memory_rates=memory_ratios(K, rate_schedule), device=device,
    )
    from bench.models.edges import MLPEdge
    for bank in core.cell.memory_banks.values():
        for tgt_key, per_item in bank.memory_kans.items():
            out_features = bank.target_layer_sizes[int(tgt_key)]
            for i in range(len(per_item)):
                per_item[i] = MLPEdge(bank.layer_size, out_features, mlp_hidden,
                                      use_layernorm=(bank.layer_size > 1))
        bank.use_fused_context = False  # the KAN spline-stack fused path can't run MLPEdges
        if fused_mlp:
            bank.compute_context = types.MethodType(_mlp_fused_compute_context, bank)
    core.to(device)
    return CoreStateful(core)


# --------------------------------------------------------------------------- #
# Gate baselines: chrono GRU / LSTM                                           #
# --------------------------------------------------------------------------- #
def _chrono_lstm_(rnn: nn.LSTM, t_max: float) -> None:
    """LSTM chrono init: b_f = log(U(1, t_max-1)); b_i = -b_f (Tallec-Ollivier)."""
    H = rnn.hidden_size
    for name, p in rnn.named_parameters():
        if name.startswith("bias_ih"):
            with torch.no_grad():
                p.zero_()
                bf = torch.log(torch.empty(H).uniform_(1.0, t_max - 1.0))
                p[H:2 * H] = bf          # forget gate [i,f,g,o]
                p[0:H] = -bf             # input gate
        elif name.startswith("bias_hh"):
            with torch.no_grad():
                p.zero_()


def _chrono_gru_(rnn: nn.GRU, t_max: float) -> None:
    """GRU chrono init (Tallec-Ollivier, for PyTorch's convention).

    PyTorch computes ``h_t = (1 - z)*n + z*h_{t-1}`` -- the update gate z multiplies the
    OLD state, so z IS the retention gate. Long timescales therefore need z -> 1, i.e.
    ``b_z = +log(U(1, t_max-1))`` (POSITIVE): z = sigmoid(b_z) spreads retention over
    timescales up to t_max. (The Cho -log convention is for ``h_t = z*h_{t-1}+(1-z)*n``
    with z on the new state -- opposite sign; using it here initializes the GRU memoryless
    and voids the chrono confound kill.) Gate order is [r, z, n]."""
    H = rnn.hidden_size
    for name, p in rnn.named_parameters():
        if name.startswith("bias_ih"):
            with torch.no_grad():
                p.zero_()
                p[H:2 * H] = torch.log(torch.empty(H).uniform_(1.0, t_max - 1.0))
        elif name.startswith("bias_hh"):
            with torch.no_grad():
                p.zero_()


class TorchRNNStateful(nn.Module):
    """GRU/LSTM (batch_first) + linear readout, in the stateful interface."""

    def __init__(self, rnn: nn.Module, hidden: int, kind: str):
        super().__init__()
        self.rnn = rnn
        self.readout = nn.Linear(hidden, 1)
        self.kind = kind
        self.hidden = hidden
        self.num_layers = rnn.num_layers

    def init_state(self, batch_size: int):
        dev = self.readout.weight.device
        h = torch.zeros(self.num_layers, batch_size, self.hidden, device=dev)
        if self.kind == "lstm":
            return (h, torch.zeros_like(h))
        return h

    def forward_seq(self, X, state):
        out, new_state = self.rnn(X, state)          # out [B,T,H]
        return self.readout(out).squeeze(-1), new_state

    def detach_state(self, state):
        if isinstance(state, tuple):
            return tuple(s.detach() for s in state)
        return state.detach()


def build_gru(D: int, hidden: int, *, num_layers: int = 1, chrono_tmax: float = 2048.0,
              chrono: bool = True, device=None) -> TorchRNNStateful:
    rnn = nn.GRU(D, hidden, num_layers=num_layers, batch_first=True)
    if chrono:
        _chrono_gru_(rnn, chrono_tmax)
    m = TorchRNNStateful(rnn, hidden, "gru")
    return m.to(device or torch.device("cpu"))


def build_lstm(D: int, hidden: int, *, num_layers: int = 1, chrono_tmax: float = 2048.0,
               chrono: bool = True, device=None) -> TorchRNNStateful:
    rnn = nn.LSTM(D, hidden, num_layers=num_layers, batch_first=True)
    if chrono:
        _chrono_lstm_(rnn, chrono_tmax)
    m = TorchRNNStateful(rnn, hidden, "lstm")
    return m.to(device or torch.device("cpu"))


# --------------------------------------------------------------------------- #
# Same-family neighbour: Linear Recurrent Unit (learnable diagonal linear SSM) #
# --------------------------------------------------------------------------- #
class LRUStateful(nn.Module):
    """Linear Recurrent Unit (Orvieto et al. 2023): a diagonal COMPLEX linear
    recurrence ``h_t = lam * h_{t-1} + B x_t`` with ``lam = exp(-exp(nu) + i*theta)``
    (per-channel decay ``nu`` and phase ``theta``, both LEARNED), read out through a
    small GELU-MLP on ``[Re h, Im h]``. This carries the same fixed-timescale prior
    as the MRN, but LEARNS the timescales; and, being a time-invariant diagonal
    linear recurrence, it is computed with a parallel scan (here an FFT causal
    convolution of the driving input with the kernel ``lam^j``, plus a decayed
    carry-in ``lam^{t+1} h_prev``) rather than a Python timestep loop -- so it is the
    fast, learnable, same-family neighbour of the MRN. The nonlinear readout (as in
    the LRU's GLU/MLP block) is what lets a linear-recurrence model represent the
    task's product term, so the comparison is fair at near-Bayes accuracy.

    Chrono init (default) spreads the initial decay timescales log-uniformly over
    ``[1, chrono_tmax]``, matching the MRN ladder reach and the chrono-GRU/LSTM
    gates, so the comparison isolates fixed-vs-learned timescales, not the prior.
    Stateful interface (``init_state`` / ``forward_seq`` / ``detach_state``).
    """

    def __init__(self, D: int, hidden: int, *, mlp_hidden: Optional[int] = None,
                 chrono_tmax: float = 2048.0, chrono: bool = True, freeze_decay: bool = False,
                 real_decay: bool = False):
        super().__init__()
        self.hidden = hidden
        self.freeze_decay = freeze_decay
        R = mlp_hidden or hidden
        if chrono:      # tau log-spaced over [1, chrono_tmax]; nu = log(1/tau) => |lam| = exp(-1/tau)
            taus = torch.logspace(0.0, math.log10(chrono_tmax), hidden)
            nu = torch.log(1.0 / taus)
        else:           # LRU ring init: |lam| ~ U(0.9, 0.999)
            nu = torch.log(-torch.log(torch.empty(hidden).uniform_(0.9, 0.999)))
        # real_decay sets theta=0, so lam is real: the channels are pure real EMAs at the
        # ladder timescales (no oscillation). Combined with freeze_decay this is the CLEAN
        # fixed-real-multi-timescale-EMA bank (fixed input EMAs + learned nonlinear readout),
        # which isolates fixing the TIMESCALES without also fixing arbitrary complex phases.
        theta = torch.zeros(hidden) if real_decay else torch.empty(hidden).uniform_(0.0, math.pi / 10)
        if freeze_decay:
            # Frozen-lambda ablation: the decays (nu) and phases (theta) are held on the
            # chrono ladder and NOT trained, so only B and the readout learn. Same
            # architecture as the learnable LRU, one flag different -- this isolates
            # fixed-vs-learned timescales within the identical recurrence family.
            self.register_buffer("nu", nu)
            self.register_buffer("theta", theta)
        else:
            self.nu = nn.Parameter(nu)
            self.theta = nn.Parameter(theta)
        self.B_re = nn.Parameter(torch.randn(hidden, D) / math.sqrt(D))
        self.B_im = nn.Parameter(torch.randn(hidden, D) / math.sqrt(D))
        self.norm = nn.LayerNorm(2 * hidden)
        self.readout = nn.Sequential(nn.Linear(2 * hidden, R), nn.GELU(), nn.Linear(R, 1))

    def init_state(self, batch_size: int):
        return torch.zeros(batch_size, self.hidden, dtype=torch.cfloat, device=self.B_re.device)

    def forward_seq(self, X, state):
        lam = torch.exp(-torch.exp(self.nu) + 1j * self.theta)          # [H] complex, |lam| < 1
        # gamma normalization (Orvieto et al. 2023): scale the input so the state
        # variance is unit regardless of decay, without which slow channels blow up.
        gamma = torch.sqrt(torch.clamp(1.0 - torch.exp(-2.0 * torch.exp(self.nu)), min=1e-8))  # [H]
        Bc = gamma[:, None] * torch.complex(self.B_re, self.B_im)       # [H, D]
        u = torch.einsum("btd,hd->bth", X.to(Bc.dtype), Bc)            # [B, T, H] driving input
        B, T, H = u.shape
        j = torch.arange(T, device=X.device)
        kernel = lam[None, :] ** j[:, None]                            # [T, H], k_j = lam^j
        L = 1
        while L < 2 * T:                                                # linear (not circular) conv
            L *= 2
        conv = torch.fft.ifft(torch.fft.fft(u, n=L, dim=1)
                              * torch.fft.fft(kernel, n=L, dim=0)[None], dim=1)[:, :T, :]
        carry = (lam[None, :] ** (j[:, None] + 1))[None] * state[:, None, :]  # lam^{t+1} h_prev
        h = conv + carry                                               # [B, T, H] complex
        feat = self.norm(torch.cat([h.real, h.imag], dim=-1))         # [B, T, 2H]
        return self.readout(feat).squeeze(-1), h[:, -1]

    def detach_state(self, state):
        return state.detach()


def build_lru(D: int, hidden: int, *, mlp_hidden: Optional[int] = None,
              chrono_tmax: float = 2048.0, chrono: bool = True,
              freeze_decay: bool = False, real_decay: bool = False, device=None) -> LRUStateful:
    m = LRUStateful(D, hidden, mlp_hidden=mlp_hidden, chrono_tmax=chrono_tmax,
                    chrono=chrono, freeze_decay=freeze_decay, real_decay=real_decay)
    return m.to(device or torch.device("cpu"))


# --------------------------------------------------------------------------- #
# Gate baseline: Echo State Network (fixed reservoir + ridge readout)         #
# --------------------------------------------------------------------------- #
def log_spaced_leaks(reservoir: int, tau_min: float = 2.0, tau_max: float = 2048.0) -> torch.Tensor:
    """Per-unit leak rates alpha_i = 1/tau_i, tau log-spaced over [tau_min, tau_max].

    A leaky unit s <- (1-a)s + a*tanh(.) integrates over timescale ~1/a, so spreading
    the leaks log-uniformly gives a reservoir whose units span short-to-long memory --
    the honest random-features analog of the mechanism's geometric EMA ladder (and the
    fix for a uniform-leak ESN whose single timescale ~1/leak cannot reach tau_3)."""
    taus = torch.logspace(math.log10(tau_min), math.log10(tau_max), reservoir)
    return (1.0 / taus).clamp(max=1.0)


class ESN(nn.Module):
    """Leaky-integrator ESN. Reservoir is fixed random (state-matched to the mechanism);
    only the linear readout is trained -- by ridge, not Adam. ``leak`` may be a scalar or
    a per-unit vector (multi-leak reservoir): the recurrent input is scaled by the unit's
    leak, so a small leak gives a long integration timescale."""

    def __init__(self, D: int, reservoir: int, *, spectral_radius: float = 0.9,
                 leak=0.3, input_scale: float = 1.0, seed: int = 0,
                 tau_max: float = 2048.0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        W = torch.randn(reservoir, reservoir, generator=g)
        radius = torch.linalg.eigvals(W).abs().max().real
        W = W * (spectral_radius / radius)
        Win = (torch.rand(reservoir, D, generator=g) * 2 - 1) * input_scale
        if isinstance(leak, str) and leak == "multi":
            leak_vec = log_spaced_leaks(reservoir, tau_max=tau_max)   # [R]
        elif isinstance(leak, (int, float)):
            leak_vec = torch.full((reservoir,), float(leak))
        else:
            leak_vec = torch.as_tensor(leak, dtype=torch.float32).reshape(reservoir)
        self.register_buffer("W", W)
        self.register_buffer("Win", Win)
        self.register_buffer("leak_vec", leak_vec)  # [R], broadcasts over [B, R]
        self.reservoir = reservoir
        self.readout = nn.Linear(reservoir, 1)  # set by ridge in fit_esn

    def init_state(self, batch_size: int):
        return torch.zeros(batch_size, self.reservoir, device=self.W.device)

    def drive(self, X, state):
        """Return (states[B,T,R], final_state) without the readout."""
        outs = []
        s = state
        a = self.leak_vec  # [R]
        for t in range(X.shape[1]):
            pre = X[:, t] @ self.Win.t() + s @ self.W.t()
            s = (1 - a) * s + a * torch.tanh(pre)
            outs.append(s)
        return torch.stack(outs, dim=1), s

    def forward_seq(self, X, state):
        states, s = self.drive(X, state)
        return self.readout(states).squeeze(-1), s

    def detach_state(self, state):
        return state.detach()


@torch.no_grad()
def fit_esn(esn: ESN, train_X, train_y, val_X, val_y, *, burn_in: int,
            val_burn_in=None, lambdas=(1e-6, 1e-4, 1e-2, 1.0, 100.0), device) -> dict:
    """Ridge-fit the ESN readout on post-burn-in reservoir states; select lambda on val.

    ``val_burn_in`` (default = burn_in) is applied to the val sequences separately -- the
    val sequences are shorter than the test burn-in, so reusing ``burn_in`` there yields an
    empty slice (NaN loss, no lambda selected). Both burn-ins are clamped to leave >=100
    scored steps so no slice is ever empty."""
    esn.to(device)
    Xt = torch.as_tensor(train_X, dtype=torch.float32, device=device).unsqueeze(0)
    yt = torch.as_tensor(train_y, dtype=torch.float32, device=device).unsqueeze(0)
    tr_bi = min(burn_in, max(0, Xt.shape[1] - 100))
    states, _ = esn.drive(Xt, esn.init_state(1))
    S = states[0, tr_bi:]                          # [N, R]
    Y = yt[0, tr_bi:]                              # [N]
    R = esn.reservoir
    A = S.t() @ S
    b = S.t() @ Y
    Xv = torch.as_tensor(val_X, dtype=torch.float32, device=device)
    yv = torch.as_tensor(val_y, dtype=torch.float32, device=device)
    if Xv.dim() == 2:  # single val sequence -> batch of 1
        Xv, yv = Xv.unsqueeze(0), yv.unsqueeze(0)
    vbi = burn_in if val_burn_in is None else val_burn_in
    vbi = min(vbi, max(0, Xv.shape[1] - 100))      # never empty
    sv, _ = esn.drive(Xv, esn.init_state(Xv.shape[0]))  # [B, N, R], batched
    Sv = sv[:, vbi:].reshape(-1, R)                # pool post-burn-in states over streams
    Yv = yv[:, vbi:].reshape(-1)
    best = (float("inf"), None, None, None)
    eye = torch.eye(R, device=device)
    for lam in lambdas:
        w = torch.linalg.solve(A + lam * eye, b)   # [R]
        bias = (Y - S @ w).mean()
        mse = float(((Sv @ w + bias - Yv) ** 2).mean())
        if mse < best[0]:
            best = (mse, w.clone(), bias.clone(), lam)
    mse, w, bias, lam = best
    esn.readout.weight.copy_(w.unsqueeze(0))
    esn.readout.bias.copy_(bias.unsqueeze(0))
    return {"best_val_mse": mse, "lambda_selected": lam}


def build_esn(D: int, reservoir: int, *, spectral_radius: float = 0.9, leak=0.3,
              seed: int = 0, tau_max: float = 2048.0, device=None) -> ESN:
    """``leak='multi'`` gives a log-spaced multi-leak reservoir spanning [2, tau_max]
    (the fair random-features analog of the ladder); a float gives a uniform leak."""
    return ESN(D, reservoir, spectral_radius=spectral_radius, leak=leak, seed=seed,
               tau_max=tau_max).to(device or torch.device("cpu"))


# --------------------------------------------------------------------------- #
# Structural checks: window-linear + small dilated TCN (window models)        #
# --------------------------------------------------------------------------- #
class WindowLinear(nn.Module):
    """Least-squares-style linear map from the flattened [B, L, D] window to y_t."""

    def __init__(self, L: int, D: int):
        super().__init__()
        self.linear = nn.Linear(L * D, 1)

    def forward(self, X):  # X [B, L, D] -> [B]
        return self.linear(X.reshape(X.shape[0], -1)).squeeze(-1)


class _Chomp(nn.Module):
    def __init__(self, n): super().__init__(); self.n = n
    def forward(self, x): return x[:, :, : -self.n] if self.n > 0 else x


class TCN(nn.Module):
    """Small dilated causal TCN over a [B, L, D] window -> y_t at the last step."""

    def __init__(self, D: int, channels: int = 16, layers: int = 4, kernel: int = 3):
        super().__init__()
        blocks = []
        in_c = D
        for i in range(layers):
            d = 2 ** i
            pad = (kernel - 1) * d
            blocks += [
                nn.Conv1d(in_c, channels, kernel, padding=pad, dilation=d),
                _Chomp(pad), nn.ReLU(),
            ]
            in_c = channels
        self.net = nn.Sequential(*blocks)
        self.head = nn.Linear(channels, 1)

    def forward(self, X):  # X [B, L, D] -> [B]
        h = self.net(X.transpose(1, 2))          # [B, C, L]
        return self.head(h[:, :, -1]).squeeze(-1)


def build_window_linear(L: int, D: int, *, device=None) -> WindowLinear:
    return WindowLinear(L, D).to(device or torch.device("cpu"))


def build_tcn(D: int, *, channels: int = 16, layers: int = 4, kernel: int = 3,
              device=None) -> TCN:
    return TCN(D, channels=channels, layers=layers, kernel=kernel).to(
        device or torch.device("cpu"))
