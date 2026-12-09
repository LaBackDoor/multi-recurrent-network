"""KT-R white-box multi-timescale-integrator generator (spec §4).

A deterministic synthetic task whose target is a *nonseparable* function of K'=3
unit-variance EMAs of random linear mixes of a white D-dim input, at hash-seeded
**off-ladder** timescales. The slowest timescale sits in the gap between the
affordable window (L~625) and the K=12 geometric ladder's reach (~2048), so the
target depends on beyond-window information the mechanism can reach but a window
model cannot -- the parameter-scaling asymmetry KT-R probes.

Everything is a pure function of ``(commit_sha, instance_idx)`` (SHA-256 seed), so
instances reproduce bit-identically across processes. The Bayes floor and the two
finite-window floors are frozen from a long Monte-Carlo per instance; models never
see these constants at train time. Metric is eNMSE = (MSE - sigma^2)/(Var(y) - sigma^2).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from scipy.signal import fftconvolve, lfilter

__all__ = [
    "InstanceSpec",
    "ladder_pole_timescales",
    "draw_instance",
    "draw_instance_osc",
    "draw_copy_instance",
    "generate_sequence",
    "estimate_constants",
    "eNMSE",
    "save_instance",
    "load_instance",
]

# Task defaults (spec §4).
D_DEFAULT = 8
K_TRUTH = 3
K_LADDER = 12  # mechanism ladder size; sets the off-ladder poles
L_DEFAULT = 625  # affordable window at tier-S, D=8
TAU_RANGES = ((2.0, 16.0), (32.0, 256.0), (1250.0, 1680.0))
OFF_POLE_OCT = 0.3  # min octave distance from any ladder pole (spec §4.2)
MIN_RATIO = 4.0  # min ratio between consecutive truth timescales
# Max alpha^(2L) for every truth EMA EXCEPT the slowest: their tails must decay
# within the window L so the window-optimal floor is the true Bayes finite-window
# predictor E[f|window], not a loose upper bound (spec §4.4; Fable review Q2). Shared
# by the tau-draw rejection and the estimate_constants guard so they cannot disagree.
WINDOW_TAIL_TOL = 1e-3

# Second family (resonator): the slow latent's oscillation period, drawn log-uniform.
# A few oscillations fit under the tau3~[1250,1680] decay envelope, and the decay reaches
# beyond L so the oscillation phase carries beyond-window information.
OSC_PERIOD_RANGE = (300.0, 700.0)


def _resonator_ir(rho: float, omega: float, n_taps: int) -> np.ndarray:
    """Impulse response of the 2-pole resonator 1/(1 - 2*rho*cos(w) z^-1 + rho^2 z^-2).

    h[k] = rho^k * sin((k+1) w) / sin(w), k=0..n_taps-1 (poles at rho*exp(+-i w)). Used
    both to define the length-L window-truncated feature and to compute the unit-variance
    normaliser (sqrt(sum h[k]^2) for a white unit-variance driver).
    """
    k = np.arange(n_taps, dtype=np.float64)
    return (rho**k) * np.sin((k + 1.0) * omega) / math.sin(omega)


def ladder_pole_timescales(K: int = K_LADDER) -> List[float]:
    """Timescales of the geometric ladder items r_i = 2^-i, i=1..K-1.

    An EMA with update ratio r has retention (1-r) and timescale
    tau = -1/ln(1-r). Item i=0 (r=1) is instantaneous (no memory), so it is not a
    pole. Returns e.g. {1.44, 3.48, 7.49, ..., 1023.5, 2047.5} for K=12.
    """
    poles = []
    for i in range(1, K):
        r = 2.0 ** (-i)
        poles.append(-1.0 / math.log(1.0 - r))
    return poles


def _seed(commit_sha: str, instance_idx: int) -> int:
    h = hashlib.sha256(f"{commit_sha}:{instance_idx}".encode()).hexdigest()
    return int(h, 16) % (2**32)


def _min_octave_to_pole(tau: float, poles: List[float]) -> float:
    return min(abs(math.log2(tau) - math.log2(p)) for p in poles)


def _draw_taus(
    rng: np.random.Generator,
    ranges: Tuple[Tuple[float, float], ...],
    poles: List[float],
    off_pole_oct: float,
    min_ratio: float,
    max_tries: int = 100000,
    window_L: Optional[int] = None,
) -> List[float]:
    """Log-uniform draw per range, resampled until (a) consecutive ratios >= min_ratio,
    (b) every tau is >= off_pole_oct octaves from the nearest ladder pole, and (c) if
    window_L is set, every tau EXCEPT the slowest decays within the window
    (alpha^(2L) < WINDOW_TAIL_TOL) so the window-optimal floor stays the true Bayes
    finite-window predictor. Clause (c) mirrors the estimate_constants guard exactly
    (same alpha = exp(-1/tau) arithmetic), so an accepted draw always clears the assert.
    Without it a fresh-seed draw can land tau in the invalid tail of a range and crash
    estimate_constants -- which is precisely what killed the coverage stage."""
    for _ in range(max_tries):
        taus = [float(np.exp(rng.uniform(math.log(lo), math.log(hi)))) for lo, hi in ranges]
        if any(taus[j + 1] / taus[j] < min_ratio for j in range(len(taus) - 1)):
            continue
        if any(_min_octave_to_pole(t, poles) < off_pole_oct for t in taus):
            continue
        if window_L is not None and any(
            math.exp(-1.0 / taus[j]) ** (2 * window_L) >= WINDOW_TAIL_TOL
            for j in range(len(taus) - 1)
        ):
            continue
        return taus
    raise RuntimeError("could not satisfy tau constraints; widen the ranges")


@dataclass
class InstanceSpec:
    """A frozen KT-R task instance. All fields are deterministic in (sha, idx)."""

    commit_sha: str
    instance_idx: int
    D: int
    taus: List[float]
    alphas: List[float]
    norms: List[float]  # unit-variance scale sqrt((1-a)/(1+a)) per truth EMA
    mix: np.ndarray  # [K_truth, D] unit-row random projection
    L: int
    kind: str = "integrator"  # or "copy"
    lag: int = 0  # copy task only
    # Second task family (review round 3): the SLOW beyond-window latent u3 is a damped
    # oscillation (2-pole complex resonator) instead of a 1-pole EMA, so the truth lives
    # OUTSIDE the mechanism's fixed EMA feature basis. u1,u2 stay window-resolved EMAs so
    # the analytic window floor factorises exactly as in the EMA family. Default "ema"
    # preserves the original generator bit-for-bit.
    slow_kernel: str = "ema"  # or "resonator"
    res_rho: float = float("nan")  # resonator pole radius = exp(-1/tau3)
    res_omega: float = float("nan")  # resonator angular frequency = 2*pi/period
    res_norm: float = float("nan")  # unit-variance scale for the resonator output
    # Filled by estimate_constants():
    var_f: float = float("nan")
    sigma: float = float("nan")
    var_y: float = float("nan")
    floor_window_optimal: float = float("nan")
    floor_window_linear: float = float("nan")
    mc: dict = field(default_factory=dict)  # MC diagnostics / CIs

    def bayes_nmse(self) -> float:
        return self.sigma**2 / self.var_y


def _emas(X: np.ndarray, spec: InstanceSpec) -> np.ndarray:
    """Full-history unit-variance latents u_j: returns [n, K_truth].

    All EMAs, except that in the "resonator" family the slow latent (last index) is a
    2-pole damped oscillation of its white driver instead of a 1-pole EMA.
    """
    n = X.shape[0]
    U = np.empty((n, len(spec.taus)), dtype=np.float64)
    slow_idx = len(spec.taus) - 1
    for j, (a, norm) in enumerate(zip(spec.alphas, spec.norms)):
        s = X @ spec.mix[j]  # [n], unit-variance white driver
        if spec.slow_kernel == "resonator" and j == slow_idx:
            u_raw = lfilter(
                [1.0], [1.0, -2.0 * spec.res_rho * math.cos(spec.res_omega), spec.res_rho**2], s
            )
            U[:, j] = u_raw / spec.res_norm
        else:
            u_raw = lfilter([1.0 - a], [1.0, -a], s)
            U[:, j] = u_raw / norm
    return U


def _target_f(U: np.ndarray) -> np.ndarray:
    """Noiseless target f(u) = u1*u3 + tanh(2*u2)  (nonseparable; spec §4.1)."""
    return U[:, 0] * U[:, 2] + np.tanh(2.0 * U[:, 1])


def draw_instance(
    commit_sha: str,
    instance_idx: int,
    *,
    D: int = D_DEFAULT,
    ranges: Tuple[Tuple[float, float], ...] = TAU_RANGES,
    K_ladder: int = K_LADDER,
    L: int = L_DEFAULT,
    estimate: bool = True,
    mc_steps: int = 10_000_000,
) -> InstanceSpec:
    """Draw a deterministic integrator instance; optionally freeze its constants."""
    rng = np.random.default_rng(_seed(commit_sha, instance_idx))
    poles = ladder_pole_timescales(K_ladder)
    taus = _draw_taus(rng, ranges, poles, OFF_POLE_OCT, MIN_RATIO, window_L=L)
    alphas = [math.exp(-1.0 / t) for t in taus]
    norms = [math.sqrt((1.0 - a) / (1.0 + a)) for a in alphas]
    mix = rng.standard_normal((K_TRUTH, D))
    mix /= np.linalg.norm(mix, axis=1, keepdims=True)  # unit rows -> unit drivers
    spec = InstanceSpec(
        commit_sha=commit_sha, instance_idx=instance_idx, D=D,
        taus=taus, alphas=alphas, norms=norms, mix=mix, L=L,
    )
    if estimate:
        estimate_constants(spec, mc_steps=mc_steps, seed=_seed(commit_sha, 10_000 + instance_idx))
    return spec


def draw_instance_osc(
    commit_sha: str,
    instance_idx: int,
    *,
    D: int = D_DEFAULT,
    ranges: Tuple[Tuple[float, float], ...] = TAU_RANGES,
    period_range: Tuple[float, float] = OSC_PERIOD_RANGE,
    K_ladder: int = K_LADDER,
    L: int = L_DEFAULT,
    estimate: bool = True,
    mc_steps: int = 10_000_000,
) -> InstanceSpec:
    """Second task family: the slow latent u3 is a damped OSCILLATION, not an EMA.

    Identical to ``draw_instance`` for u1,u2 (window-resolved EMAs) and the target form
    ``f = u1*u3 + tanh(2 u2)``; the only change is that u3 is a 2-pole resonator (poles at
    ``rho*exp(+-i*omega)``, ``rho = exp(-1/tau3)`` with tau3 beyond the window, ``omega =
    2*pi/period``). The truth therefore lies outside the mechanism's fixed EMA feature
    basis, testing whether the update-efficiency advantage is a property of the bias or of
    the EMA-shaped generator. The window floor factorises exactly as in the EMA family
    because u1,u2 are window-resolved and the driver is white.
    """
    rng = np.random.default_rng(_seed(commit_sha, instance_idx))
    poles = ladder_pole_timescales(K_ladder)
    taus = _draw_taus(rng, ranges, poles, OFF_POLE_OCT, MIN_RATIO, window_L=L)
    alphas = [math.exp(-1.0 / t) for t in taus]
    norms = [math.sqrt((1.0 - a) / (1.0 + a)) for a in alphas]
    mix = rng.standard_normal((K_TRUTH, D))
    mix /= np.linalg.norm(mix, axis=1, keepdims=True)
    period = float(np.exp(rng.uniform(math.log(period_range[0]), math.log(period_range[1]))))
    res_rho = alphas[-1]  # decay of the slowest drawn timescale (tau3), beyond the window
    res_omega = 2.0 * math.pi / period
    res_norm = math.sqrt(float(np.sum(_resonator_ir(res_rho, res_omega, 40000) ** 2)))
    spec = InstanceSpec(
        commit_sha=commit_sha, instance_idx=instance_idx, D=D,
        taus=taus, alphas=alphas, norms=norms, mix=mix, L=L,
        slow_kernel="resonator", res_rho=res_rho, res_omega=res_omega, res_norm=res_norm,
    )
    if estimate:
        estimate_constants(spec, mc_steps=mc_steps, seed=_seed(commit_sha, 20_000 + instance_idx))
    return spec


def draw_copy_instance(
    commit_sha: str, instance_idx: int, *, lag: int = 64, D: int = 1
) -> InstanceSpec:
    """Copy control (spec §4.5): D=1, y_t = x_{t-lag}, deterministic. eNMSE = MSE/Var(y).

    Pre-registered as a predicted LOSS for MR-KAN vs GRU (copy is a non-fading-memory
    functional, outside the EMA bank's span)."""
    spec = InstanceSpec(
        commit_sha=commit_sha, instance_idx=instance_idx, D=D,
        taus=[], alphas=[], norms=[], mix=np.zeros((0, D)), L=0,
        kind="copy", lag=lag,
    )
    spec.sigma = 0.0
    spec.var_f = 1.0  # Var(x_{t-lag}) = 1
    spec.var_y = 1.0
    spec.floor_window_optimal = 0.0  # a window model with L>=lag copies exactly
    spec.floor_window_linear = 0.0
    return spec


def generate_sequence(
    spec: InstanceSpec, n_steps: int, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (X:[n_steps, D], y:[n_steps]) for this instance and seed."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n_steps, spec.D))
    if spec.kind == "copy":
        y = np.zeros(n_steps, dtype=np.float64)
        y[spec.lag:] = X[:-spec.lag, 0] if spec.lag > 0 else X[:, 0]
        return X.astype(np.float64), y
    U = _emas(X, spec)
    f = _target_f(U)
    y = f + spec.sigma * rng.standard_normal(n_steps)
    return X.astype(np.float64), y


def _truncated_emas(X: np.ndarray, spec: InstanceSpec) -> np.ndarray:
    """Length-L window-truncated unit-variance EMAs (best realizable window features).

    For an EMA u_raw_t = (1-a) sum_{k>=0} a^k s_{t-k}, the length-L truncation is
    u_raw_t - a^L * u_raw_{t-L}. This is what a window model of x_{t-L+1:t} can form.
    """
    n = X.shape[0]
    U = np.empty((n, len(spec.taus)), dtype=np.float64)
    L = spec.L
    slow_idx = len(spec.taus) - 1
    for j, (a, norm) in enumerate(zip(spec.alphas, spec.norms)):
        s = X @ spec.mix[j]
        if spec.slow_kernel == "resonator" and j == slow_idx:
            # Best length-L window feature for the resonator = its impulse response
            # truncated to L taps, convolved with the (white) driver. For white input
            # the truncated and beyond-window parts are uncorrelated, so this is the
            # Bayes window predictor of u3, exactly as u_raw - a^L u_{raw,t-L} is for an EMA.
            h = _resonator_ir(spec.res_rho, spec.res_omega, L)
            trunc = fftconvolve(s, h)[:n]
            U[:, j] = trunc / spec.res_norm
        else:
            u_raw = lfilter([1.0 - a], [1.0, -a], s)
            trunc = u_raw.copy()
            trunc[L:] = u_raw[L:] - (a**L) * u_raw[:-L]
            U[:, j] = trunc / norm
    return U


def estimate_constants(
    spec: InstanceSpec,
    *,
    mc_steps: int = 10_000_000,
    burn: int = 8192,
    seed: int = 0,
) -> InstanceSpec:
    """Freeze Var(f), sigma (Bayes-NMSE=0.10), Var(y), and the two finite-window floors.

    - Bayes-NMSE = sigma^2/Var(y) = 0.10  =>  sigma^2 = Var(f)/9.
    - Window-OPTIMAL floor: eNMSE of the best realizable window predictor
      yhat = uhat1*uhat3 + tanh(2*uhat2) using length-L truncated EMAs.
    - Window-LINEAR floor: eNMSE of the best linear predictor of f from the
      flattened D*L window (captures 0% of the odd cross-term u1*u3).
    Both floors = Var(f - yhat)/Var(f) (noise cancels; spec §4.4).
    """
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((int(mc_steps) + burn, spec.D))
    U = _emas(X, spec)[burn:]
    Uhat = _truncated_emas(X, spec)[burn:]
    f = _target_f(U)
    var_f = float(np.var(f))
    spec.var_f = var_f
    spec.sigma = math.sqrt(var_f / 9.0)
    spec.var_y = var_f + spec.sigma**2

    # Window-optimal floor (truncated EMAs through the true f). This equals the true
    # E[f|window] eNMSE only because tau_1, tau_2 << L, so uhat1~u1, uhat2~u2 exactly
    # and the sole unpredictable term is u1*tail3. Guard it: if a TAU_RANGES edit made
    # the fast/mid tails non-negligible, yhat_opt would silently become a loose upper
    # bound instead of the Bayes finite-window predictor (Fable review Q2).
    assert (spec.alphas[0] ** (2 * spec.L) < WINDOW_TAIL_TOL
            and spec.alphas[1] ** (2 * spec.L) < WINDOW_TAIL_TOL), (
        "tau_1/tau_2 tails non-negligible vs L: window-optimal floor is a loose upper "
        "bound, not E[f|window]; shrink tau_1/tau_2 or raise L"
    )
    yhat_opt = Uhat[:, 0] * Uhat[:, 2] + np.tanh(2.0 * Uhat[:, 1])
    spec.floor_window_optimal = float(np.var(f - yhat_opt) / var_f)

    # Window-linear floor: the best linear predictor of f from the length-L window
    # equals a regression on the truncated EMAs -- for jointly-Gaussian x,
    # Cov(x_tau, u1*u3) = 0 exactly (odd Gaussian moment), so the cross-term is
    # linearly unpredictable; and by Stein Cov(x_tau, tanh(2 u2)) is proportional to
    # the truncated-u2 EMA weights, so tanh projects only onto uhat2. Reuse the big
    # MC so the slow-EMA covariance converges (a short sample gives ~0 effective
    # slow samples -> spurious low floor); 3 features + mc_steps rows -> no overfit.
    Phi = np.hstack([Uhat, np.ones((Uhat.shape[0], 1))])
    w, *_ = np.linalg.lstsq(Phi, f, rcond=None)
    spec.floor_window_linear = float(np.var(f - Phi @ w) / var_f)

    # Block-jackknife SE for the floors (the competence bar = floor_opt - 0.04 rides
    # on floor_opt, so its MC error must be << the 0.04 margin -- freeze at 1e7).
    spec.mc = {
        "mc_steps": int(mc_steps),
        "var_u": [float(np.var(U[:, j])) for j in range(U.shape[1])],  # ~1.0 check
        "bayes_nmse": spec.bayes_nmse(),
        "floor_opt_se": _block_se(f - yhat_opt, var_f),
        "floor_lin_se": _block_se(f - (Phi @ w), var_f),
    }
    return spec


def _block_se(resid: np.ndarray, var_f: float, n_blocks: int = 20) -> float:
    """SE of the Var(resid)/var_f floor statistic via block jackknife."""
    vals = [np.var(b) / var_f for b in np.array_split(resid, n_blocks)]
    return float(np.std(vals) / math.sqrt(n_blocks))


def eNMSE(mse, spec: InstanceSpec):
    """Excess normalized MSE: (MSE - sigma^2)/(Var(y) - sigma^2). 0=Bayes, 1=mean.
    Scalar or array `mse`."""
    return (np.asarray(mse) - spec.sigma**2) / (spec.var_y - spec.sigma**2)


def save_instance(spec: InstanceSpec, path: str) -> None:
    """Freeze an instance (constants + geometry) to a .npz so workers share it exactly."""
    np.savez(
        path, commit_sha=spec.commit_sha, instance_idx=spec.instance_idx, D=spec.D,
        taus=spec.taus, alphas=spec.alphas, norms=spec.norms, mix=spec.mix, L=spec.L,
        kind=spec.kind, lag=spec.lag, var_f=spec.var_f, sigma=spec.sigma, var_y=spec.var_y,
        floor_window_optimal=spec.floor_window_optimal,
        floor_window_linear=spec.floor_window_linear,
        slow_kernel=spec.slow_kernel, res_rho=spec.res_rho, res_omega=spec.res_omega,
        res_norm=spec.res_norm,
        mc=np.array(spec.mc, dtype=object),
    )


def load_instance(path: str) -> InstanceSpec:
    d = np.load(path, allow_pickle=True)
    spec = InstanceSpec(
        commit_sha=str(d["commit_sha"]), instance_idx=int(d["instance_idx"]), D=int(d["D"]),
        taus=list(d["taus"]), alphas=list(d["alphas"]), norms=list(d["norms"]),
        mix=d["mix"], L=int(d["L"]), kind=str(d["kind"]), lag=int(d["lag"]),
        slow_kernel=str(d["slow_kernel"]) if "slow_kernel" in d else "ema",
        res_rho=float(d["res_rho"]) if "res_rho" in d else float("nan"),
        res_omega=float(d["res_omega"]) if "res_omega" in d else float("nan"),
        res_norm=float(d["res_norm"]) if "res_norm" in d else float("nan"),
    )
    spec.var_f = float(d["var_f"]); spec.sigma = float(d["sigma"]); spec.var_y = float(d["var_y"])
    spec.floor_window_optimal = float(d["floor_window_optimal"])
    spec.floor_window_linear = float(d["floor_window_linear"])
    spec.mc = d["mc"].item() if "mc" in d else {}
    return spec
