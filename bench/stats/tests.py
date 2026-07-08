"""Statistical tests for benchmark loss series."""

from __future__ import annotations

import math
import operator

import numpy as np
from scipy.stats import t


def _as_1d_float(name, values) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array")
    if arr.size < 2:
        raise ValueError(f"{name} must contain at least two values")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values")
    return arr


def _checked_max_lag(max_lag) -> int:
    lag = operator.index(max_lag)
    if lag < 0:
        raise ValueError("max_lag must be non-negative")
    return lag


def _loss_differential(se_a, se_b) -> np.ndarray:
    a = _as_1d_float("se_a", se_a)
    b = _as_1d_float("se_b", se_b)
    if a.shape != b.shape:
        raise ValueError("se_a and se_b must have the same shape")
    return a - b


def _newey_west_lrv(d: np.ndarray, max_lag: int) -> float:
    n = d.size
    centered = d - float(np.mean(d))
    lrv = float(np.dot(centered, centered) / n)
    for lag in range(1, min(max_lag, n - 1) + 1):
        autocov = float(np.dot(centered[lag:], centered[:-lag]) / n)
        weight = 1.0 - (lag / (max_lag + 1.0))
        lrv += 2.0 * weight * autocov
    return max(lrv, 0.0)


def _hln_factor(n: int, max_lag: int) -> float:
    k = max_lag + 1
    scale = (n + 1 - (2 * k) + (k * (k - 1) / n)) / n
    if scale <= 0.0:
        raise ValueError("HLN correction is undefined for this N and max_lag")
    return math.sqrt(scale)


def _dm_components(se_a, se_b, max_lag):
    lag = _checked_max_lag(max_lag)
    d = _loss_differential(se_a, se_b)
    mean_diff = float(np.mean(d))
    long_run_var = _newey_west_lrv(d, lag)
    se_diff = math.sqrt(long_run_var / d.size)
    return d.size, mean_diff, se_diff, lag


def _statistic(mean_diff: float, se_diff: float, hln_factor: float) -> float:
    if se_diff == 0.0:
        if mean_diff < 0.0:
            return -math.inf
        if mean_diff > 0.0:
            return math.inf
        return 0.0
    return (mean_diff / se_diff) * hln_factor


def diebold_mariano(se_a, se_b, max_lag) -> dict:
    """Paired Diebold-Mariano test on per-origin squared-error series.

    Operates on ``d = se_a - se_b`` with a Newey-West/Bartlett long-run variance
    (lags 1..max_lag) and the Harvey-Leybourne-Newbold small-sample correction.
    Sign convention: ``mean_diff < 0`` means model A (``se_a``) is better, and
    ``p_one_sided = P(T <= stat)`` then tests H1: E[se_a] < E[se_b]. For KT-1
    pass ``se_a`` = MR-KAN, ``se_b`` = the baseline, and ``max_lag ~= 2H`` at the
    operating point (see ``null_calibration_fpr`` -- ``H-1`` over-rejects).
    """
    n, mean_diff, se_diff, lag = _dm_components(se_a, se_b, max_lag)
    stat = _statistic(mean_diff, se_diff, _hln_factor(n, lag))
    if math.isinf(stat):
        p_one_sided = 0.0 if stat < 0.0 else 1.0
        p_two_sided = 0.0
    else:
        cdf = float(t.cdf(stat, df=n - 1))
        p_one_sided = cdf
        p_two_sided = min(1.0, 2.0 * min(cdf, 1.0 - cdf))
    return {
        "stat": stat,
        "p_two_sided": p_two_sided,
        "p_one_sided": p_one_sided,
        "mean_diff": mean_diff,
        "se_diff": se_diff,
    }


def noninferiority(se_a, se_b, margin, max_lag) -> dict:
    """One-sided 95% non-inferiority test: is E[se_a] below E[se_b] + margin?

    Uses the SAME HLN-corrected HAC standard error as ``diebold_mariano`` (the
    DM stat deflates by ``_hln_factor``, i.e. its effective SE is
    ``se_diff / hln_factor``) and a Student-t critical value, so the C1 gate is
    not anti-conservative. ``passes`` iff the upper CI bound < ``margin``. Pass
    ``se_a`` = MR-KAN, ``se_b`` = DLinear.
    """
    n, mean_diff, se_diff, lag = _dm_components(se_a, se_b, max_lag)
    se_corrected = se_diff / _hln_factor(n, lag)
    ci_upper = mean_diff + float(t.ppf(0.95, df=n - 1)) * se_corrected
    return {"ci_upper": ci_upper, "passes": bool(ci_upper < margin)}


def _simulate_overlap_null(rng: np.random.Generator, N: int, H: int) -> np.ndarray:
    """Per-origin loss differential under equal skill with overlapping H-windows.

    ``d_t = mean(eps[t:t+H])`` for iid ``eps`` -> an MA(H-1) process with a
    triangular autocovariance (zero beyond lag H-1), matching stride-1 windows
    that share H-1 target steps. This is the true KT-1 null, not an AR(1).
    """
    eps = rng.normal(size=N + H - 1)
    cs = np.concatenate(([0.0], np.cumsum(eps)))
    idx = np.arange(N)
    return (cs[idx + H] - cs[idx]) / H  # d_t = mean(eps[t:t+H])


def null_calibration_fpr(
    n_trials: int = 500,
    N: int = 2785,
    H: int = 96,
    max_lag: int = 192,
    alpha: float = 0.05,
    seed: int = 0,
) -> float:
    """Empirical one-sided false-positive rate of ``diebold_mariano`` under the
    equal-skill overlapping-window (MA(H-1)) null.

    A correctly-calibrated HAC/HLN test keeps this near ``alpha``. At the KT-1
    operating point (N=2785, H=96) the Bartlett kernel needs ``max_lag ~= 2H``
    to reach nominal size on the triangular-ACF null; ``max_lag = H-1``
    under-estimates the long-run variance and over-rejects (~0.10). This guards
    the load-bearing KT-1 statistic, so its test band should bracket ``alpha``.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    if N < 2:
        raise ValueError("N must be at least 2")
    rng = np.random.default_rng(seed)
    rejections = 0
    base = np.full(N, 10.0)
    for _ in range(n_trials):
        d = _simulate_overlap_null(rng, N, H)
        se_a = base + (0.5 * d)
        se_b = base - (0.5 * d)
        result = diebold_mariano(se_a, se_b, max_lag=max_lag)
        rejections += result["p_one_sided"] < alpha
    return rejections / n_trials
