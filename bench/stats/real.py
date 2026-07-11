"""Stage-d (RV/HAR) statistics: task-matched DM null calibration + panel-mean DM.

The real benchmark has a single historical series per asset, so significance uses
Diebold-Mariano + HLN (``bench.stats.tests``), not the synthetic paired-t. Two
task-specific helpers (spec §9.5):

* :func:`null_calibration_fpr` -- the DM false-positive rate under a **task-matched
  equal-skill null**: an AR(1)-persistent loss differential (RV errors cluster in
  volatility regimes) *and* the MA(H-1) overlap of H-step forecasts. It reuses
  ``_simulate_overlap_null`` (the KT-1 null is its ``phi=0`` special case) and must
  land in ``[0.03, 0.07]`` at ``alpha=0.05`` with ``max_lag = max(2H, 2*ceil(N^(1/3)))``
  -- the KT-1 "2H not H-1" lesson carried to real data.
* :func:`panel_mean_dm` -- DM+HLN on the **cross-asset mean** loss-differential
  series (date-aligned), the panel-level significance statistic.
"""

from __future__ import annotations

import math

import numpy as np

from bench.stats.tests import _simulate_overlap_null, diebold_mariano

__all__ = [
    "default_max_lag", "estimate_ar1_phi", "simulate_ar1_overlap_null",
    "null_calibration_fpr", "panel_mean_dm",
]


def default_max_lag(N: int, H: int) -> int:
    """Bartlett truncation ``max(2H, 2*ceil(N^(1/3)))`` (spec §9.5).

    Yields ``{20, 20, 44}`` for ``H={1,5,22}`` at ``N ~ 770`` -- enough lags for
    both the AR(1) persistence and the MA(H-1) overlap so DM is not anti-conservative.
    """
    return int(max(2 * H, 2 * math.ceil(N ** (1.0 / 3.0))))


def estimate_ar1_phi(d) -> float:
    """Lag-1 autocorrelation of a loss-differential series (Yule-Walker AR(1) phi).

    Clipped to ``[0, 0.99)``: negative or explosive estimates are not meaningful
    persistence for the null. Use it to task-match :func:`null_calibration_fpr`
    to a real DM differential.
    """
    d = np.asarray(d, dtype=float)
    d = d - d.mean()
    denom = float(d @ d)
    if denom == 0.0:
        return 0.0
    rho1 = float(d[1:] @ d[:-1]) / denom
    return float(min(max(rho1, 0.0), 0.99))


def simulate_ar1_overlap_null(
    rng: np.random.Generator, N: int, H: int, phi: float
) -> np.ndarray:
    """Equal-skill loss differential: an AR(1)(``phi``) process, H-window overlapped.

    ``d_t = mean(e[t:t+H])`` where ``e`` is a stationary AR(1). For ``phi = 0`` the
    innovations are iid and this reduces **exactly** to ``_simulate_overlap_null``
    (the KT-1 MA(H-1) null); for ``phi > 0`` it adds the volatility-regime
    persistence real RV loss differentials exhibit.
    """
    if phi == 0.0:
        return _simulate_overlap_null(rng, N, H)  # reuse the KT-1 overlap null
    m = N + H - 1
    e = np.empty(m)
    e[0] = rng.normal() / math.sqrt(1.0 - phi**2)  # stationary marginal variance
    for t in range(1, m):
        e[t] = phi * e[t - 1] + rng.normal()
    cs = np.concatenate(([0.0], np.cumsum(e)))
    idx = np.arange(N)
    return (cs[idx + H] - cs[idx]) / H  # d_t = mean(e[t:t+H])


def null_calibration_fpr(
    n_trials: int = 500,
    N: int = 770,
    H: int = 1,
    phi: float = 0.0,
    max_lag: int | None = None,
    alpha: float = 0.05,
    seed: int = 0,
) -> float:
    """Empirical one-sided DM false-positive rate under the task-matched null.

    Equal-skill differential ``d`` from :func:`simulate_ar1_overlap_null` is split
    symmetrically into ``se_a = base + d/2`` / ``se_b = base - d/2`` (so the models
    are truly equal-skill), then ``diebold_mariano`` is run. A well-calibrated
    test keeps the rejection rate near ``alpha``. ``max_lag`` defaults to
    :func:`default_max_lag`.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be positive")
    if N < 2:
        raise ValueError("N must be at least 2")
    if max_lag is None:
        max_lag = default_max_lag(N, H)
    rng = np.random.default_rng(seed)
    base = np.full(N, 10.0)
    rejections = 0
    for _ in range(n_trials):
        d = simulate_ar1_overlap_null(rng, N, H, phi)
        se_a = base + 0.5 * d
        se_b = base - 0.5 * d
        result = diebold_mariano(se_a, se_b, max_lag=max_lag)
        rejections += result["p_one_sided"] < alpha
    return rejections / n_trials


def panel_mean_dm(
    diffs, max_lag: int, *, dates=None
) -> dict:
    """Diebold-Mariano + HLN on the **cross-asset mean** loss differential (spec §9.5).

    Args:
        diffs: Per-asset loss-differential series ``d = loss_champion - loss_baseline``
            (one array per asset). ``mean_diff < 0`` => the champion is better.
        max_lag: Bartlett truncation (see :func:`default_max_lag`).
        dates: Optional per-asset date arrays (parallel to ``diffs``). When given,
            the mean is taken over the **date intersection** (assets have slightly
            different test calendars); otherwise all series must share one length
            and are averaged per origin.

    Returns:
        The ``diebold_mariano`` result for the mean-differential series vs zero
        (``se_a = mean_diff``, ``se_b = 0``), i.e. testing ``E[mean_diff] < 0``.
    """
    diffs = [np.asarray(d, dtype=float) for d in diffs]
    if not diffs:
        raise ValueError("panel_mean_dm needs at least one asset differential")

    if dates is not None:
        date_lists = [np.asarray(dt) for dt in dates]
        if len(date_lists) != len(diffs):
            raise ValueError("dates must be parallel to diffs")
        common = date_lists[0]
        for dt in date_lists[1:]:
            common = np.intersect1d(common, dt)
        if common.size < 2:
            raise ValueError("date intersection across assets is too small")
        cols = []
        for d, dt in zip(diffs, date_lists):
            pos = {v: i for i, v in enumerate(dt)}
            cols.append(np.array([d[pos[v]] for v in common]))
        mean_diff = np.mean(np.vstack(cols), axis=0)
    else:
        lengths = {d.shape[0] for d in diffs}
        if len(lengths) != 1:
            raise ValueError(
                "unequal-length differentials require `dates` for alignment"
            )
        mean_diff = np.mean(np.vstack(diffs), axis=0)

    return diebold_mariano(mean_diff, np.zeros_like(mean_diff), max_lag=max_lag)
