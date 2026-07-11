"""Tests for stage-d RV statistics (bench/stats/real.py, spec §9.5).

The task-matched DM null (AR(1) persistence + MA(H-1) overlap) must keep the
false-positive rate near alpha=0.05 with max_lag = max(2H, 2*ceil(N^(1/3))); and
panel_mean_dm must run the DM+HLN test on the cross-asset mean differential.
"""
import numpy as np
import pytest

from bench.stats.real import (
    default_max_lag,
    estimate_ar1_phi,
    null_calibration_fpr,
    panel_mean_dm,
    simulate_ar1_overlap_null,
)
from bench.stats.tests import _simulate_overlap_null


def test_default_max_lag_reproduces_spec_values():
    # spec §9.5: {20, 20, 44} for H={1,5,22} at N ~ 770.
    assert default_max_lag(770, 1) == 20
    assert default_max_lag(770, 5) == 20
    assert default_max_lag(770, 22) == 44


@pytest.mark.parametrize("H", [1, 5, 22])
def test_null_calibration_fpr_brackets_alpha(H):
    """The task-matched null keeps FPR in [0.03, 0.07] at every horizon with the
    default (2H, 2N^1/3) truncation -- the KT-1 '2H not H-1' lesson on real turf."""
    fpr = null_calibration_fpr(n_trials=1500, N=770, H=H, phi=0.3, seed=0)
    assert 0.03 <= fpr <= 0.07, f"H={H} FPR={fpr:.4f} outside [0.03,0.07]"


def test_undersized_max_lag_overrejects():
    # max_lag = H-1 (=0 at H=1 -> forced to a too-short lag) under-models the
    # overlap+persistence and inflates the FPR: the guard the calibration exists for.
    good = null_calibration_fpr(n_trials=1500, N=770, H=5, phi=0.4, seed=0)
    bad = null_calibration_fpr(n_trials=1500, N=770, H=5, phi=0.4, max_lag=1, seed=0)
    assert bad > good  # too-few lags -> anti-conservative


def test_phi_zero_reduces_to_overlap_null():
    a = simulate_ar1_overlap_null(np.random.default_rng(9), 300, 5, 0.0)
    b = _simulate_overlap_null(np.random.default_rng(9), 300, 5)
    assert np.array_equal(a, b)  # reuse: phi=0 IS the KT-1 overlap null


def test_ar1_overlap_null_is_persistent_when_phi_positive():
    d = simulate_ar1_overlap_null(np.random.default_rng(1), 20000, 1, 0.5)
    # H=1 => d is a pure AR(1): lag-1 autocorr ~ phi.
    assert estimate_ar1_phi(d) == pytest.approx(0.5, abs=0.05)


def test_estimate_ar1_phi_recovers_and_clips():
    rng = np.random.default_rng(5)
    n = 5000
    e = np.empty(n)
    e[0] = rng.normal()
    for t in range(1, n):
        e[t] = 0.6 * e[t - 1] + rng.normal()
    assert estimate_ar1_phi(e) == pytest.approx(0.6, abs=0.05)
    assert estimate_ar1_phi(rng.normal(size=5000)) == pytest.approx(0.0, abs=0.05)
    assert estimate_ar1_phi(np.ones(100)) == 0.0  # zero-variance -> 0


# ----------------------------- panel_mean_dm ------------------------------


def _asset_diff(mean, n=770, sd=0.05, seed=0):
    """A per-asset loss differential d = loss_champion - loss_baseline."""
    return np.random.default_rng(seed).normal(mean, sd, n)


def test_panel_mean_dm_runs_and_signs_champion_better():
    # champion better on every asset (differential < 0 on average).
    diffs = [_asset_diff(-0.02, seed=s) for s in range(4)]
    res = panel_mean_dm(diffs, max_lag=default_max_lag(770, 1))
    assert set(res) >= {"stat", "p_one_sided", "p_two_sided", "mean_diff", "se_diff"}
    assert res["mean_diff"] < 0  # champion better
    assert res["p_one_sided"] < 0.05  # significant


def test_panel_mean_dm_equal_skill_not_significant():
    diffs = [_asset_diff(0.0, seed=s) for s in range(4)]
    res = panel_mean_dm(diffs, max_lag=default_max_lag(770, 1))
    assert res["p_one_sided"] >= 0.05


def test_panel_mean_dm_date_alignment_intersects():
    # unequal-length assets with overlapping calendars -> average on intersection.
    d1 = np.array([-0.1, -0.2, -0.3, -0.4])
    d2 = np.array([-0.5, -0.6, -0.7])
    dt1 = np.array([1, 2, 3, 4])
    dt2 = np.array([2, 3, 4])  # intersection {2,3,4}
    res = panel_mean_dm([d1, d2], max_lag=1, dates=[dt1, dt2])
    # mean over intersection: [(-0.2-0.5)/2, (-0.3-0.6)/2, (-0.4-0.7)/2]
    expected = np.array([-0.35, -0.45, -0.55])
    assert res["mean_diff"] == pytest.approx(expected.mean())


def test_panel_mean_dm_unequal_without_dates_raises():
    with pytest.raises(ValueError, match="dates"):
        panel_mean_dm([np.zeros(5), np.zeros(6)], max_lag=1)


def test_panel_mean_dm_empty_raises():
    with pytest.raises(ValueError):
        panel_mean_dm([], max_lag=1)
