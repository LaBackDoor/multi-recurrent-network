import numpy as np

from bench.stats.tests import (
    _hln_factor,
    _newey_west_lrv,
    diebold_mariano,
    noninferiority,
    null_calibration_fpr,
)


def test_dm_detects_strictly_better_noisy():
    rng = np.random.default_rng(0)
    se_a = rng.random(2000) * 0.1
    # b worse on average, with noise so the differential is NON-degenerate
    # (exercises the real Newey-West variance, not the se_diff==0 inf branch).
    se_b = se_a + 0.02 + rng.normal(scale=0.01, size=2000)
    d = diebold_mariano(se_a, se_b, max_lag=20)
    assert d["mean_diff"] < 0
    assert d["se_diff"] > 0
    assert d["p_one_sided"] < 0.05


def test_dm_worse_series_not_one_sided_significant():
    rng = np.random.default_rng(0)
    se_b = rng.random(2000) * 0.1
    se_a = se_b + 0.02 + rng.normal(scale=0.01, size=2000)
    d = diebold_mariano(se_a, se_b, max_lag=20)
    assert d["mean_diff"] > 0
    assert d["p_one_sided"] >= 0.05


def test_newey_west_hand_computed():
    # d = [1,-1,1,-1]: mean 0, gamma0 = 1, gamma1 = dot(d[1:],d[:-1])/4 = -3/4.
    # max_lag=1: weight = 1 - 1/2 = 0.5 -> lrv = 1 + 2*0.5*(-0.75) = 0.25.
    d = np.array([1.0, -1.0, 1.0, -1.0])
    assert abs(_newey_west_lrv(d, 1) - 0.25) < 1e-12


def test_hln_factor_value():
    # sqrt((2785 + 1 - 192 + 96*95/2785)/2785)
    assert abs(_hln_factor(2785, 95) - 0.965684) < 1e-4


def test_noninferiority_margin_pass_and_fail():
    rng = np.random.default_rng(1)
    se_a = 0.30 + rng.random(2000) * 0.02
    se_b = 0.31 + rng.random(2000) * 0.02  # a better by ~0.01 -> non-inferior @0.02
    assert noninferiority(se_a, se_b, margin=0.02, max_lag=20)["passes"]
    se_a2 = 0.36 + rng.random(2000) * 0.02  # a worse by ~0.05 -> NOT non-inferior
    assert not noninferiority(se_a2, se_b, margin=0.02, max_lag=20)["passes"]


def test_null_calibration_fpr_brackets_alpha():
    # Overlapping-window MA(H-1) null at the KT-1 operating point; max_lag~2H
    # keeps the realized FPR near the nominal alpha=0.05 (a mis-set lag inflates
    # it to ~0.10 and this band catches it).
    fpr = null_calibration_fpr(
        n_trials=500, N=2785, H=96, max_lag=192, alpha=0.05, seed=1
    )
    assert 0.025 <= fpr <= 0.085
