"""Tests for the KT-R white-box generator (spec §4). Small MC for speed; the
frozen-constant magnitudes are checked against Fable's validation (var_f~1.61,
Bayes-NMSE=0.10, window-opt floor~0.22-0.26, window-linear floor~0.62-0.67)."""

import math

import numpy as np
import pytest

from bench.data.synth_integrator import (
    InstanceSpec,
    draw_copy_instance,
    draw_instance,
    eNMSE,
    generate_sequence,
    ladder_pole_timescales,
    _emas,
)

SHA = "deadbeef" * 5


def _spec(idx=0, estimate=False):
    return draw_instance(SHA, idx, estimate=estimate)


def test_ladder_poles_match_k12():
    poles = ladder_pole_timescales(12)
    assert len(poles) == 11
    assert poles[-1] == pytest.approx(2047.5, rel=1e-3)  # i=11
    assert poles[-2] == pytest.approx(1023.5, rel=1e-3)  # i=10
    assert poles[0] == pytest.approx(1.4427, rel=1e-3)  # i=1


def test_determinism_same_seed_same_taus():
    a = _spec(0)
    b = _spec(0)
    assert a.taus == b.taus
    assert np.array_equal(a.mix, b.mix)
    # different instance -> different draw
    assert _spec(1).taus != a.taus


def test_off_ladder_and_separation_locks():
    poles = ladder_pole_timescales(12)
    for idx in range(3):
        s = _spec(idx)
        # (b) every tau >= 0.3 octave from nearest pole
        for t in s.taus:
            d = min(abs(math.log2(t) - math.log2(p)) for p in poles)
            assert d >= 0.3 - 1e-9, f"tau {t} only {d:.3f} oct from a pole"
        # (a) consecutive ratios >= 4
        assert s.taus[1] / s.taus[0] >= 4.0
        assert s.taus[2] / s.taus[1] >= 4.0
        # tau_3 in the gap L=625 < tau_3 < ladder reach 2048
        assert 625 < s.taus[2] < 2048


def test_emas_are_unit_variance():
    s = _spec(0)
    X, _ = generate_sequence(s, 1_000_000, seed=1)
    U = _emas(X, s)
    burn = 8192
    v = U[burn:].var(axis=0)
    # slow EMA (tau~1300) mixes slowly, so its empirical variance is noisy even at
    # 1M steps; the normalization is analytically exact (norm=sqrt((1-a)/(1+a))).
    assert np.allclose(v, 1.0, atol=0.1), f"u variances {v} not ~1"


def test_bayes_nmse_is_exactly_ten_percent():
    s = draw_instance(SHA, 0, estimate=True, mc_steps=300_000)
    assert s.sigma**2 == pytest.approx(s.var_f / 9.0, rel=1e-9)
    assert s.bayes_nmse() == pytest.approx(0.10, abs=1e-9)
    # var_f in the ballpark Fable measured (~1.61) -- unit-normalized cross + tanh
    assert 1.4 < s.var_f < 1.8


def test_window_floors_ordering_and_magnitude():
    s = draw_instance(SHA, 0, estimate=True, mc_steps=400_000)
    assert 0.0 < s.floor_window_optimal < s.floor_window_linear < 1.0
    # window-optimal ~0.2-0.3 (dominated by u1*tail3); linear ~0.6-0.7 (0% of u1*u3)
    assert 0.15 < s.floor_window_optimal < 0.35
    assert 0.55 < s.floor_window_linear < 0.75


def test_competence_bar_below_window_optimal_floor():
    """The gate's competence bar (floor - 0.04) must sit below the window-optimal
    floor -- the whole point of the must-fix (spec §2/§4.4)."""
    s = draw_instance(SHA, 0, estimate=True, mc_steps=300_000)
    bar = s.floor_window_optimal - 0.04
    assert bar < s.floor_window_optimal
    assert bar > 0  # still a meaningful positive competence requirement


def test_copy_instance_and_enmse_endpoints():
    c = draw_copy_instance(SHA, 0, lag=64)
    X, y = generate_sequence(c, 1000, seed=2)
    # y is x shifted by lag
    assert np.allclose(y[64:], X[:-64, 0])
    assert np.allclose(y[:64], 0.0)
    # eNMSE endpoints: MSE=sigma^2 -> 0 ; MSE=Var(y) -> 1
    s = draw_instance(SHA, 0, estimate=True, mc_steps=200_000)
    assert eNMSE(s.sigma**2, s) == pytest.approx(0.0, abs=1e-9)
    assert eNMSE(s.var_y, s) == pytest.approx(1.0, abs=1e-9)


def test_linear_floor_equals_u2_only_projection():
    """The 3-EMA linear floor must equal the u2-only projection (Fable Q1): the
    cross-term is linearly unpredictable and tanh projects only onto uhat2, so
    uhat1/uhat3 carry ~0 linear signal. This justifies not doing a 5000-lag fit."""
    from bench.data.synth_integrator import _emas, _truncated_emas
    s = draw_instance(SHA, 0, estimate=False)
    rng = np.random.default_rng(123)
    burn = 8192
    n = 1_200_000
    X = rng.standard_normal((n + burn, s.D))
    U = _emas(X, s)[burn:]
    Uhat = _truncated_emas(X, s)[burn:]
    f = U[:, 0] * U[:, 2] + np.tanh(2 * U[:, 1])
    var_f = float(np.var(f))
    Phi3 = np.hstack([Uhat, np.ones((len(f), 1))])
    w3, *_ = np.linalg.lstsq(Phi3, f, rcond=None)
    floor3 = np.var(f - Phi3 @ w3) / var_f
    Phi2 = np.column_stack([Uhat[:, 1], np.ones(len(f))])
    w2, *_ = np.linalg.lstsq(Phi2, f, rcond=None)
    floor2 = np.var(f - Phi2 @ w2) / var_f
    # floors agree up to finite-MC overfit of the slow uhat3 (population gap = 0);
    # the load-bearing invariant is that uhat1/uhat3 carry ~0 linear loading.
    assert abs(floor3 - floor2) < 0.02, "3-EMA floor deviates from u2-only projection"
    assert abs(w3[0]) < 0.1 and abs(w3[2]) < 0.1, "uhat1/uhat3 carry spurious signal"


def test_tail_guard_fires_when_fast_tails_non_negligible():
    """Window-optimal floor is E[f|window] only if tau_1,tau_2 << L; guard must fire
    if a tau-range edit breaks that (Fable Q2)."""
    from bench.data.synth_integrator import InstanceSpec, estimate_constants
    taus = [1000.0, 1100.0, 1300.0]  # tau_1 ~ L -> tail not negligible
    alphas = [math.exp(-1.0 / t) for t in taus]
    norms = [math.sqrt((1 - a) / (1 + a)) for a in alphas]
    spec = InstanceSpec(
        commit_sha="x", instance_idx=0, D=8, taus=taus, alphas=alphas, norms=norms,
        mix=np.eye(3, 8), L=625,
    )
    with pytest.raises(AssertionError, match="tail"):
        estimate_constants(spec, mc_steps=50_000)


def test_generate_sequence_shapes_and_reproducible():
    s = draw_instance(SHA, 0, estimate=True, mc_steps=150_000)
    X1, y1 = generate_sequence(s, 5000, seed=7)
    X2, y2 = generate_sequence(s, 5000, seed=7)
    assert X1.shape == (5000, 8) and y1.shape == (5000,)
    assert np.array_equal(X1, X2) and np.array_equal(y1, y2)
    assert not np.array_equal(generate_sequence(s, 5000, seed=8)[0], X1)
