"""Tests for the KT-R gate statistics (spec §2, §7): paired test, Holm, and each
condition of Gate M/K including the competence hollow-win guard."""

import numpy as np
from scipy import stats

from bench.stats.synth import (
    aggregate_gate,
    gate_K_instance,
    gate_M_instance,
    holm,
    paired_test,
)


def _arr(mean, n=256, sd=0.01, seed=0):
    return np.random.default_rng(seed).normal(mean, sd, n)


def test_paired_test_matches_scipy():
    a, b = _arr(0.3, seed=1), _arr(0.2, seed=2)
    r = paired_test(a, b)
    t, p = stats.ttest_rel(a, b)
    assert r["t"] == float(t) and r["p"] == float(p)
    assert abs(r["mean_diff"] - (a - b).mean()) < 1e-12


def test_holm_step_down():
    assert holm([0.01, 0.04, 0.03], alpha=0.05) == [True, False, False]
    assert holm([0.001, 0.002], alpha=0.05) == [True, True]
    assert holm([0.5, 0.6], alpha=0.05) == [False, False]


def _baselines(mean, seed0=10):
    return {
        "gru": _arr(mean, seed=seed0),
        "lstm": _arr(mean, seed=seed0 + 1),
        "esn": _arr(mean, seed=seed0 + 2),
    }


def test_gate_M_passes_when_champion_beats_all_and_clears_floor():
    champ = _arr(0.18, seed=0)
    res = gate_M_instance(champ, _baselines(0.30), floor_window_optimal=0.235)
    assert res["passed"] and res["competence_ok"] and not res["any_opposite"]
    assert all(v["beats"] for v in res["per_baseline"].values())


def test_gate_M_competence_guard_blocks_hollow_win():
    """The must-fix: a champion that beats the baselines but does NOT clear the
    window-optimal floor (0.24 vs floor 0.235 -> bar 0.195) must FAIL."""
    champ = _arr(0.24, seed=0)
    res = gate_M_instance(champ, _baselines(0.34), floor_window_optimal=0.235)
    assert not res["competence_ok"] and not res["passed"]


def test_gate_M_margin_guard():
    champ = _arr(0.27, seed=0)  # beats by only 0.03 < 0.05 margin
    res = gate_M_instance(champ, _baselines(0.30), floor_window_optimal=0.40)
    assert res["competence_ok"]  # clears floor
    assert not any(v["margin_ok"] for v in res["per_baseline"].values())
    assert not res["passed"]


def test_gate_M_detects_significant_opposite():
    champ = _arr(0.30, seed=0)
    res = gate_M_instance(champ, _baselines(0.18), floor_window_optimal=0.40)
    assert res["any_opposite"] and not res["passed"]


def test_gate_K_instance():
    win = gate_K_instance(_arr(0.20, seed=0), _arr(0.30, seed=1))
    assert win["passed"] and not win["opposite"]
    flat = gate_K_instance(_arr(0.28, seed=0), _arr(0.30, seed=1))  # gap 0.02 < margin
    assert not flat["passed"]


def test_aggregate_gate_two_of_three_and_no_opposite():
    won = {"passed": True, "any_opposite": False}
    lost = {"passed": False, "any_opposite": False}
    opp = {"passed": False, "any_opposite": True}
    assert aggregate_gate([won, won, lost])["passed"]  # 2/3, no opposite
    assert not aggregate_gate([won, lost, lost])["passed"]  # 1/3
    assert not aggregate_gate([won, won, opp])["passed"]  # opposite anywhere
