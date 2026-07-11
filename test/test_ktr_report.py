"""Test KT-R report assembly + gate evaluation on stub run files."""

import json
import os

import numpy as np

from experiments.ktr.report import evaluate_gate_M, evaluate_gate_K, load_results, render_report


def _write(d, model, inst, seed, per_seq, val):
    rid = f"{model}_i{inst}_s{seed}"
    res = {"run_id": rid, "model": model, "instance_idx": inst, "seed": seed,
           "best_val_mse": val, "mean_enmse": float(per_seq.mean())}
    np.save(os.path.join(d, f"{rid}.per_seq.npy"), per_seq)
    with open(os.path.join(d, f"{rid}.json"), "w") as f:
        json.dump(res, f)


INSTANCES = [0, 1, 2]
FLOORS = {0: 0.235, 1: 0.245, 2: 0.240}


def _populate(d, champ_mean, base_mean, rng):
    def arr(m):
        return rng.normal(m, 0.01, 256)
    for inst in INSTANCES:
        for seed in range(3):
            _write(d, "mrn_geom", inst, seed, arr(champ_mean), val=0.1)
            _write(d, "mrn_mlp_geom", inst, seed, arr(champ_mean + 0.02), val=0.2)
            _write(d, "mrkan_geom", inst, seed, arr(champ_mean + 0.04), val=0.3)
            _write(d, "gru", inst, seed, arr(base_mean), val=0.5)
            _write(d, "lstm", inst, seed, arr(base_mean + 0.01), val=0.5)
            _write(d, "esn", inst, seed, arr(base_mean + 0.03), val=0.5)


def test_gate_M_pass_and_report(tmp_path):
    d = str(tmp_path)
    _populate(d, champ_mean=0.18, base_mean=0.30, rng=np.random.default_rng(0))
    results = load_results(d)
    per, agg, table, table_ci = evaluate_gate_M(results, INSTANCES, FLOORS)
    assert all(table_ci[(m, 0)] >= 0 for m in ("mrn_geom", "gru"))  # CI half-widths present
    assert all(p["champion"] == "mrn_geom" for p in per)
    assert all(p["competence_ok"] and p["passed"] for p in per)
    assert agg["passed"] and agg["n_won"] == 3
    assert table[("mrn_geom", 0)] < table[("gru", 0)]
    md = render_report(results, {}, INSTANCES, FLOORS)
    assert "Gate M" in md and "PASS" in md and "GO ->" in md


def test_gate_M_competence_fail_when_champion_above_floor(tmp_path):
    d = str(tmp_path)
    # champion beats baselines but sits ABOVE the window-optimal floor -> hollow win
    _populate(d, champ_mean=0.24, base_mean=0.34, rng=np.random.default_rng(1))
    results = load_results(d)
    per, agg, _, _ = evaluate_gate_M(results, INSTANCES, FLOORS)
    assert all(not p["competence_ok"] for p in per) and not agg["passed"]


def test_gate_K_evaluation(tmp_path):
    d = str(tmp_path)
    rng = np.random.default_rng(2)
    for inst in INSTANCES:
        for seed in range(3):
            _write(d, "mrkan_geom", inst, seed, rng.normal(0.20, 0.01, 256), val=0.2)
            _write(d, "mrn_mlp_geom", inst, seed, rng.normal(0.30, 0.01, 256), val=0.3)
    per, agg = evaluate_gate_K(load_results(d), INSTANCES)
    assert all(p["passed"] for p in per) and agg["passed"]
