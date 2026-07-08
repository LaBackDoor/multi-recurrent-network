import json
import os

import numpy as np

from experiments.kt1.run import (
    compute_c1,
    compute_c2,
    evaluate_go_pivot,
    write_report,
)

SEEDS = (42, 0, 1, 2, 3)
N = 2785


def test_evaluate_go_pivot_cells():
    assert evaluate_go_pivot(True, True) == "GO"
    assert evaluate_go_pivot(True, False) == "PIVOT-INTERPRETABILITY"
    assert evaluate_go_pivot(False, True) == "TIER-M-CONTINGENCY"
    assert evaluate_go_pivot(False, False) == "PIVOT-WEAKEST"


def test_compute_c1_noninferior_and_fail():
    rng = np.random.default_rng(0)
    champ = {s: 0.30 + rng.random(N) * 0.02 for s in SEEDS}
    base = {s: 0.305 + rng.random(N) * 0.02 for s in SEEDS}  # champ slightly better
    assert compute_c1(champ, base)["passes"]
    worse = {s: 0.30 + rng.random(N) * 0.02 for s in SEEDS}
    champ_bad = {s: 0.40 + rng.random(N) * 0.02 for s in SEEDS}  # 0.10 worse
    assert not compute_c1(champ_bad, worse)["passes"]


def test_compute_c2_dual_rule():
    rng = np.random.default_rng(0)
    champ = {s: 0.30 + rng.random(N) * 0.02 for s in SEEDS}
    control = {s: 0.34 + rng.random(N) * 0.02 for s in SEEDS}  # champ better every seed
    c2 = compute_c2(champ, control)
    assert c2["passes"] and c2["n_better_sig"] == 5 and c2["n_opposite_sig"] == 0
    # equal skill -> fails
    eq_control = {s: 0.30 + rng.random(N) * 0.02 for s in SEEDS}
    assert not compute_c2(champ, eq_control)["passes"]


def _fab_final(results_dir, model, seed, mse, se, params=5000, oog=None):
    os.makedirs(results_dir, exist_ok=True)
    rid = f"kt1_{model}_final_s{seed}"
    r = {
        "run_id": rid, "model": model, "n_params": params, "test_mse": mse,
        "test_mae": mse * 0.7, "epochs_to_best": 30, "wall_clock_s": 100.0,
        "out_of_grid_frac": oog,
    }
    with open(os.path.join(results_dir, f"{rid}.json"), "w") as f:
        json.dump(r, f)
    np.save(os.path.join(results_dir, f"{rid}.se.npy"), se)


def test_write_report_smoke(tmp_path):
    rd = str(tmp_path / "results")
    rng = np.random.default_rng(0)
    for s in SEEDS:
        _fab_final(rd, "dlinear", s, 0.386, 0.386 + rng.random(N) * 0.02, params=64704)
        _fab_final(rd, "mrn_mlp_mem", s, 0.40, 0.40 + rng.random(N) * 0.02)
        _fab_final(rd, "mrkan_v1", s, 0.30, 0.30 + rng.random(N) * 0.02, oog=0.01)
    rep = write_report(rd, {"dlinear": {"params": 64704}},
                       models=["dlinear", "mrn_mlp_mem", "mrkan_v1"])
    assert "GO / PIVOT decision" in rep
    assert "C1 — non-inferiority" in rep and "C2 — superiority" in rep
    assert "Out-of-grid" in rep and "**GO**" in rep  # champ best -> GO
