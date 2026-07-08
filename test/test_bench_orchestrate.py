import json
import os

from bench.orchestrate import _is_done, load_results, run_matrix


def _dlinear_cfg(run_id):
    return {
        "run_id": run_id,
        "model": "dlinear",
        "L": 336,
        "H": 96,
        "lr": 1e-2,
        "batch": 512,
        "seed": 0,
        "dataset": "etth1",
        "device": "cpu",
        "max_epochs": 1,
        "patience": 20,
    }


def test_run_matrix_runs_and_resumes(tmp_path):
    results_dir = str(tmp_path / "results")
    cfgs = [_dlinear_cfg(f"r{i}") for i in range(2)]

    out = run_matrix(cfgs, results_dir, {"cpu": 2})
    assert out["ran"] == 2 and out["ok"] == 2
    for i in range(2):
        assert os.path.exists(os.path.join(results_dir, f"r{i}.json"))
        assert os.path.exists(os.path.join(results_dir, f"r{i}.se.npy"))

    loaded = load_results(results_dir)
    assert len(loaded) == 2 and all("test_mse" in r for r in loaded)

    # resume: everything already done -> nothing re-runs
    out2 = run_matrix(cfgs, results_dir, {"cpu": 2})
    assert out2["ran"] == 0

    # a truncated result is NOT treated as done
    with open(os.path.join(results_dir, "r0.json"), "w") as f:
        f.write("{bad json")
    assert not _is_done(results_dir, cfgs[0])
