import json
import sys

import pytest
import torch

from bench.runner import main, run_one


def _fast_cfg():
    # DLinear + 1 epoch + big batch -> a few seconds, exercises the full plumbing.
    return {
        "run_id": "t0",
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


def test_run_one_returns_result_and_se():
    result, se = run_one(_fast_cfg())
    assert isinstance(result["test_mse"], float) and result["test_mse"] > 0
    assert result["n_params"] == 64704  # DLinear(336,96) canonical
    assert se.shape[0] == 2785  # ETTh1 test windows per channel


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="torch.compile is exercised on the GPU inductor backend",
)
def test_run_one_compiles_the_recurrent_cell():
    """The opt-in compile flag drives the whole runner (build -> compile cell ->
    train -> eval) to a finite result. Equivalence to eager is held by
    test_{mrn,mrkan}_fused.py::test_compiled_*; here we guard the runner wiring."""
    cfg = {
        "run_id": "compile0", "model": "mrn", "L": 336, "H": 96,
        "hidden": [4], "K": 4, "lr": 1e-2, "batch": 512, "seed": 0,
        "dataset": "etth1", "device": "cuda:0", "max_epochs": 1, "patience": 20,
        "rate_schedule": "geometric", "memory_init": "xavier", "compile": True,
    }
    result, se = run_one(cfg)
    assert isinstance(result["test_mse"], float) and result["test_mse"] > 0
    assert se.shape[0] == 2785


def test_cli_writes_result_atomically(tmp_path, monkeypatch):
    cfg = _fast_cfg()
    cfg["run_id"] = "cli0"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    rdir = tmp_path / "results"
    monkeypatch.setattr(
        sys, "argv", ["bench.runner", "--config", str(cfg_path), "--results-dir", str(rdir)]
    )
    main()
    assert (rdir / "cli0.json").exists()
    assert not (rdir / "cli0.json.tmp").exists()
    r = json.loads((rdir / "cli0.json").read_text())
    assert r["run_id"] == "cli0"
    assert (rdir / "cli0.se.npy").exists()
