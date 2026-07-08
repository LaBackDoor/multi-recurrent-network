import json
import sys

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
