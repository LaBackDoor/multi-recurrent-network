"""Tests for the RV launcher stage wiring (experiments/rv/run.py).

Exercises config generation + lr selection without launching subprocesses
(``run_matrix`` is monkeypatched to capture configs / write fake HPO results).
"""
import json

import numpy as np

from experiments.rv import run as RUN
from experiments.rv.config import ESN_MODEL, HAR_BASELINES, LR_GRID, MECHANISMS


def test_hpo_configs_exclude_esn_and_carry_lr():
    from experiments.rv.config import tier_S_widths
    cfgs = RUN._hpo_configs([".SPX", ".DJI"], tier_S_widths(), MECHANISMS + ["gru", ESN_MODEL])
    models = {c["model"] for c in cfgs}
    assert ESN_MODEL not in models                     # ridge readout -> no lr HPO
    assert "gru" in models and "mrn_geom" in models
    # one config per (model, lr, asset)
    assert len(cfgs) == (len(MECHANISMS) + 1) * len(LR_GRID["gru"]) * 2
    assert all("lr" in c and c["seed"] == RUN.SELECT_SEED for c in cfgs)


def test_select_lr_picks_lowest_val_qlike(tmp_path):
    def _hpo(model, lr, asset, val):
        rid = f"hpo_{model}_lr{lr}_{asset.lstrip('.')}"
        (tmp_path / f"{rid}.json").write_text(json.dumps(
            {"run_id": rid, "model": model, "asset": asset, "qlike": val,
             "val_qlike": val, "config": {"lr": lr}}))
    _hpo("gru", 0.003, ".SPX", 0.30)
    _hpo("gru", 0.01, ".SPX", 0.21)   # best
    _hpo("gru", 0.03, ".SPX", 0.25)
    sel = RUN._select_lr(str(tmp_path), ["gru"])
    assert sel["gru"] == 0.01


def test_stage_baselines_generates_cpu_har_configs(monkeypatch, tmp_path):
    captured = {}

    def fake_run_matrix(cfgs, results_dir, slots, **kw):
        captured["cfgs"] = cfgs
        captured["slots"] = slots
        return {"ok": 0}

    monkeypatch.setattr(RUN, "run_matrix", fake_run_matrix)
    RUN.stage_baselines(str(tmp_path), [".SPX", ".DJI"], slots=4)
    cfgs = captured["cfgs"]
    assert {c["model"] for c in cfgs} == set(HAR_BASELINES)
    assert all(c["device"] == "cpu" and c["seed"] == 0 for c in cfgs)
    assert captured["slots"] == {"cpu": 4}
    assert len(cfgs) == len(HAR_BASELINES) * 2   # models x assets, single seed


def test_stage_report_writes_gate_r(tmp_path):
    from bench.rv_run import run_rv
    from test.test_rv_run import _toy_asset
    a = _toy_asset()
    results = tmp_path / "results"
    results.mkdir()
    for model in ("persistence", "har_log_roll"):
        cfg = {"model": model, "run_id": f"S_{model}_TOY_s0", "seed": 0}
        res, per = run_rv(cfg, a)
        (results / f"{cfg['run_id']}.json").write_text(json.dumps(res))
        np.save(results / f"{cfg['run_id']}.per_obs.npy", per)
    report_path = tmp_path / "report.md"
    RUN.stage_report(str(tmp_path), [".TOY"], "headline", ["cuda:0"], 4, str(report_path))
    md = report_path.read_text()
    assert "Gate R0" in md and "PENDING" in md  # baselines only -> R1/R2 pending
