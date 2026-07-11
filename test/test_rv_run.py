"""Tests for the RV/HAR run unit (bench/rv_run.py, spec §9.3-§9.5).

Uses a synthetic ``AssetSeries`` with real calendar dates (so ``calendar_split`` +
train-only standardization are exercised end-to-end) -- no sha-pinned panel needed,
so these always run. The HAR path must match ``bench.models.har`` bit-for-bit; the
recurrent path must train to a finite positive QLIKE with a correctly-aligned,
test-length per-observation loss series.
"""
import numpy as np
import pandas as pd
import pytest

from bench.data.rv_panel import AssetSeries, calendar_split
from bench.models.har import har_log_roll, persistence
from bench.rv_run import run_rv


def _toy_asset(symbol=".TOY", seed=0):
    """Positive AR(1)-in-log-space RV series spanning the calendar splits."""
    dates = pd.bdate_range("2013-01-01", "2019-12-31").to_numpy(dtype="datetime64[ns]")
    n = len(dates)
    rng = np.random.default_rng(seed)
    z = np.empty(n)
    z[0] = -9.0
    for t in range(1, n):
        z[t] = 0.97 * z[t - 1] + 0.03 * (-9.0) + 0.15 * rng.standard_normal()
    rv5 = np.exp(z)
    split = calendar_split(dates)
    train = split == "train"
    return AssetSeries(
        symbol=symbol, dates=dates, rv5=rv5, z=z, split=split,
        z_mean=float(z[train].mean()), z_std=float(z[train].std(ddof=0)),
    )


def test_har_log_roll_matches_har_module_and_is_deterministic():
    a = _toy_asset()
    fc = har_log_roll(a)
    cfg = {"model": "har_log_roll", "run_id": "t", "seed": 0}
    res, per = run_rv(cfg, a)
    assert res["qlike"] == pytest.approx(fc.qlike())
    assert np.allclose(per, fc.qlike_series)
    assert per.shape == (int(a.test_mask.sum()),)
    assert res["n_test"] == per.size == len(res["test_dates"])
    assert np.isfinite(res["val_qlike"])  # scored on the VAL calendar (champion sel.)
    res2, per2 = run_rv(cfg, a)
    assert np.array_equal(per, per2) and res["qlike"] == res2["qlike"]


def test_persistence_dates_are_chronological_and_aligned():
    a = _toy_asset()
    res, per = run_rv({"model": "persistence", "run_id": "p", "seed": 0}, a)
    assert res["qlike"] == pytest.approx(persistence(a).qlike())
    assert len(res["test_dates"]) == per.size
    assert res["test_dates"] == sorted(res["test_dates"])


def test_har_val_qlike_uses_val_calendar_not_test():
    # relabeling val->test must change the val forecast horizon, not the train fit
    a = _toy_asset()
    res, _ = run_rv({"model": "har_log", "run_id": "hl", "seed": 0}, a)
    # val QLIKE is a distinct number from test QLIKE (different scoring window)
    assert np.isfinite(res["val_qlike"]) and res["val_qlike"] != res["qlike"]


def test_recurrent_gru_trains_to_finite_qlike():
    a = _toy_asset()
    cfg = {"model": "gru", "run_id": "g", "seed": 0, "hidden": 8, "lr": 0.01,
           "max_epochs": 3, "patience": 5, "segment": 256, "chrono_tmax": 512.0}
    res, per = run_rv(cfg, a)
    assert np.isfinite(res["qlike"]) and res["qlike"] > 0
    assert per.size == int(a.test_mask.sum()) == res["n_test"]
    assert np.all(np.isfinite(per))
    assert np.isfinite(res["val_qlike"]) and np.isfinite(res["rmse_log"])
    assert res["n_params"] > 0 and res["kind"] == "stateful"


def test_mechanism_mrn_reports_timescale_mass():
    a = _toy_asset()
    cfg = {"model": "mrn_geom", "run_id": "m", "seed": 0, "hidden": [8], "K": 12,
           "lr": 0.01, "max_epochs": 2, "patience": 5, "segment": 256}
    res, per = run_rv(cfg, a)
    assert np.isfinite(res["qlike"]) and per.size == int(a.test_mask.sum())
    tm = res["timescale_mass"]
    assert isinstance(tm, list) and len(tm) == 12 and all(m >= 0 for m in tm)


def test_esn_path_runs_and_scores_test():
    a = _toy_asset()
    cfg = {"model": "esn", "run_id": "e", "seed": 0, "reservoir": 32, "esn_burn": 60}
    res, per = run_rv(cfg, a)
    assert np.isfinite(res["qlike"]) and per.size == int(a.test_mask.sum())
    assert res["kind"] == "esn"


def test_main_writes_json_and_per_obs(tmp_path, monkeypatch):
    import json

    from bench.data import rv_panel
    a = _toy_asset()
    monkeypatch.setattr(rv_panel, "load_panel_frame", lambda path=None: None)
    monkeypatch.setattr(rv_panel, "load_asset", lambda df, sym: a)
    cfg = {"model": "persistence", "run_id": "main0", "seed": 0, "asset": ".TOY",
           "device": "cpu"}
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(json.dumps(cfg))
    results = tmp_path / "results"

    import sys
    from bench import rv_run
    monkeypatch.setattr(sys, "argv",
                        ["rv_run", "--config", str(cfg_path), "--results-dir", str(results)])
    rv_run.main()
    rj = json.loads((results / "main0.json").read_text())
    assert rj["run_id"] == "main0" and "qlike" in rj
    per = np.load(results / "main0.per_obs.npy")
    assert per.size == rj["n_test"]
