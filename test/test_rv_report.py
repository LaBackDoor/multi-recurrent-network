"""Tests for Gate R evaluation + report assembly (experiments/rv/report.py, spec §9.5).

Gate logic is exercised on hand-built seed-aggregate dicts (deterministic per-obs
QLIKE loss series with controlled gaps) so R0/R1/R2 verdicts are checked directly;
``load_results`` is round-tripped through real ``run_rv`` outputs.
"""
import numpy as np
import pytest

from experiments.rv import report as R


def _entry(model, asset, per_obs, dates, val_qlike, std=0.0, kind="stateful", mass=None):
    per_obs = np.asarray(per_obs, float)
    return {"model": model, "asset": asset, "kind": kind, "per_obs": per_obs,
            "dates": list(dates), "qlike": float(per_obs.mean()), "qlike_std": std,
            "val_qlike": val_qlike, "rmse_log": 0.6, "n_params": 5000,
            "n_seeds": 5, "timescale_mass": mass}


def _noisy(level, n, seed):
    return np.abs(level + 0.01 * np.random.default_rng(seed).standard_normal(n))


ASSETS = [".SPX", ".DJI", ".FTSE"]
DATES = list(range(17000, 17000 + 800))  # shared calendar (int epoch days)


def _pass_agg():
    """Champion non-inferior to HAR (tiny gap < margin) and clearly beats GRU/LSTM."""
    agg = {}
    for i, a in enumerate(ASSETS):
        har = _noisy(0.20, 800, i)                       # HAR reference losses
        champ = har + 0.003                              # champion 0.003 worse (< delta=0.01)
        agg[("persistence", a)] = _entry("persistence", a, _noisy(0.26, 800, 90 + i), DATES, 0.26, kind="har")
        agg[("har_log_roll", a)] = _entry("har_log_roll", a, har, DATES, 0.20, kind="har")
        agg[("har_log", a)] = _entry("har_log", a, har + 0.02, DATES, 0.22, kind="har")
        agg[("har_ols", a)] = _entry("har_ols", a, har + 0.05, DATES, 0.25, kind="har")
        agg[("mrn_geom", a)] = _entry("mrn_geom", a, champ, DATES, 0.201,
                                      mass=[1.0] * 12)     # slightly worse val than HAR
        agg[("gru", a)] = _entry("gru", a, champ + 0.10, DATES, 0.31)   # champion clearly beats
        agg[("lstm", a)] = _entry("lstm", a, champ + 0.09, DATES, 0.30)
    # make R0 reproduce §9.8 for .SPX exactly
    agg[("har_log_roll", ".SPX")] = _entry("har_log_roll", ".SPX",
                                           _noisy(R.REF_9_8[".SPX"], 800, 5), DATES,
                                           R.REF_9_8[".SPX"], kind="har")
    agg[("mrn_geom", ".SPX")] = _entry("mrn_geom", ".SPX",
                                       _noisy(R.REF_9_8[".SPX"], 800, 5) + 0.002, DATES, 0.205,
                                       mass=[1.0] * 12)
    return agg


def test_gate_R0_pass_and_fail():
    agg = _pass_agg()
    r0 = R.evaluate_gate_R0(agg, [".SPX", ".DJI"])
    assert r0["passed"]
    # break reproduction: shift .SPX roll far from the §9.8 ref
    agg[("har_log_roll", ".SPX")] = _entry("har_log_roll", ".SPX", _noisy(0.30, 800, 5), DATES, 0.30, kind="har")
    assert not R.evaluate_gate_R0(agg, [".SPX", ".DJI"])["passed"]


def test_gate_R0_fails_when_persistence_beats_roll():
    agg = _pass_agg()
    agg[("persistence", ".DJI")] = _entry("persistence", ".DJI", _noisy(0.10, 800, 1), DATES, 0.10, kind="har")
    r0 = R.evaluate_gate_R0(agg, [".DJI"])
    assert not r0["passed"]  # roll (~0.20) no longer beats persistence (~0.10)


def test_gate_R1_noninferior_passes_within_margin():
    r1 = R.evaluate_gate_R1(_pass_agg(), ASSETS)
    assert r1["passed"]
    assert r1["n_noninferior"] >= r1["n_required"]
    assert r1["panel"]["noninferior"]


def test_gate_R1_fails_when_champion_clearly_worse():
    agg = _pass_agg()
    for a in ASSETS:  # champion now 0.05 worse than HAR (>> delta ~0.01)
        har = agg[("har_log_roll", a)]["per_obs"]
        agg[("mrn_geom", a)] = _entry("mrn_geom", a, har + 0.05, DATES, agg[("mrn_geom", a)]["val_qlike"], mass=[1.0] * 12)
    assert not R.evaluate_gate_R1(agg, ASSETS)["passed"]


def test_gate_R2_beats_both_rnns():
    r2 = R.evaluate_gate_R2(_pass_agg(), ASSETS)
    assert r2["passed"]
    for base in R.GATE_BASELINES:
        b = r2["baselines"][base]
        assert b["panel_beat"] and b["majority"] and b["no_opposite"]


def test_gate_R2_fails_when_rnn_ties_champion():
    agg = _pass_agg()
    for a in ASSETS:  # gru now equals champion -> no significant beat
        champ = agg[("mrn_geom", a)]["per_obs"]
        agg[("gru", a)] = _entry("gru", a, champ.copy(), DATES, 0.31)
    assert not R.evaluate_gate_R2(agg, ASSETS)["passed"]


def test_champion_is_lowest_val_mechanism():
    agg = _pass_agg()
    # add a better-val mechanism on .DJI -> it should become champion there
    agg[("mrkan_geom", ".DJI")] = _entry("mrkan_geom", ".DJI",
                                         agg[("mrn_geom", ".DJI")]["per_obs"], DATES, 0.15, mass=None)
    champs = R.select_champion(agg, ASSETS)
    assert champs[".DJI"][0] == "mrkan_geom"
    assert champs[".SPX"][0] == "mrn_geom"


def test_tau_ladder_spans_the_reach():
    taus = R.tau_ladder(12)
    assert len(taus) == 12
    assert taus[0] == 0.0 and taus[-1] == pytest.approx(2047.5, rel=1e-3)
    assert all(taus[i] < taus[i + 1] for i in range(1, 11))


def test_render_report_pending_and_full():
    agg = _pass_agg()
    md = R.render_report(agg, ASSETS, params={"mrn_geom": 5101, "gru": 4954})
    assert "Gate R0" in md and "Gate R1" in md and "Gate R2" in md
    assert "Champion" in md and "readout mass" in md
    # no-mechanism case -> R1/R2 pending with a launch command
    baseline_only = {k: v for k, v in agg.items() if k[0] in R.HAR_BASELINES}
    md2 = R.render_report(baseline_only, ASSETS, finals_cmd="python -m experiments.rv.run --stage finals")
    assert "PENDING" in md2 and "--stage finals" in md2


def test_load_results_roundtrips(tmp_path):
    import json

    from bench.rv_run import run_rv
    from test.test_rv_run import _toy_asset
    a = _toy_asset()
    for seed in (0, 1):
        cfg = {"model": "gru", "run_id": f"S_gru_TOY_s{seed}", "seed": seed, "hidden": 6,
               "lr": 0.01, "max_epochs": 2, "patience": 5}
        res, per = run_rv(cfg, a)
        (tmp_path / f"{cfg['run_id']}.json").write_text(json.dumps(res))
        np.save(tmp_path / f"{cfg['run_id']}.per_obs.npy", per)
    agg = R.load_results(str(tmp_path))
    assert ("gru", ".TOY") in agg
    e = agg[("gru", ".TOY")]
    assert e["n_seeds"] == 2 and e["per_obs"].size == res["n_test"]
