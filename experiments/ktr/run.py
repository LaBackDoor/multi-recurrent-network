"""KT-R launcher: freeze instances -> lr-HPO (select seed) -> 5-seed finals
(Gate M tier-S + Gate K tier-M) -> report. Every stage is resumable: the
orchestrator skips any config whose result JSON already exists and matches.

Throughput is launch-bound (throughput_probe 2026-07-10: MRN ms/step flat 0.8ms to
batch 1024; MR-KAN 2.6ms to ~batch 256) -> large batch for gradient quality at
~constant wall/epoch, with a few runs packed per GPU. HPO is a focused lr sweep
(the architectures are fixed: widths param-matched, K=12 geometric) rather than the
full 24-trial search -- lr is the dominant free knob for these fixed models.

Usage:
  python -m experiments.ktr.run --stage all --out experiments/ktr/_run \\
      --devices cuda:0,cuda:1 --slots 4 --mc-steps 10000000
  python -m experiments.ktr.run --stage report --out experiments/ktr/_run   # re-render only
"""

from __future__ import annotations

import argparse
import json
import math
import os
from typing import Dict, List

import numpy as np

from bench.data.synth_integrator import (
    TAU_RANGES, draw_copy_instance, draw_instance, load_instance, save_instance,
)
from bench.orchestrate import run_matrix
from experiments.ktr.config import (
    GATE_K_MODELS, GATE_M_MODELS, N_INSTANCES, PREREG_TAG, SEEDS, SELECT_SEED,
    freeze_instances, gen_configs, tier_M_widths, tier_S_widths,
)
from experiments.ktr.report import render_report

# --------------------------------------------------------------------------- #
# Finals train regime (large-batch; tuned from the convergence pilots).        #
# --------------------------------------------------------------------------- #
# Large-batch stateful TBPTT: the forward is a Python timestep loop, so ms/step is flat
# in batch and a wide batch buys gradient quality at ~constant wall.
# WARNING (supervisor ruling, 2026-07-12): this 80-epoch REGIME's apparent "Gate M pass"
# is WITHDRAWN as a differential-undertraining artifact -- at 80 epochs the chrono-GRU/LSTM
# baselines are undertrained, inflating the champion margin past the >=0.05 bar; at
# convergence (600ep, `_convA`) the margin erodes to <0.05 on 0/3 instances and Gate M
# FAILS. The surviving positive claim is SAMPLE EFFICIENCY (~4x fewer gradient updates to
# near-Bayes), NOT capability -- see experiments/RESULTS_SYNTHESIS.md (Result 2b) and the
# reach-aware learning-curve study (lcurve_run.py / lrsweep_run.py / lcurve_analysis.py).
# This REGIME is retained only for the HPO/copy/coverage stages; the convergence and
# learning-curve runners override max_epochs/patience.
# train_len 700k / n_streams 96 -> stream ~7.3k warms tau3<=1680 (~4.3x, 98.6%).
# Val is batched (48 seqs, selection-only, 3-tau burn-in); test keeps the frozen
# 256-seq / 8k-burn-in protocol.
REGIME = dict(
    segment=256,
    # 48 independent val sequences (batched -> nearly free under the launch-bound loop):
    # 8 gave only ~12 effective slow-timescale samples -> noisy selection + val/test rank
    # inversion (Fable C2). More sequences de-noise lr/early-stop/champion selection.
    n_val_seq=48, val_len=6_000, val_burn_in=3_500,
    n_test_seq=256, test_len=12_000, burn_in=8_000,   # >=256 seqs for paired-t (spec §7)
    train_len=700_000, n_streams=96,
    # 80ep/pat18 is a SCREENING budget, NOT a convergence budget: it undertrains the
    # cuDNN baselines and produced the withdrawn Gate-M "pass" (see warning above). The
    # load-bearing convergence/sample-efficiency runs use 600-3000 epochs.
    max_epochs=80, patience=18,
)
# HPO only needs to RANK lr, not converge -> short budget (KT-1 pattern). Finals use REGIME.
HPO_EPOCHS = dict(max_epochs=30, patience=10)

# Per-model-kind lr grids for the focused HPO (stateful + window; ESN is ridge, no lr).
LR_GRID = {
    "mrn_geom": [0.005, 0.01, 0.02], "mrn_mlp_geom": [0.005, 0.01, 0.02],
    "mrkan_geom": [0.005, 0.01, 0.02], "gru": [0.005, 0.01, 0.02], "lstm": [0.005, 0.01, 0.02],
    "tcn": [0.001, 0.003, 0.01], "window_linear": [0.001, 0.003, 0.01],
}
WINDOW_EXTRA = {"batch": 512}  # window models train on shuffled minibatches

# Copy control (spec §4.5): D=1, y_t = x_{t-64}. Pre-registered PREDICTION: the EMA
# mechanism (MR-KAN/MRN) LOSES to GRU -- exact delay is outside the fading-memory span.
COPY_REGIME = dict(
    segment=256, n_val_seq=8, val_len=6_000, val_burn_in=500,
    n_test_seq=64, test_len=6_000, burn_in=1_000,
    train_len=300_000, n_streams=48, max_epochs=50, patience=10, lr=0.01,
)
COPY_MODELS = ["mrkan_geom", "mrn_geom", "gru"]

# Coverage / mis-specification sweep (spec §4.2.3, non-gating): eNMSE vs
# rho = tau_max / ladder_reach (reach = 2^(K-1) ~ 2048). tau3 = 2^(exp+0.5) are
# inter-pole midpoints (>=0.4 octave off every ladder pole -> pass the off-pole guard).
# exps 9..12 -> rho ~ {0.35, 0.71, 1.41, 2.83}: two within reach, two beyond. Theory
# predicts mechanism degradation as tau3 outruns the ladder (a design that predicts
# both signs). Champion (mrn_geom) vs window-linear floor vs chrono-GRU.
COVERAGE_EXPS = [9, 10, 11, 12]
COVERAGE_MODELS = ["mrn_geom", "window_linear", "gru"]
LADDER_REACH = 2.0 ** 11  # 2^(K-1), K=12


def _coverage_regime(tau3: float) -> dict:
    """Burn-in / stream length scale with tau3 so the slow EMA warms within a stream."""
    warm = max(8_000, int(6 * tau3))
    n_streams, stream = 32, max(15_000, int(6 * tau3))
    return dict(
        segment=256, n_streams=n_streams, train_len=n_streams * stream,
        n_val_seq=6, val_len=warm + 4_000, val_burn_in=max(4_000, int(3 * tau3)),
        n_test_seq=64, test_len=warm + 8_000, burn_in=warm,
        max_epochs=40, patience=10, lr=0.01, batch=512,
    )


def _assign_devices(configs: List[dict], devices: List[str]) -> None:
    for i, c in enumerate(configs):
        c["device"] = devices[i % len(devices)]


def stage_freeze(out: str, mc_steps: int) -> List[str]:
    inst_dir = os.path.join(out, "instances")
    paths = [os.path.join(inst_dir, f"inst{i}.npz") for i in range(N_INSTANCES)]
    if all(os.path.exists(p) for p in paths):
        print(f"[freeze] {N_INSTANCES} instances already frozen")
        return paths
    print(f"[freeze] freezing {N_INSTANCES} instances at {mc_steps:,} MC steps ...")
    return freeze_instances(inst_dir, mc_steps=mc_steps)


def _hpo_configs(spec0: str, widths: Dict[str, dict], models: List[str], tier: str) -> List[dict]:
    """One config per (model, lr) on instance 0 / SELECT_SEED."""
    out = []
    for model in models:
        lrs = LR_GRID.get(model, [None])  # esn / esn_500 are ridge -> no lr to tune
        for lr in lrs:
            cfg = dict(REGIME)
            cfg.update(HPO_EPOCHS)  # short ranking budget; finals train to convergence
            cfg.update(widths.get(model, {}))
            if model in ("tcn", "window_linear"):
                cfg.update(WINDOW_EXTRA)
            if lr is not None:
                cfg["lr"] = lr
            tag = "na" if lr is None else str(lr)
            cfg.update(run_id=f"hpo_{tier}_{model}_lr{tag}", model=model,
                       instance_idx=0, seed=SELECT_SEED, spec_path=spec0, tier=tier)
            out.append(cfg)
    return out


def _select_lr(results_dir: str, models: List[str], tier: str) -> Dict[str, float]:
    """Pick the lr with the lowest val MSE per model from the HPO result JSONs."""
    best: Dict[str, tuple] = {}
    for name in os.listdir(results_dir):
        if not (name.startswith(f"hpo_{tier}_") and name.endswith(".json")):
            continue
        with open(os.path.join(results_dir, name)) as f:
            r = json.load(f)
        m, v = r["model"], r.get("best_val_mse", float("inf"))
        lr = r.get("config", {}).get("lr")
        if lr is None:
            continue
        if m not in best or v < best[m][0]:
            best[m] = (v, lr)
    return {m: lr for m, (v, lr) in best.items()}


def stage_hpo(out: str, spec0: str, devices: List[str], slots: int) -> Dict[str, Dict[str, float]]:
    results_dir = os.path.join(out, "results")
    selected = {}
    for tier, widths, models in [
        ("S", tier_S_widths(), GATE_M_MODELS),
        ("M", tier_M_widths(), GATE_K_MODELS),
    ]:
        cfgs = _hpo_configs(spec0, widths, models, tier)
        _assign_devices(cfgs, devices)
        print(f"[hpo:{tier}] {len(cfgs)} lr-trials")
        run_matrix(cfgs, results_dir, {d: slots for d in devices},
                   log_path=os.path.join(out, "orchestrate.log"),
                   runner_module="bench.ktr_run", done_key="mean_enmse")
        selected[tier] = _select_lr(results_dir, models, tier)
        print(f"[hpo:{tier}] selected lr: {selected[tier]}")
    with open(os.path.join(out, "selected_lr.json"), "w") as f:
        json.dump(selected, f, indent=2)
    return selected


def _inject_lr(widths: Dict[str, dict], sel: Dict[str, float], models: List[str]) -> Dict[str, dict]:
    w = {m: dict(widths.get(m, {})) for m in models}
    for m in models:
        if m in sel:
            w[m]["lr"] = sel[m]
        if m in ("tcn", "window_linear"):
            w[m].update(WINDOW_EXTRA)
    return w


def stage_finals(out: str, spec_paths: List[str], sel: Dict[str, Dict[str, float]],
                 devices: List[str], slots: int) -> None:
    results_dir = os.path.join(out, "results")
    wS = _inject_lr(tier_S_widths(), sel.get("S", {}), GATE_M_MODELS)
    wM = _inject_lr(tier_M_widths(), sel.get("M", {}), GATE_K_MODELS)
    cfgs = (gen_configs(spec_paths, wS, REGIME, GATE_M_MODELS, SEEDS, "S")
            + gen_configs(spec_paths, wM, REGIME, GATE_K_MODELS, SEEDS, "M"))
    _assign_devices(cfgs, devices)
    print(f"[finals] {len(cfgs)} runs "
          f"({len(GATE_M_MODELS)} tier-S + {len(GATE_K_MODELS)} tier-M) x {N_INSTANCES} inst x {len(SEEDS)} seeds")
    run_matrix(cfgs, results_dir, {d: slots for d in devices},
               log_path=os.path.join(out, "orchestrate.log"),
               runner_module="bench.ktr_run", done_key="mean_enmse")


def stage_copy(out: str, devices: List[str], slots: int) -> None:
    """Run the pre-registered copy control (mechanism predicted to lose to GRU)."""
    inst_dir = os.path.join(out, "instances")
    os.makedirs(inst_dir, exist_ok=True)
    cpath = os.path.join(inst_dir, "copy.npz")
    if not os.path.exists(cpath):
        save_instance(draw_copy_instance(PREREG_TAG, 0, lag=64, D=1), cpath)
    wS = tier_S_widths()
    cfgs = []
    for model in COPY_MODELS:
        cfg = dict(COPY_REGIME)
        cfg.update(wS.get(model, {}))
        cfg.update(run_id=f"copy_{model}", model=model, instance_idx=0, seed=0,
                   spec_path=cpath, tier="copy")
        cfgs.append(cfg)
    _assign_devices(cfgs, devices)
    print(f"[copy] {len(cfgs)} runs (D=1, lag=64): {COPY_MODELS}")
    run_matrix(cfgs, os.path.join(out, "results"), {d: slots for d in devices},
               log_path=os.path.join(out, "orchestrate.log"),
               runner_module="bench.ktr_run", done_key="mean_enmse")


def _copy_summary(results_dir: str) -> str:
    """Format the copy-control result: pre-registered as mechanism-loses-to-GRU."""
    vals = {}
    for model in COPY_MODELS:
        p = os.path.join(results_dir, f"copy_{model}.json")
        if os.path.exists(p):
            with open(p) as f:
                vals[model] = json.load(f)["mean_enmse"]
    if not vals:
        return "not run"
    parts = ", ".join(f"{m}={v:.3f}" for m, v in vals.items())
    mech = min((vals[m] for m in ("mrkan_geom", "mrn_geom") if m in vals), default=float("nan"))
    gru = vals.get("gru", float("nan"))
    # All models near the predict-the-mean ceiling => the copy task is too hard at this
    # budget to resolve the predicted dissociation either way (non-gating; disclosed).
    if min(vals.values()) > 0.8:
        verdict = ("INCONCLUSIVE (all near the eNMSE~1 ceiling / undertrained; MR-KAN does "
                   "lose to GRU but the aggregate min-mechanism ~ GRU)")
    elif mech > gru + 0.05:
        verdict = "prediction HOLDS (mechanism loses to GRU)"
    else:
        verdict = "prediction not confirmed (mechanism matches/beats GRU on copy)"
    return f"eNMSE {parts} -> {verdict}"


def stage_coverage(out: str, devices: List[str], slots: int) -> None:
    """Sweep tau3 across/beyond the ladder reach; map eNMSE vs rho (non-gating)."""
    inst_dir = os.path.join(out, "instances")
    os.makedirs(inst_dir, exist_ok=True)
    wS = tier_S_widths()
    cfgs = []
    for e in COVERAGE_EXPS:
        tau3 = 2.0 ** (e + 0.5)
        cpath = os.path.join(inst_dir, f"cov_e{e}.npz")
        if not os.path.exists(cpath):
            ranges = (TAU_RANGES[0], TAU_RANGES[1], (tau3 * 2 ** -0.02, tau3 * 2 ** 0.02))
            spec = draw_instance(PREREG_TAG, 100 + e, ranges=ranges, estimate=True, mc_steps=2_000_000)
            save_instance(spec, cpath)
        reg = _coverage_regime(tau3)
        for model in COVERAGE_MODELS:
            cfg = dict(reg)
            cfg.update(wS.get(model, {}))
            cfg.update(run_id=f"cov_e{e}_{model}", model=model, instance_idx=100 + e,
                       seed=0, spec_path=cpath, tier="cov")
            cfgs.append(cfg)
    _assign_devices(cfgs, devices)
    print(f"[coverage] {len(cfgs)} runs: rho={[round(2**(e+0.5)/LADDER_REACH,2) for e in COVERAGE_EXPS]}")
    run_matrix(cfgs, os.path.join(out, "results"), {d: slots for d in devices},
               log_path=os.path.join(out, "orchestrate.log"),
               runner_module="bench.ktr_run", done_key="mean_enmse")


def _coverage_summary(results_dir: str) -> str:
    """Format the coverage curve: per-rho eNMSE for each model."""
    rows = []
    for e in COVERAGE_EXPS:
        rho = 2.0 ** (e + 0.5) / LADDER_REACH
        cells = []
        for model in COVERAGE_MODELS:
            p = os.path.join(results_dir, f"cov_e{e}_{model}.json")
            if os.path.exists(p):
                with open(p) as f:
                    cells.append(f"{model}={json.load(f)['mean_enmse']:.3f}")
        if cells:
            rows.append(f"rho={rho:.2f} (tau3={2**(e+0.5):.0f}): " + ", ".join(cells))
    return "not run" if not rows else "; ".join(rows)


def _load_tier(results_dir: str, tier: str):
    """Load {run_id -> (res, per_seq)} for one tier (report expects this shape)."""
    out = {}
    if not os.path.isdir(results_dir):
        return out
    for name in os.listdir(results_dir):
        if not (name.startswith(f"{tier}_") and name.endswith(".json")):
            continue
        rid = name[:-5]
        with open(os.path.join(results_dir, name)) as f:
            res = json.load(f)
        per = np.load(os.path.join(results_dir, f"{rid}.per_seq.npy"))
        out[rid] = (res, per)
    return out


def stage_report(out: str, spec_paths: List[str]) -> str:
    results_dir = os.path.join(out, "results")
    floors, floors_lin = {}, {}
    for i, p in enumerate(spec_paths):
        spec = load_instance(p)
        floors[i] = spec.floor_window_optimal
        floors_lin[i] = spec.floor_window_linear
    tierS = _load_tier(results_dir, "S")
    tierM = _load_tier(results_dir, "M")
    md = render_report(tierS, tierM, list(range(N_INSTANCES)), floors, floors_lin=floors_lin,
                       copy_control=_copy_summary(results_dir),
                       coverage=_coverage_summary(results_dir))
    path = os.path.join(out, "report.md")
    with open(path, "w") as f:
        f.write(md)
    print(f"[report] wrote {path} ({len(tierS)} tier-S + {len(tierM)} tier-M results)")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the KT-R experiment matrix.")
    ap.add_argument("--out", default="experiments/ktr/_run")
    ap.add_argument("--stage", default="all",
                    choices=["all", "freeze", "hpo", "finals", "copy", "coverage", "report"])
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument("--slots", type=int, default=4, help="concurrent runs per device")
    ap.add_argument("--mc-steps", type=int, default=10_000_000)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    devices = args.devices.split(",")

    spec_paths = stage_freeze(args.out, args.mc_steps)
    if args.stage in ("all", "hpo", "finals"):
        sel_path = os.path.join(args.out, "selected_lr.json")
        if args.stage in ("all", "hpo"):
            sel = stage_hpo(args.out, spec_paths[0], devices, args.slots)
        else:
            with open(sel_path) as f:
                sel = json.load(f)
        if args.stage in ("all", "finals"):
            stage_finals(args.out, spec_paths, sel, devices, args.slots)
    if args.stage in ("all", "copy"):
        stage_copy(args.out, devices, args.slots)
    if args.stage in ("all", "coverage"):
        stage_coverage(args.out, devices, args.slots)
    if args.stage in ("all", "report"):
        stage_report(args.out, spec_paths)


if __name__ == "__main__":
    main()
