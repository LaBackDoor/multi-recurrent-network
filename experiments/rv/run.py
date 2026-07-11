"""RV/HAR launcher: baselines (HAR, CPU, deterministic) -> finals (recurrent, GPU,
lr-HPO then 5-seed) -> report (Gate R). Every stage is resumable: the orchestrator
skips any config whose result JSON already exists and matches (``done_key="qlike"``).

Usage:
  # deterministic CPU baselines on the headline four (validates the QLIKE pipeline)
  python -m experiments.rv.run --stage baselines --devices cpu --slots 8

  # recurrent finals on the GPUs (mechanism family + chrono GRU/LSTM + ESN)
  python -m experiments.rv.run --stage finals --devices cuda:0,cuda:1 --slots 4

  python -m experiments.rv.run --stage report        # re-render Gate R only

Throughput is Python-timestep-bound (recurrent RV finals are tiny models on ~3.8k
train points); pack several runs per GPU. HAR baselines are closed-form OLS -> CPU.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Dict, List

from bench.orchestrate import run_matrix
from experiments.rv.config import (
    ESN_MODEL, GATE_BASELINES, HAR_BASELINES, LR_GRID, MECHANISMS, RECURRENT_MODELS,
    SEEDS, SELECT_SEED, full_panel_assets, gen_configs, headline_assets, param_report,
    tier_S_widths,
)
from experiments.rv.report import load_results, render_report

RUNNER = "bench.rv_run"
DONE_KEY = "qlike"

# Recurrent training regime (small-data RV, n_streams=1 fixed inside run_rv). Finals
# converge fully; HPO uses a short ranking budget (KT-1 pattern).
REGIME = dict(segment=256, max_epochs=150, patience=20, burn_in=250, roll_window=1008)
HPO_REGIME = dict(segment=256, max_epochs=60, patience=12, burn_in=250)
DEFAULT_LR = 0.01  # fallback if HPO selects no lr for a model (mid LR_GRID)
REPORT_PATH = "experiments/rv/report.md"
ADMISSION = "experiments/rv/admission.json"


def _assign_devices(configs: List[dict], devices: List[str]) -> None:
    for i, c in enumerate(configs):
        c["device"] = devices[i % len(devices)]


def _resolve_assets(which: str) -> List[str]:
    return full_panel_assets() if which == "full" else headline_assets()


# --------------------------------------------------------------------------- #
# Stage: HAR baselines (deterministic, CPU)                                    #
# --------------------------------------------------------------------------- #
def stage_baselines(out: str, assets: List[str], slots: int) -> None:
    results_dir = os.path.join(out, "results")
    cfgs = gen_configs(assets, {}, {"roll_window": REGIME["roll_window"]},
                       HAR_BASELINES, [0], "S")
    for c in cfgs:
        c["device"] = "cpu"
    print(f"[baselines] {len(cfgs)} HAR runs on CPU ({len(HAR_BASELINES)} models x {len(assets)} assets)")
    run_matrix(cfgs, results_dir, {"cpu": slots},
               log_path=os.path.join(out, "orchestrate.log"),
               runner_module=RUNNER, done_key=DONE_KEY)


# --------------------------------------------------------------------------- #
# Stage: recurrent finals (lr-HPO on headline val, then 5-seed finals)         #
# --------------------------------------------------------------------------- #
def _hpo_configs(assets: List[str], widths: Dict[str, dict], models: List[str]) -> List[dict]:
    out = []
    for model in models:
        if model == ESN_MODEL:      # ridge readout: no lr to tune
            continue
        for lr in LR_GRID[model]:
            cfg = dict(HPO_REGIME)
            cfg.update(widths.get(model, {}))
            for asset in assets:
                c = dict(cfg)
                c.update(run_id=f"hpo_{model}_lr{lr}_{asset.lstrip('.')}", model=model,
                         asset=asset, seed=SELECT_SEED, lr=lr, tier="hpo")
                out.append(c)
    return out


def _select_lr(results_dir: str, models: List[str]) -> Dict[str, float]:
    """Per model, the lr with the lowest mean **val** QLIKE across the HPO assets."""
    acc: Dict[tuple, list] = {}
    if not os.path.isdir(results_dir):
        return {}
    for name in os.listdir(results_dir):
        if not (name.startswith("hpo_") and name.endswith(".json")):
            continue
        with open(os.path.join(results_dir, name)) as f:
            r = json.load(f)
        lr = r.get("config", {}).get("lr")
        if lr is None:
            continue
        acc.setdefault((r["model"], lr), []).append(r.get("val_qlike", float("inf")))
    best: Dict[str, tuple] = {}
    for (m, lr), vals in acc.items():
        mv = float(sum(vals) / len(vals))
        if m not in best or mv < best[m][0]:
            best[m] = (mv, lr)
    return {m: lr for m, (mv, lr) in best.items()}


def _inject_lr(widths: Dict[str, dict], sel: Dict[str, float]) -> Dict[str, dict]:
    """Attach the HPO-selected lr to each recurrent model; any model without a
    selected lr (e.g. all its HPO trials failed) falls back to ``DEFAULT_LR`` so
    ``run_rv`` always has the required ``cfg['lr']`` (ESN is ridge -> no lr)."""
    w = {m: dict(cfg) for m, cfg in widths.items()}
    for m in MECHANISMS + GATE_BASELINES:
        if m in w:
            w[m]["lr"] = sel.get(m, DEFAULT_LR)
    return w


def stage_finals(out: str, assets: List[str], devices: List[str], slots: int) -> None:
    results_dir = os.path.join(out, "results")
    widths = tier_S_widths()
    slot_map = {d: slots for d in devices}

    hpo_assets = headline_assets()
    hcfgs = _hpo_configs(hpo_assets, widths, MECHANISMS + GATE_BASELINES)
    _assign_devices(hcfgs, devices)
    print(f"[finals:hpo] {len(hcfgs)} lr-trials on the headline four val")
    run_matrix(hcfgs, results_dir, slot_map, log_path=os.path.join(out, "orchestrate.log"),
               runner_module=RUNNER, done_key=DONE_KEY)
    sel = _select_lr(results_dir, MECHANISMS + GATE_BASELINES)
    with open(os.path.join(out, "selected_lr.json"), "w") as f:
        json.dump(sel, f, indent=2)
    print(f"[finals:hpo] selected lr: {sel}")

    widths = _inject_lr(widths, sel)
    cfgs = gen_configs(assets, widths, REGIME, RECURRENT_MODELS, SEEDS, "S")
    _assign_devices(cfgs, devices)
    print(f"[finals] {len(cfgs)} runs ({len(RECURRENT_MODELS)} models x {len(assets)} assets x {len(SEEDS)} seeds)")
    run_matrix(cfgs, results_dir, slot_map, log_path=os.path.join(out, "orchestrate.log"),
               runner_module=RUNNER, done_key=DONE_KEY)


# --------------------------------------------------------------------------- #
# Stage: report                                                                #
# --------------------------------------------------------------------------- #
def _finals_cmd(out: str, assets_flag: str, devices: List[str], slots: int) -> str:
    return (f"PYTHONPATH=$(pwd) .venv/bin/python -m experiments.rv.run --stage finals "
            f"--out {out} --assets {assets_flag} --devices {','.join(devices)} --slots {slots}")


def stage_report(out: str, assets: List[str], assets_flag: str, devices: List[str],
                 slots: int, report_path: str = REPORT_PATH) -> str:
    results_dir = os.path.join(out, "results")
    agg = load_results(results_dir)
    try:
        params = param_report()
    except Exception:
        params = None
    md = render_report(agg, assets, admission_path=ADMISSION, params=params,
                       finals_cmd=_finals_cmd(out, assets_flag, devices, slots))
    os.makedirs(os.path.dirname(report_path) or ".", exist_ok=True)
    with open(report_path, "w") as f:
        f.write(md)
    print(f"[report] wrote {report_path} ({len(agg)} (model,asset) aggregates)")
    return report_path


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the RV/HAR benchmark matrix.")
    ap.add_argument("--out", default="experiments/rv/_run")
    ap.add_argument("--stage", default="all",
                    choices=["all", "baselines", "finals", "report"])
    ap.add_argument("--assets", default="headline", choices=["headline", "full"])
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument("--slots", type=int, default=4, help="concurrent runs per device")
    ap.add_argument("--report-path", default=REPORT_PATH)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    devices = args.devices.split(",")
    assets = _resolve_assets(args.assets)

    if args.stage in ("all", "baselines"):
        stage_baselines(args.out, assets, args.slots if "cpu" in devices else 8)
    if args.stage in ("all", "finals"):
        stage_finals(args.out, assets, devices, args.slots)
    if args.stage in ("all", "report"):
        stage_report(args.out, assets, args.assets, devices, args.slots, args.report_path)


if __name__ == "__main__":
    main()
