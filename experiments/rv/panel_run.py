"""24-asset realized-volatility panel (blind-review ask: run the full panel, not
just the 4 headline assets; addresses the paper's self-flagged limitation iii).

Reuses the HPO-selected learning rates already chosen on the headline four
(experiments/rv/_run/selected_lr.json) and runs the REPORTED roster on all 24
admitted symbols x 5 seeds, resumable (skips any run whose result JSON exists).
Excludes mrn_mlp_geom (a KT-R readout ablation, not reported on RV per the paper).
HAR baselines (deterministic) run on CPU for every asset.

Run: PYTHONPATH=$(pwd) .venv/bin/python -m experiments.rv.panel_run
"""
from __future__ import annotations

import json
import os

from bench.orchestrate import run_matrix
from experiments.rv.config import (
    HAR_BASELINES, SEEDS, full_panel_assets, gen_configs, tier_S_widths,
)
from experiments.rv.run import DONE_KEY, REGIME, RUNNER, _assign_devices, _inject_lr

OUT = "experiments/rv/_run"
RESULTS = os.path.join(OUT, "results")
LOG = os.path.join(OUT, "orchestrate.log")
DEV = ["cuda:0", "cuda:1"]
SLOTS = 6

# Reported RV roster: primary linear MRN, chrono-RNN gate baselines, ESN red-flag,
# and the spline readout that appears in the results table. mrn_mlp_geom is a KT-R
# ablation and is not reported on RV, so it is omitted to save compute.
# Order matters: the cheap/core models run first so the primary result lands early.
PANEL_MODELS = ["mrn_geom", "gru", "lstm", "esn", "mrkan_geom"]


def main() -> None:
    assets = full_panel_assets()
    print(f"[panel] {len(assets)} assets: {assets}", flush=True)

    # HAR baselines (deterministic, CPU) on every asset.
    har = gen_configs(assets, {}, {"roll_window": REGIME["roll_window"]},
                      HAR_BASELINES, [0], "S")
    for c in har:
        c["device"] = "cpu"
    print(f"[panel] {len(har)} HAR runs on CPU ({len(HAR_BASELINES)} models x {len(assets)} assets)", flush=True)
    run_matrix(har, RESULTS, {"cpu": 8}, log_path=LOG, runner_module=RUNNER, done_key=DONE_KEY)

    # Recurrent finals, reusing the headline-selected learning rates.
    widths = tier_S_widths()
    with open(os.path.join(OUT, "selected_lr.json")) as f:
        sel = json.load(f)
    widths = _inject_lr(widths, sel)
    cfgs = gen_configs(assets, widths, REGIME, PANEL_MODELS, SEEDS, "S")
    _assign_devices(cfgs, DEV)
    print(f"[panel] {len(cfgs)} recurrent runs "
          f"({len(PANEL_MODELS)} models x {len(assets)} assets x {len(SEEDS)} seeds) "
          f"@ {SLOTS} slots/device", flush=True)
    run_matrix(cfgs, RESULTS, {d: SLOTS for d in DEV}, log_path=LOG,
               runner_module=RUNNER, done_key=DONE_KEY)
    print("[panel] done", flush=True)


if __name__ == "__main__":
    main()
