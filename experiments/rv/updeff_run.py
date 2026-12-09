"""RV update-efficiency rerun (blind-review finding 8).

The central positive claim (the multi-timescale memory reaches near-Bayes in
~4x fewer gradient updates) was only ever measured on the synthetic task. A
reviewer asked whether it also holds on real data. The RV finals logged only
final QLIKE, not the training trajectory, so we rerun the headline pair
(mrn_geom vs the chrono-GRU) at the identical finals regime, now saving the
per-epoch validation curve (bench.rv_run was extended to emit val_mse_curve).

Tiny models on ~3.8k train points => CPU, so this does not contend with the
GPU jobs. Writes to experiments/rv/_updeff/results with the finals run_ids and
val_mse_curve / epochs_to_best populated; analysed by updeff_analysis.py.
"""
import os
from experiments.rv.config import headline_assets, SEEDS, tier_S_widths, gen_configs
from experiments.rv.run import REGIME
from bench.orchestrate import run_matrix

OUT = "experiments/rv/_updeff/results"
os.makedirs(OUT, exist_ok=True)

LR = {"mrn_geom": 0.01, "gru": 0.003}       # HPO-selected lrs from the finals run
MODELS = ["mrn_geom", "gru"]
widths = tier_S_widths()
w = {m: dict(widths.get(m, {}), lr=LR[m]) for m in MODELS}

cfgs = gen_configs(headline_assets(), w, REGIME, MODELS, SEEDS, "S")
for c in cfgs:
    c["device"] = "cpu"

print(f"[rv_updeff] {len(cfgs)} runs (mrn_geom vs gru, {len(headline_assets())} assets "
      f"x {len(SEEDS)} seeds, finals regime, curve logging, CPU)", flush=True)
run_matrix(cfgs, OUT, {"cpu": 8},
           log_path="experiments/rv/_updeff/orchestrate.log",
           runner_module="bench.rv_run", done_key="qlike")
print("[rv_updeff] done", flush=True)
