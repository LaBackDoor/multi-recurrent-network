"""Learning-curve study — the rigorous sample-efficiency / convergence-speed headline.

Dense per-epoch val-eNMSE curves (now logged by fit_stateful -> run_ktr) for the champion
mrn_geom vs the binding baselines gru/lstm, at full data, each run to a true plateau. Answers:
(1) epochs/steps-to-target ratio (how much faster the mechanism reaches a target eNMSE), and
(2) the paper-determining question -- does GRU/LSTM plateau ABOVE the mechanism's floor
(asymptotic capability gap) or descend TO it (pure convergence-speed / sample-efficiency)?
GRU/LSTM get a high cap (3000/pat300; they are cheap per epoch) precisely so they reach their
asymptote. lr_history is logged to confirm the schedule annealed (rules out an lr-cutoff confound).
"""
import os, json
from experiments.ktr.config import tier_S_widths, gen_configs, SEEDS
from experiments.ktr.run import REGIME, _inject_lr, _assign_devices
from bench.orchestrate import run_matrix

OUT = "experiments/ktr/_lcurve"
SRC = "experiments/ktr/_run"
os.makedirs(os.path.join(OUT, "results"), exist_ok=True)
spec_paths = [os.path.join(SRC, "instances", f"inst{i}.npz") for i in range(3)]
assert all(os.path.exists(p) for p in spec_paths), spec_paths
sel = json.load(open(os.path.join(SRC, "selected_lr.json")))

def cfgs_for(models, max_ep, pat):
    w = _inject_lr(tier_S_widths(), sel.get("S", {}), models)
    reg = dict(REGIME, max_epochs=max_ep, patience=pat)
    return gen_configs(spec_paths, w, reg, models, SEEDS, "S")

# mrn_geom saturates fast (cap 800, 150 patience shows the plateau); gru/lstm are cheap per
# epoch, so a high cap forces them to their true asymptote (answers capability-vs-speed).
cfgs = cfgs_for(["mrn_geom"], 800, 150) + cfgs_for(["gru", "lstm"], 3000, 300)
devices = ["cuda:0", "cuda:1"]
_assign_devices(cfgs, devices)
print(f"[lcurve] {len(cfgs)} runs: mrn_geom(800/150) + gru,lstm(3000/300) x 3 inst x {len(SEEDS)} seeds", flush=True)
run_matrix(cfgs, os.path.join(OUT, "results"), {d: 4 for d in devices},
           log_path=os.path.join(OUT, "orchestrate.log"),
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[lcurve] done", flush=True)
