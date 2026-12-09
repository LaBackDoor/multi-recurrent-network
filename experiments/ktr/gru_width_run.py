"""GRU capacity / state sweep (review round 4): is the update efficiency just "small GRU"?

Reviewers ask the obvious practical rebuttal: the mechanism carries ~300 fixed trace
variables against the parameter-matched GRU's 36 hidden units, so maybe a WIDER GRU (more
state / capacity) reaches near-Bayes in far fewer epochs and the ~4x update advantage
shrinks. This runs GRUs at increasing width -- H=64 (~13k params) and H=128 (~50k params),
i.e. 2.5x and 10x the mechanism's ~5k -- through the identical learning-curve protocol
(chrono-init, best-of-grid lr, 3000 epochs / patience 300), on the same five instances the
mechanism reaches near-Bayes on. If even a 10x-parameter, high-state GRU still needs many
more epochs than the mechanism's ~116, "just use a bigger GRU" does not explain the effect.

Instances: experiments/ktr/_run/instances (EMA family, inst 0-4). Writes
experiments/ktr/_gruwidth/results. Analysis: gru_width_analysis.
"""
import os

from bench.orchestrate import run_matrix
from experiments.ktr.run import REGIME, _assign_devices

OUT = "experiments/ktr/_gruwidth/results"
INST = "experiments/ktr/_run/instances"
os.makedirs(OUT, exist_ok=True)
DEV = ["cuda:0", "cuda:1"]

INSTANCES = [0, 1, 2, 3, 4]
SEEDS = [42, 0, 1]
WIDTHS = [64, 128, 256]                           # up to state-matched: H=256 ~ the mechanism's ~200-300 fixed traces
LRS = [0.005, 0.01]                               # best-of-grid; both reported, best picked
BUDGET = dict(max_epochs=3000, patience=300)      # generous, matched to the baselines
if os.environ.get("GRUW_SMOKE"):
    INSTANCES, SEEDS, WIDTHS, LRS = [0], [42], [128], [0.005]
    BUDGET = dict(max_epochs=3, patience=3)

SLOTS = int(os.environ.get("GRUW_SLOTS", "3"))
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
for H in WIDTHS:
    for lr in LRS:
        for i in INSTANCES:
            for s in SEEDS:
                c = dict(REGIME)
                c.update(BUDGET)
                c.update(hidden=H)
                lrtag = str(lr).replace("0.", "p")
                c.update(run_id=f"GW_gru_h{H}_lr{lrtag}_i{i}_s{s}", model="gru",
                         instance_idx=i, seed=s, spec_path=spec(i), tier="S", lr=lr,
                         chrono=True, chrono_tmax=2048.0)
                cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[gru_width] {len(cfgs)} runs (gru H={WIDTHS} x lr={LRS} x {len(INSTANCES)} inst x "
      f"{len(SEEDS)} seeds) @ {SLOTS} slots/device", flush=True)
run_matrix(cfgs, OUT, {d: SLOTS for d in DEV},
           log_path="experiments/ktr/_gruwidth/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[gru_width] done", flush=True)
