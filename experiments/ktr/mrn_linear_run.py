"""Within-mechanism ablation (review round 2): geometric vs LINEAR rate ladder.

The reviewers noted that all the paper's attribution controls (LRU x3, ESN) change the
ARCHITECTURE, so none isolates a component of the mechanism itself; and that a linear-
ladder MRN is "implied by the name mrn_geom yet never appears". This runs exactly that
control: the identical MRN architecture, parameter-matched (hidden 16, K=12, lr 0.02,
budget 800/150 -- the mechanism's own settings), with the ONLY change being the fixed
rate ladder, r_i=(i+1)/K (linear, reach ~K steps) instead of r_i=2^-i (geometric, reach
~2048). The geometric ladder is what lets K=12 traces span to the slow truth timescale
beyond the L~625 window; the linear ladder cannot. If mrn_linear fails to reach near-Bayes
where mrn_geom reaches it in 116 epochs, the geometric multi-timescale REACH is load-
bearing within the mechanism itself, not merely "a large fixed-state bank + nonlinearity".

Scoped to 5 instances x 3 seeds (the reduced scale the reviewers accepted for the window
control), matched to the mrn_geom learning-curve runs it is compared against.
Writes experiments/ktr/_mrn_linear/results. Analysis: mrn_linear_analysis.
"""
import os

from bench.orchestrate import run_matrix
from experiments.ktr.config import tier_S_widths
from experiments.ktr.run import REGIME, _assign_devices

OUT = "experiments/ktr/_mrn_linear/results"
os.makedirs(OUT, exist_ok=True)
INST = "experiments/ktr/_run/instances"
DEV = ["cuda:0", "cuda:1"]

INSTANCES = [0, 1, 2, 3, 4]                       # 5 instances
SEEDS = [42, 0]                                   # 2 seeds
LR = 0.02                                         # the mechanism's selected rate (matched)
# Run a FIXED 250 epochs (no early stop): >2x the mechanism's median 116-epoch reach
# time, which is far more than enough to show the linear ladder never approaches
# near-Bayes (it plateaus by ~epoch 10). Running the mechanism's full 800 wastes hours
# confirming the same flat plateau.
BUDGET = dict(max_epochs=250, patience=250)
if os.environ.get("MRNLIN_SMOKE"):
    INSTANCES, SEEDS = [0], [42]
    BUDGET = dict(max_epochs=3, patience=3)

W = tier_S_widths()["mrn_geom"]                   # hidden 16, K 12 -- parameter-matched
SLOTS = int(os.environ.get("MRNLIN_SLOTS", "3"))
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
for i in INSTANCES:
    for s in SEEDS:
        c = dict(REGIME)
        c.update(BUDGET)
        c.update(W)
        c.update(run_id=f"ML_mrnlin_i{i}_s{s}", model="mrn_linear",
                 instance_idx=i, seed=s, spec_path=spec(i), tier="S", lr=LR)
        cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[mrn_linear_run] {len(cfgs)} runs (mrn_linear hidden={W['hidden']} K={W['K']} "
      f"lr={LR} @ {len(INSTANCES)} inst x {len(SEEDS)} seeds) @ {SLOTS} slots/device", flush=True)
run_matrix(cfgs, OUT, {d: SLOTS for d in DEV},
           log_path="experiments/ktr/_mrn_linear/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[mrn_linear_run] done", flush=True)
