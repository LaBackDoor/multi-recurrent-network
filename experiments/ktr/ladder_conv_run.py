"""Ladder ablations at CONVERGENCE (review round 3): budget-robust spacing-vs-reach.

The round-2 mrn_linear ablation and the round-3 mrn_eqreach control are re-run at the
mechanism's own convergence budget (800 epochs / patience 150, identical to mrn_geom),
so the ladder comparison cannot be dismissed as a fixed-budget artifact -- the exact
failure mode this paper condemns for Gate M. Three ladders, same architecture / params:

  mrn_geom     geometric r_i = 2^-i          reach ~2048, log spacing   -> resolves fast AND slow
  mrn_linear   linear r_i = (i+1)/K          reach ~12                  -> cannot reach tau3
  mrn_eqreach  linear-in-tau, same endpoints reach ~2048, linear spacing-> reaches tau3, blind to fast

If, run to convergence, mrn_linear stays at the window floor (structurally window-limited)
and mrn_eqreach plateaus well above near-Bayes (reaches tau3 but misses the fast timescales)
while only mrn_geom reaches near-Bayes, then BOTH the reach and the geometric log-spacing
are load-bearing, and the geometric ladder is what uniquely provides both at K=12.

5 instances x 2 seeds each. Writes experiments/ktr/_ladder_conv/results. Analysis:
mrn_linear_analysis with LIN_DIR pointed here (or osc-style per-model summary).
"""
import os

from bench.orchestrate import run_matrix
from experiments.ktr.config import tier_S_widths
from experiments.ktr.run import REGIME, _assign_devices

OUT = "experiments/ktr/_ladder_conv/results"
INST = "experiments/ktr/_run/instances"
os.makedirs(OUT, exist_ok=True)
DEV = ["cuda:0", "cuda:1"]

INSTANCES = [0, 1, 2, 3, 4]
SEEDS = [42, 0]
LR = 0.02
BUDGET = dict(max_epochs=800, patience=150)       # the mechanism's own convergence budget
MODELS = ["mrn_linear", "mrn_eqreach"]
if os.environ.get("LADDER_SMOKE"):
    INSTANCES, SEEDS, MODELS = [0], [42], ["mrn_eqreach"]
    BUDGET = dict(max_epochs=3, patience=3)

W = tier_S_widths()["mrn_geom"]                   # hidden 16, K 12 (all three share these)
SLOTS = int(os.environ.get("LADDER_SLOTS", "2"))
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
for model in MODELS:
    for i in INSTANCES:
        for s in SEEDS:
            c = dict(REGIME)
            c.update(BUDGET)
            c.update(W)
            c.update(run_id=f"LC_{model}_i{i}_s{s}", model=model,
                     instance_idx=i, seed=s, spec_path=spec(i), tier="S", lr=LR)
            cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[ladder_conv] {len(cfgs)} runs ({MODELS} @ 800/150 x {len(INSTANCES)} inst x "
      f"{len(SEEDS)} seeds) @ {SLOTS} slots/device", flush=True)
run_matrix(cfgs, OUT, {d: SLOTS for d in DEV},
           log_path="experiments/ktr/_ladder_conv/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[ladder_conv] done", flush=True)
