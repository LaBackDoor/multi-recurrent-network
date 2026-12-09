"""Gate K at CONVERGENCE (blind-review blocker #1).

The pre-registered Gate K (spline readout vs MLP readout, tier-M ~18k) was decided
at the 80-epoch screening REGIME -- the same fixed-budget snapshot the paper itself
shows produces differential-undertraining artifacts (the withdrawn Gate-M pass). A
reviewer correctly flagged that "the spline adds nothing" is an ASYMPTOTIC claim
resting on undertrained evidence: if KANs merely optimise more slowly, the short
budget is biased against them.

This reruns BOTH Gate-K models (mrkan_geom = spline, mrn_mlp_geom = MLP) at their
HPO-selected lr and the EXACT tier-M widths/data regime, but at a convergence budget
(3000 epochs / patience 300 -- the same generous budget the cuDNN baselines received),
on the three pre-registered instances x 5 seeds. If the MLP still >= spline at
convergence, the Gate-K negative stands un-caveated; if the spline catches up, we
report that honestly.

Writes to experiments/ktr/_gatekconv/results with run_ids M_{model}_i{i}_s{seed}
(mean_enmse = test-set eNMSE over 256 sequences, the Gate-K metric).
"""
import os
from experiments.ktr.config import tier_M_widths, SEEDS
from experiments.ktr.run import REGIME, _assign_devices
from bench.orchestrate import run_matrix

INST = "experiments/ktr/_run/instances"          # the frozen pre-registered instances 0-2
OUT = "experiments/ktr/_gatekconv/results"
os.makedirs(OUT, exist_ok=True)
DEV = ["cuda:0", "cuda:1"]

# HPO-selected lr from the original tier-M finals (kept: the reviewer's concern is
# budget, not lr; reduce-on-plateau anneals it over the long budget anyway).
LR = {"mrkan_geom": 0.005, "mrn_mlp_geom": 0.01}
w = tier_M_widths()
INSTANCES = [0, 1, 2]

# convergence budget (baseline-generous): 3000 ep / patience 300
reg = dict(REGIME, max_epochs=3000, patience=300)
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
# Interleave the two readouts, MLP first: mrn_mlp is the missing half of the
# comparison (the 7 finished spline runs are reused via done_key), and one
# 8-worker job avoids the GPU over-subscription that stalled the split jobs.
for i in INSTANCES:
    for s in SEEDS:
        for model in ["mrn_mlp_geom", "mrkan_geom"]:
            c = dict(reg); c.update(w[model])
            c.update(run_id=f"M_{model}_i{i}_s{s}", model=model,
                     instance_idx=i, seed=s, spec_path=spec(i), tier="M", lr=LR[model])
            cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[gatek_conv] {len(cfgs)} runs (mrkan vs mrn_mlp, tier-M ~18k, "
      f"3000ep/pat300 convergence) @ 8 workers", flush=True)
run_matrix(cfgs, OUT, {d: 4 for d in DEV},
           log_path="experiments/ktr/_gatekconv/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[gatek_conv] done", flush=True)
