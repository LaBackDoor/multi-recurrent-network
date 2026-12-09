"""Second-family update-efficiency replication (review round 3, the unanimous path to 8).

All three blind reviewers named the same single highest-value item: show the ~4x update-
efficiency advantage on a SECOND, independently constructed task family whose slow latent
is NOT an EMA, so the result is a property of the multi-timescale-memory bias rather than
of KT-R's EMA-shaped generator (whose truth is near-realizable in the mechanism's own
feature basis). This runs the identical learning-curve protocol as the main study on the
osc family (u3 a 2-pole damped oscillation, frozen by osc_freeze): the champion mrn_geom
(800/150, saturates fast) vs the binding chrono baselines gru/lstm (3000/300, run to their
asymptote so speed-vs-capability is unconfounded), each at the same anti-survivorship
learning-rate protocol (gru/lstm swept over the 3-rate grid, best-per-model; mrn_geom at
its selected 0.02). Per-epoch val-eNMSE curves are logged for held-10 epochs-to-near-Bayes.

Instances: experiments/ktr/_osc/instances (run osc_freeze first). Writes
experiments/ktr/_osc/results. Analysis: osc_lcurve_analysis.
"""
import os

from bench.orchestrate import run_matrix
from experiments.ktr.config import tier_S_widths
from experiments.ktr.run import REGIME, _assign_devices

OUT = "experiments/ktr/_osc/results"
INST = "experiments/ktr/_osc/instances"
os.makedirs(OUT, exist_ok=True)
DEV = ["cuda:0", "cuda:1"]

INSTANCES = [0, 1, 2, 3, 4]
SEEDS = [42, 0, 1]                                # 3 seeds -> robust per-instance median
spec = lambda i: os.path.join(INST, f"inst{i}.npz")
assert all(os.path.exists(spec(i)) for i in INSTANCES), "run osc_freeze first"

W = tier_S_widths()
SLOTS = int(os.environ.get("OSC_SLOTS", "3"))
if os.environ.get("OSC_SMOKE"):
    INSTANCES, SEEDS = [0], [42]

# (model, lr, max_epochs, patience). mrn_geom at its selected rate; gru/lstm swept over the
# 3-rate grid (fastest-among-reliable picked in analysis) and given a generous cap so their
# asymptote is reached (rules out differential undertraining, the artifact the paper warns of).
JOBS = [("mrn_geom", 0.02, 800, 150)]
for lr in (0.005, 0.01, 0.02):
    JOBS.append(("gru", lr, 3000, 300))
    JOBS.append(("lstm", lr, 3000, 300))

cfgs = []
for model, lr, mep, pat in JOBS:
    for i in INSTANCES:
        for s in SEEDS:
            c = dict(REGIME)
            c.update(max_epochs=mep, patience=pat)
            c.update(W[model])
            lrtag = str(lr).replace("0.", "p")
            c.update(run_id=f"OSC_{model}_lr{lrtag}_i{i}_s{s}", model=model,
                     instance_idx=i, seed=s, spec_path=spec(i), tier="S", lr=lr)
            cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[osc_lcurve] {len(cfgs)} runs ({len(JOBS)} model-lr x {len(INSTANCES)} inst x "
      f"{len(SEEDS)} seeds) @ {SLOTS} slots/device", flush=True)
run_matrix(cfgs, OUT, {d: SLOTS for d in DEV},
           log_path="experiments/ktr/_osc/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[osc_lcurve] done", flush=True)
