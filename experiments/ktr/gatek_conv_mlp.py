"""Parallel companion to gatek_conv.py: run ONLY the MLP-readout (mrn_mlp_geom)
convergence runs, so the spline-vs-MLP head-to-head is available without waiting
for all 15 slow spline runs to finish first.

Writes to the SAME dir (experiments/ktr/_gatekconv/results) with the same run_ids
the main job would use, so run_matrix's done_key makes the main job's mrn_mlp phase
a no-op (no duplicate work). Uses fewer workers to share the GPU with the running
spline job.
"""
import os
from experiments.ktr.config import tier_M_widths, SEEDS
from experiments.ktr.run import REGIME, _assign_devices
from bench.orchestrate import run_matrix

INST = "experiments/ktr/_run/instances"
OUT = "experiments/ktr/_gatekconv/results"
os.makedirs(OUT, exist_ok=True)
DEV = ["cuda:0", "cuda:1"]
w = tier_M_widths()
reg = dict(REGIME, max_epochs=3000, patience=300)
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
for i in [0, 1, 2]:
    for s in SEEDS:
        c = dict(reg); c.update(w["mrn_mlp_geom"])
        c.update(run_id=f"M_mrn_mlp_geom_i{i}_s{s}", model="mrn_mlp_geom",
                 instance_idx=i, seed=s, spec_path=spec(i), tier="M", lr=0.01)
        cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[gatek_conv_mlp] {len(cfgs)} mrn_mlp runs (tier-M, 3000ep/pat300) @ 6 workers", flush=True)
run_matrix(cfgs, OUT, {d: 3 for d in DEV},          # 3/GPU -> share with the spline job
           log_path="experiments/ktr/_gatekconv/orchestrate_mlp.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[gatek_conv_mlp] done", flush=True)
