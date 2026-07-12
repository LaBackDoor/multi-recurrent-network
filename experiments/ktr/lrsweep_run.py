"""LR-fairness re-run (supervisor confound C1): the baselines' lr was frozen from a
30-epoch HPO where GRU/LSTM were still untrained, and ReduceLROnPlateau only anneals
downward -- so a too-low start can only inflate their epochs-to-target. Re-run gru/lstm
across the WHOLE lr grid at the full plateau cap; the analysis then picks the best-per-model
lr (min epochs-to-target) as the honest, un-handicapped baseline. mrn_geom already got the
top-of-grid lr (0.02) and converges fast, so its existing _lcurve run is already its best case.
"""
import os, json
from experiments.ktr.config import tier_S_widths, SEEDS
from experiments.ktr.run import REGIME, _assign_devices
from bench.orchestrate import run_matrix

OUT = "experiments/ktr/_lrsweep"
SRC = "experiments/ktr/_run"
os.makedirs(os.path.join(OUT, "results"), exist_ok=True)
spec_paths = [os.path.join(SRC, "instances", f"inst{i}.npz") for i in range(3)]
w = tier_S_widths()
LRS = [0.005, 0.01, 0.02]
reg = dict(REGIME, max_epochs=3000, patience=300)  # reach plateau (gru/lstm are cheap/epoch)

cfgs = []
for model in ["gru", "lstm"]:
    for lr in LRS:
        for inst, sp in enumerate(spec_paths):
            for seed in SEEDS:
                c = dict(reg)
                c.update(w.get(model, {}))
                c.update(run_id=f"S_{model}_lr{lr}_i{inst}_s{seed}", model=model,
                         instance_idx=inst, seed=seed, spec_path=sp, tier="S", lr=lr)
                cfgs.append(c)
devices = ["cuda:0", "cuda:1"]
_assign_devices(cfgs, devices)
print(f"[lrsweep] {len(cfgs)} runs: gru,lstm x {LRS} x 3 inst x {len(SEEDS)} seeds @ 3000/300", flush=True)
run_matrix(cfgs, os.path.join(OUT, "results"), {d: 4 for d in devices},
           log_path=os.path.join(OUT, "orchestrate.log"),
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[lrsweep] done", flush=True)
