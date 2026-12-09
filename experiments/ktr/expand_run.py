"""Evidence extension for the TMLR revision (blind-review items 5 & 6).

(6) N = 3 -> 10 KT-R instances: freeze inst5-9 (deterministic per (tag, i); inst0-4 are
    untouched) and run the champion mrn_geom (800/150) plus chrono GRU/LSTM (3000/300) on the
    seven NEW instances inst3-9, so the sample-efficiency headline rests on N=10, not N=3.
(5) Extended baseline lr grid: add the two rates BELOW the original {0.005,0.01,0.02} floor
    (0.002, 0.001) for GRU/LSTM on ALL 10 instances, so "best learning rate" is no longer a
    grid-boundary optimum.

Everything is written to experiments/ktr/_expand/results with the SAME run_id scheme the
analysis globs (S_mrn_geom_i{i}_s{seed}, S_{model}_lr{lr}_i{i}_s{seed}); lcurve_analysis.py
now reads _lcurve/_lrsweep AND _expand, so all 10 instances + all lrs are picked up
automatically. One run_matrix so the cheap cuDNN GRU/LSTM runs fill slots while the slow mrn
runs occupy others (best GPU utilisation). done_key skips anything already complete.
"""
import os
from experiments.ktr.config import (
    tier_S_widths, SEEDS, PREREG_TAG, draw_instance, save_instance,
)
from experiments.ktr.run import REGIME, _assign_devices
from bench.orchestrate import run_matrix

SRC = "experiments/ktr/_run"
INST = os.path.join(SRC, "instances")
OUT = "experiments/ktr/_expand/results"
os.makedirs(OUT, exist_ok=True)
DEV = ["cuda:0", "cuda:1"]

# 1) freeze inst5-9 ONLY (inst0-4 are deterministic and must not be rewritten)
for i in range(5, 10):
    p = os.path.join(INST, f"inst{i}.npz")
    if not os.path.exists(p):
        save_instance(draw_instance(PREREG_TAG, i, estimate=True), p)
        print(f"[expand] froze inst{i}", flush=True)

w = tier_S_widths()
spec = lambda i: os.path.join(INST, f"inst{i}.npz")
NEW = list(range(3, 10))   # 7 new instances
ALL = list(range(0, 10))

cfgs = []
# mrn_geom on the 7 new instances (its selected lr 0.02, 800/150)
reg_m = dict(REGIME, max_epochs=800, patience=150)
for i in NEW:
    for s in SEEDS:
        c = dict(reg_m); c.update(w.get("mrn_geom", {}))
        c.update(run_id=f"S_mrn_geom_i{i}_s{s}", model="mrn_geom",
                 instance_idx=i, seed=s, spec_path=spec(i), tier="S", lr=0.02)
        cfgs.append(c)
# gru/lstm: new instances at the original grid + ALL instances at the two new low rates
reg_r = dict(REGIME, max_epochs=3000, patience=300)
combos = ([(m, lr, i) for m in ("gru", "lstm") for lr in (0.005, 0.01, 0.02) for i in NEW]
          + [(m, lr, i) for m in ("gru", "lstm") for lr in (0.001, 0.002) for i in ALL])
for m, lr, i in combos:
    for s in SEEDS:
        c = dict(reg_r); c.update(w.get(m, {}))
        c.update(run_id=f"S_{m}_lr{lr}_i{i}_s{s}", model=m,
                 instance_idx=i, seed=s, spec_path=spec(i), tier="S", lr=lr)
        cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[expand] {len(cfgs)} runs "
      f"(mrn x {len(NEW)} inst, gru/lstm grid+low-lr) @ 8 workers", flush=True)
run_matrix(cfgs, OUT, {d: 4 for d in DEV},
           log_path="experiments/ktr/_expand/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[expand] done", flush=True)
