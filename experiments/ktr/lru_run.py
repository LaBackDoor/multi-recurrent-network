"""LRU baseline on KT-R (blind-review finding 4: a fused, learnable, same-family
comparator for the MRN).

The paper compares the un-fused MRN against a cuDNN GRU. A reviewer asked for a
member of the SAME diagonal-linear-recurrence family: (a) to test whether the ~4x
update-efficiency advantage is specific to the MRN's FIXED timescales or is shared
by any family member whose decays are learned; and (b) because such a model is
parallel-scan computable, so its wall-clock speaks to the bias family rather than
to our un-fused loop.

We run the LRU (build_lru: an FFT-scan diagonal COMPLEX linear recurrence with
chrono-initialised, then LEARNED, decays spanning [1, 2048], read out through a
GELU-MLP) on the SAME 10 frozen instances x 5 seeds as the main study, swept over
the mechanism's lr grid, at the BASELINES' convergence budget (3000 epochs,
patience 300 -- identical treatment to the chrono-GRU/LSTM, so the LRU cannot be
accused of being under-budgeted). Analysis: experiments.ktr.lru_analysis.

Writes experiments/ktr/_lru/results with run_ids L_lru_lr{lr}_i{i}_s{seed}.
LRU_SMOKE=1 for a 3-epoch dry run.
"""
import os

from bench.models.baselines import build_lru
from bench.orchestrate import run_matrix
from experiments.ktr.config import TIER_S, match_width
from experiments.ktr.run import REGIME, _assign_devices

OUT = "experiments/ktr/_lru/results"
os.makedirs(OUT, exist_ok=True)
INST = "experiments/ktr/_run/instances"
DEV = ["cuda:0", "cuda:1"]

INSTANCES = list(range(10))
SEEDS = [42, 0, 1, 2, 3]
LRS = [0.001, 0.002, 0.005, 0.01, 0.02]          # the full baseline lr grid (fair, best-of-grid)
BUDGET = dict(max_epochs=3000, patience=300)     # identical to the GRU/LSTM baselines
if os.environ.get("LRU_SMOKE"):
    INSTANCES, SEEDS, LRS = [0, 1], [42], [0.01]
    BUDGET = dict(max_epochs=3, patience=3)

LRU_H = match_width(lambda w: build_lru(8, w), TIER_S, list(range(20, 64)))
SLOTS = int(os.environ.get("LRU_SLOTS", "6"))
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
for lr in LRS:
    for i in INSTANCES:
        for s in SEEDS:
            c = dict(REGIME)
            c.update(BUDGET)
            c.update(run_id=f"L_lru_lr{lr}_i{i}_s{s}", model="lru", hidden=LRU_H,
                     chrono=True, chrono_tmax=2048.0, instance_idx=i, seed=s,
                     spec_path=spec(i), tier="S", lr=lr)
            cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[lru_run] {len(cfgs)} runs (lru H={LRU_H} @ {len(LRS)} lrs x "
      f"{len(INSTANCES)} inst x {len(SEEDS)} seeds) @ {SLOTS} slots/device", flush=True)
run_matrix(cfgs, OUT, {d: SLOTS for d in DEV},
           log_path="experiments/ktr/_lru/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[lru_run] done", flush=True)
