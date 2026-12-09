"""Frozen REAL-decay LRU on KT-R: the clean isolation of fixing the TIMESCALES.

The first frozen-lambda run (lru_frozen_run) froze the complex decays including their
random phases theta in [0, pi/10]; those oscillations do not match KT-R's real-valued
smooth-EMA targets, so that run confounded "fixing the timescales" with "fixing bad
random phases". This run fixes that: theta=0 (real_decay=True), so the channels are
pure real EMAs at the fixed ladder timescales -- a fixed multi-timescale EMA bank of
the input read through a learned nonlinear readout, with NO complex phase and NO
nonlinear hidden feedback bank. It therefore does double duty:
  (1) the clean fixed-vs-learned isolation (only the timescales are fixed), and
  (2) the input-bank-only test (fixed input EMAs + nonlinear readout; does the
      mechanism's nonlinear hidden bank carry additional weight?).

Same width, grid, and budget as lru_run / lru_frozen_run (one flag: real_decay).
Env LRUFR_SUBSET=1 runs a fast 3-instance x 2-seed x {0.005,0.01} signal first.
Writes experiments/ktr/_lru_frozen_real/results. Analysis: lru_frozen_analysis (extended).
"""
import os

from bench.models.baselines import build_lru
from bench.orchestrate import run_matrix
from experiments.ktr.config import TIER_S, match_width
from experiments.ktr.run import REGIME, _assign_devices

OUT = "experiments/ktr/_lru_frozen_real/results"
os.makedirs(OUT, exist_ok=True)
INST = "experiments/ktr/_run/instances"
DEV = ["cuda:0", "cuda:1"]

INSTANCES = list(range(10))
SEEDS = [42, 0, 1, 2, 3]
LRS = [0.001, 0.002, 0.005, 0.01, 0.02]
BUDGET = dict(max_epochs=3000, patience=300)
if os.environ.get("LRUFR_SUBSET"):                # fast directional signal
    INSTANCES, SEEDS, LRS = [1, 2, 5], [42, 0], [0.005, 0.01]
if os.environ.get("LRUFR_SMOKE"):
    INSTANCES, SEEDS, LRS = [1], [42], [0.01]
    BUDGET = dict(max_epochs=3, patience=3)

LRU_H = match_width(lambda w: build_lru(8, w), TIER_S, list(range(20, 64)))
SLOTS = int(os.environ.get("LRUFR_SLOTS", "6"))
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
for lr in LRS:
    for i in INSTANCES:
        for s in SEEDS:
            c = dict(REGIME)
            c.update(BUDGET)
            c.update(run_id=f"Lfr_lruFR_lr{lr}_i{i}_s{s}", model="lru_frozen_real", hidden=LRU_H,
                     chrono=True, chrono_tmax=2048.0, instance_idx=i, seed=s,
                     spec_path=spec(i), tier="S", lr=lr)
            cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[lru_frozen_real_run] {len(cfgs)} runs (lru_frozen_real H={LRU_H} @ {len(LRS)} lrs x "
      f"{len(INSTANCES)} inst x {len(SEEDS)} seeds) @ {SLOTS} slots/device", flush=True)
run_matrix(cfgs, OUT, {d: SLOTS for d in DEV},
           log_path="experiments/ktr/_lru_frozen_real/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[lru_frozen_real_run] done", flush=True)
