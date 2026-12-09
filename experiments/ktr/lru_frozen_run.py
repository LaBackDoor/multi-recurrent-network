"""Frozen-lambda LRU on KT-R: the one-flag isolation of fixed-vs-learned timescales.

The blind review flagged that the learnable-decay LRU (experiments.ktr.lru_run) is a
CONFOUNDED comparator for the claim "the update efficiency comes from FIXING the
timescales, not from the recurrence family": it differs from the mechanism on several
axes at once (linear vs nonlinear mixing, complex diagonal parameterisation, readout),
so its failure cannot be attributed to learnable decays alone.

This run removes the confound. It is the SAME architecture as lru_run (identical
build_lru, same width, same chrono-initialised [1, 2048] ladder, same GELU-MLP readout,
same lr grid and convergence budget), differing in exactly ONE flag: freeze_decay=True,
so the decays lambda are held on the ladder and only B + the readout are trained. Pairing
this against the learnable LRU isolates the fixed-vs-learned axis WITHIN the identical
recurrence family. If frozen-lambda reaches near-Bayes where learnable-lambda (2/250)
does not, "fixing the timescales does the work" is established without the confound.

Writes experiments/ktr/_lru_frozen/results with run_ids Lf_lruF_lr{lr}_i{i}_s{seed}.
LRUF_SMOKE=1 for a 3-epoch dry run. Analysis: experiments.ktr.lru_frozen_analysis.
"""
import os

from bench.models.baselines import build_lru
from bench.orchestrate import run_matrix
from experiments.ktr.config import TIER_S, match_width
from experiments.ktr.run import REGIME, _assign_devices

OUT = "experiments/ktr/_lru_frozen/results"
os.makedirs(OUT, exist_ok=True)
INST = "experiments/ktr/_run/instances"
DEV = ["cuda:0", "cuda:1"]

INSTANCES = list(range(10))
SEEDS = [42, 0, 1, 2, 3]
LRS = [0.001, 0.002, 0.005, 0.01, 0.02]          # identical grid to the learnable LRU
BUDGET = dict(max_epochs=3000, patience=300)     # identical convergence budget
if os.environ.get("LRUF_SMOKE"):
    INSTANCES, SEEDS, LRS = [0, 1], [42], [0.01]
    BUDGET = dict(max_epochs=3, patience=3)

# Match the learnable LRU's width exactly, so the two differ ONLY in freeze_decay.
LRU_H = match_width(lambda w: build_lru(8, w), TIER_S, list(range(20, 64)))
SLOTS = int(os.environ.get("LRUF_SLOTS", "6"))
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
for lr in LRS:
    for i in INSTANCES:
        for s in SEEDS:
            c = dict(REGIME)
            c.update(BUDGET)
            c.update(run_id=f"Lf_lruF_lr{lr}_i{i}_s{s}", model="lru_frozen", hidden=LRU_H,
                     chrono=True, chrono_tmax=2048.0, instance_idx=i, seed=s,
                     spec_path=spec(i), tier="S", lr=lr)
            cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[lru_frozen_run] {len(cfgs)} runs (lru_frozen H={LRU_H} @ {len(LRS)} lrs x "
      f"{len(INSTANCES)} inst x {len(SEEDS)} seeds) @ {SLOTS} slots/device", flush=True)
run_matrix(cfgs, OUT, {d: SLOTS for d in DEV},
           log_path="experiments/ktr/_lru_frozen/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[lru_frozen_run] done", flush=True)
