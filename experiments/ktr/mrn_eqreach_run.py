"""Equal-reach ladder control (review round 3): isolate geometric SPACING from reach.

Round-2's within-mechanism ablation (mrn_linear, linear ladder r_i=(i+1)/K) fails, but a
reviewer correctly noted it changes SPACING and REACH at once: its linear ladder reaches
only ~K=12 steps, so its failure could be pure lack of reach rather than anything about
geometric spacing. This control closes that gap. mrn_eqreach uses a ladder that REACHES
the same slowest timescale as the geometric one (tau_max ~ 2048, identical endpoints) but
spaces its K items LINEARLY in tau: {inf, 1.4, 206, 411, ..., 2048}. It therefore reaches
the slow off-window timescale tau3 yet, after its one fast item, is blind to the fast truth
timescales tau1 in [2,16] and tau2 in [32,256] that the geometric log-spacing packs into
its early items. If mrn_eqreach ALSO fails to reach near-Bayes -- where mrn_linear fails for
lack of reach -- then geometric log-spacing is what uniquely resolves the fast timescales
AND reaches the slow one at K=12: geometric spacing is load-bearing, not merely reach.

Same architecture / parameters / budget as mrn_linear, on the same 5 instances x 2 seeds.
Writes experiments/ktr/_mrn_eqreach/results. Analysis: mrn_linear_analysis (pass the dir).
"""
import os

from bench.orchestrate import run_matrix
from experiments.ktr.config import tier_S_widths
from experiments.ktr.run import REGIME, _assign_devices

OUT = "experiments/ktr/_mrn_eqreach/results"
os.makedirs(OUT, exist_ok=True)
INST = "experiments/ktr/_run/instances"
DEV = ["cuda:0", "cuda:1"]

INSTANCES = [0, 1, 2, 3, 4]                       # same 5 instances as mrn_linear
SEEDS = [42, 0]                                   # 2 seeds (symmetric with mrn_linear)
LR = 0.02                                         # the mechanism's selected rate (matched)
BUDGET = dict(max_epochs=250, patience=250)       # >2x the mechanism's 116-epoch median reach
if os.environ.get("EQREACH_SMOKE"):
    INSTANCES, SEEDS = [0], [42]
    BUDGET = dict(max_epochs=3, patience=3)

W = tier_S_widths()["mrn_geom"]                   # hidden 16, K 12 -- parameter-matched
SLOTS = int(os.environ.get("EQREACH_SLOTS", "3"))
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
for i in INSTANCES:
    for s in SEEDS:
        c = dict(REGIME)
        c.update(BUDGET)
        c.update(W)
        c.update(run_id=f"ER_mrneqr_i{i}_s{s}", model="mrn_eqreach",
                 instance_idx=i, seed=s, spec_path=spec(i), tier="S", lr=LR)
        cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[mrn_eqreach_run] {len(cfgs)} runs (mrn_eqreach hidden={W['hidden']} K={W['K']} "
      f"lr={LR} @ {len(INSTANCES)} inst x {len(SEEDS)} seeds) @ {SLOTS} slots/device", flush=True)
run_matrix(cfgs, OUT, {d: SLOTS for d in DEV},
           log_path="experiments/ktr/_mrn_eqreach/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[mrn_eqreach_run] done", flush=True)
