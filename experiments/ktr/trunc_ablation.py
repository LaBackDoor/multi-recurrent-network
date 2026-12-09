"""BPTT-truncation ablation (blind-review finding 7).

The headline ~4x update-efficiency ratio was measured with truncated BPTT at
segment=256, which is shorter than the task's slowest time constant (tau_3 in
(625, 2048]). A reviewer noted a confound: the mechanism carries long memory in
gradient-free fixed EMAs (state crosses truncation boundaries in the forward
pass), whereas the chrono-GRU must LEARN >625-step retention with gradients cut
at 256 steps. So the 256 choice could handicap the gradient-learned baseline and
inflate the ratio.

This reruns the headline pair (mrn_geom vs chrono-GRU) at segment=1024 (above
tau_3's lower bound, 4x the baseline window) on instances 0-1 x 3 seeds. We
compare the updates-to-near-Bayes RATIO at segment=1024 against the SAME
instances/seeds at segment=256 (existing _lcurve/_expand data). If the ratio
holds, the 4x is not a truncation artifact; if it shrinks, we report the
truncation-robust figure.

NB: at segment=1024 there are ~ceil(7292/1024)=8 gradient updates per epoch (vs
29 at segment=256), so the analysis converts epochs-to-target into
UPDATES-to-target before taking the ratio (updates = epochs * updates_per_epoch).

Writes experiments/ktr/_trunc/results with run_ids T{seg}_{model}_i{i}_s{seed}.
Budget can be overridden via env (TRUNC_SMOKE=1 for a 3-epoch dry run).
"""
import os
from experiments.ktr.config import tier_S_widths
from experiments.ktr.run import REGIME, _assign_devices
from bench.orchestrate import run_matrix

OUT = "experiments/ktr/_trunc/results"
os.makedirs(OUT, exist_ok=True)
INST = "experiments/ktr/_run/instances"
DEV = ["cuda:0", "cuda:1"]

SEG = int(os.environ.get("TRUNC_SEG", "1024"))     # ablation truncation window
INSTANCES = [0, 1, 2, 3, 4]                        # extended from [0,1] per blind-review finding 2
SEEDS3 = [42, 0, 1]
LR = {"mrn_geom": 0.02, "gru": 0.005}              # headline lrs (same as main study)
# Convergence-generous budgets, scaled for the ~4x fewer updates/epoch at seg=1024.
# The GRU is cheap (cuDNN) so it gets a large budget; the mechanism early-stops.
BUDGET = {"mrn_geom": dict(max_epochs=900, patience=200),
          "gru":      dict(max_epochs=4000, patience=700)}
if os.environ.get("TRUNC_SMOKE"):
    BUDGET = {m: dict(max_epochs=3, patience=3) for m in BUDGET}

w = tier_S_widths()
spec = lambda i: os.path.join(INST, f"inst{i}.npz")

cfgs = []
for i in INSTANCES:
    for s in SEEDS3:
        for model in ["mrn_geom", "gru"]:
            c = dict(REGIME); c.update(w[model]); c.update(BUDGET[model])
            c.update(run_id=f"T{SEG}_{model}_i{i}_s{s}", model=model, segment=SEG,
                     instance_idx=i, seed=s, spec_path=spec(i), tier="S", lr=LR[model])
            cfgs.append(c)

_assign_devices(cfgs, DEV)
print(f"[trunc_ablation] {len(cfgs)} runs (mrn_geom vs gru @ segment={SEG}, "
      f"instances {INSTANCES} x seeds {SEEDS3}) @ 8 workers", flush=True)
run_matrix(cfgs, OUT, {d: int(os.environ.get("TRUNC_SLOTS", "2")) for d in DEV},
           log_path="experiments/ktr/_trunc/orchestrate.log",
           runner_module="bench.ktr_run", done_key="mean_enmse")
print("[trunc_ablation] done", flush=True)
