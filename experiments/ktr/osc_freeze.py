"""Freeze the second task family (resonator / damped-oscillation slow latent).

Draws 5 deterministic osc instances at full MC (1e7 steps) so their window floors are
precise, and writes them to experiments/ktr/_osc/instances/inst{i}.npz. CPU-only (numpy),
so it runs alongside GPU jobs without contention. The osc family is identical to KT-R
except its slow beyond-window latent u3 is a 2-pole damped oscillation, not an EMA, so the
truth lies outside the mechanism's fixed EMA feature basis (review round 3, second family).
"""
import os

from bench.data.synth_integrator import draw_instance_osc, save_instance

OSC_TAG = "kt-r-osc-prereg-v1"
N = 5
OUT = "experiments/ktr/_osc/instances"
os.makedirs(OUT, exist_ok=True)

for i in range(N):
    p = os.path.join(OUT, f"inst{i}.npz")
    if os.path.exists(p):
        print(f"[osc_freeze] inst{i} exists, skip", flush=True)
        continue
    spec = draw_instance_osc(OSC_TAG, i, estimate=True, mc_steps=10_000_000)
    save_instance(spec, p)
    period = 2 * 3.141592653589793 / spec.res_omega
    print(f"[osc_freeze] inst{i}: taus={[round(t,1) for t in spec.taus]} period={period:.0f} "
          f"floor_opt={spec.floor_window_optimal:.3f} floor_lin={spec.floor_window_linear:.3f} "
          f"bayes_nmse={spec.bayes_nmse():.3f}", flush=True)
print("[osc_freeze] done", flush=True)
