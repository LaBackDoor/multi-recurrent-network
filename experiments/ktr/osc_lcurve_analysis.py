"""Second-family (resonator) update-efficiency analysis: does the ~4x direction replicate?

Same held-10 epochs-to-target protocol and anti-survivorship best-lr rule as lcurve_analysis,
on the osc family (slow latent = damped oscillation, not an EMA). Reports, at several target
bars (0.05 near-Bayes plus 0.07/0.10 in case the out-of-basis task plateaus a little higher),
the per-instance epochs-to-target for mrn_geom vs the best-lr chrono gru/lstm, the sign test
over the 5 instances (the independent unit), pooled median ratios, and plateaus. If the
mechanism is faster on all/most of the 5 instances at a bar both reach, the update-efficiency
advantage is a property of the multi-timescale-memory bias, not of KT-R's EMA-shaped generator.

Run: PYTHONPATH=$(pwd) .venv/bin/python -m experiments.ktr.osc_lcurve_analysis
"""
import glob
import json
from math import comb

import numpy as np

OSC = "experiments/ktr/_osc/results"
LR_GRID = [0.005, 0.01, 0.02]
LRTAG = {0.005: "p005", 0.01: "p01", 0.02: "p02"}
HELD = 10
BARS = [0.05, 0.07, 0.10]
INSTANCES = [0, 1, 2, 3, 4]


def held_epoch_to(curve, target, H=HELD):
    c = np.asarray(curve, float)
    for e in range(len(c)):
        if c[e] <= target and c[e:e + H].max() <= target:
            return e + 1
    return None


def load(pat):
    out = []
    for f in glob.glob(f"{OSC}/{pat}"):
        if "_cfg_" in f:
            continue
        r = json.load(open(f))
        cur = r.get("val_enmse_curve")
        if not cur:
            continue
        out.append(dict(inst=r.get("instance_idx"), seed=r.get("seed"),
                        curve=np.asarray(cur, float), plateau=float(min(cur))))
    return out


def per_instance_cross(rows, target):
    """median epochs-to-target per instance over its seeds (None if no seed reaches)."""
    by = {}
    for r in rows:
        by.setdefault(r["inst"], []).append(held_epoch_to(r["curve"], target))
    return {i: (float(np.median([x for x in xs if x is not None]))
               if any(x is not None for x in xs) else None) for i, xs in by.items()}


def sign_p(k, n):
    return sum(comb(n, j) for j in range(k, n + 1)) / 2**n if n else float("nan")


def pick_best_lr(model, target=0.05):
    """Fastest-among-reliable lr (>=50% reach target), tie-break fewest epochs. Reach at 0.05."""
    per_lr = {}
    for lr in LR_GRID:
        rows = load(f"OSC_{model}_lr{LRTAG[lr]}_i*_s*.json")
        if not rows:
            continue
        crosses = [held_epoch_to(r["curve"], target) for r in rows]
        reached = [c for c in crosses if c is not None]
        per_lr[lr] = dict(rows=rows, med=float(np.median(reached)) if reached else np.inf,
                          reach=len(reached), n=len(rows),
                          plateau=float(np.median([r["plateau"] for r in rows])))
    if not per_lr:
        return None, {}
    reliable = {lr: v for lr, v in per_lr.items()
                if v["med"] != np.inf and v["reach"] >= 0.5 * v["n"]}
    blr = min((reliable or per_lr), key=lambda lr: (reliable or per_lr)[lr]["med"])
    return blr, per_lr


def main():
    print("=== Second family (osc / resonator): update-efficiency replication ===\n")
    mrn = load("OSC_mrn_geom_lr*_i*_s*.json")
    print(f"mrn_geom runs: {len(mrn)} (instances {sorted(set(r['inst'] for r in mrn))})")

    # plateaus first -- tells us which bar the mechanism actually reaches on this family
    print("\n=== Plateaus (median best val-eNMSE) ===")
    print(f"  mrn_geom: {np.median([r['plateau'] for r in mrn]):.4f} "
          f"[{np.percentile([r['plateau'] for r in mrn],25):.4f}, {np.percentile([r['plateau'] for r in mrn],75):.4f}]")
    sel = {}
    for model in ["gru", "lstm"]:
        blr, per_lr = pick_best_lr(model)
        sel[model] = per_lr[blr]["rows"] if blr else []
        sel[model + "_lr"] = blr
        print(f"  {model}(best lr {blr}): "
              + (f"{per_lr[blr]['plateau']:.4f}" if blr else "n/a")
              + "   per-lr plateau: " + ", ".join(f"{lr}:{per_lr[lr]['plateau']:.3f}(reach{per_lr[lr]['reach']}/{per_lr[lr]['n']})" for lr in sorted(per_lr)))

    # per-instance direction + sign test at several bars
    for bar in BARS:
        mrn_c = per_instance_cross(mrn, bar)
        gru_c = per_instance_cross(sel["gru"], bar)
        lstm_c = per_instance_cross(sel["lstm"], bar)
        print(f"\n=== epochs-to-{bar:.2f} (median over seeds; independent unit = instance) ===")
        print(f"{'inst':>4} {'mrn':>7} {'gru':>7} {'lstm':>7}")
        fg = fl = cg = cl = 0
        ratios = []
        for i in INSTANCES:
            m, g, l = mrn_c.get(i), gru_c.get(i), lstm_c.get(i)
            if m is not None and g is not None:
                cg += 1; fg += (m < g); ratios.append(g / m)
            if m is not None and l is not None:
                cl += 1; fl += (m < l)
            f = lambda x: f"{x:.0f}" if x is not None else "-"
            print(f"{i:>4} {f(m):>7} {f(g):>7} {f(l):>7}")
        print(f"  mrn faster vs gru: {fg}/{cg} instances (sign p={sign_p(fg,cg):.3f}); "
              f"vs lstm: {fl}/{cl} (p={sign_p(fl,cl):.3f})")
        if ratios:
            print(f"  pooled median epochs ratio gru/mrn = {np.median(ratios):.1f}x  {[round(r,1) for r in ratios]}")


if __name__ == "__main__":
    main()
