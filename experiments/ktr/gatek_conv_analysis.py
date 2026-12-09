"""Analyse the Gate-K CONVERGENCE rerun (spline vs MLP readout at 3000ep/pat300).

Reads experiments/ktr/_gatekconv/results/M_{model}_i{i}_s{seed}.json and reports,
per task instance, the median test eNMSE for each readout plus convergence
diagnostics (epochs_to_best), so we can state both (a) the relative ordering at
convergence and (b) that the spline actually converges rather than merely
optimising slowly. Prints a paper-ready table and the MLP-vs-spline ordering.

Run:  .venv/bin/python -m experiments.ktr.gatek_conv_analysis
"""
import glob
import json
import os
from collections import defaultdict
from statistics import median

RES = "experiments/ktr/_gatekconv/results"
MODELS = ["mrn_mlp_geom", "mrkan_geom"]        # MLP readout, spline/KAN readout
LABEL = {"mrn_mlp_geom": "MLP (mrn_mlp)", "mrkan_geom": "spline/KAN (mrkan)"}
INSTANCES = [0, 1, 2]


def load():
    by = defaultdict(list)  # (model, instance) -> list of dicts
    for f in sorted(glob.glob(os.path.join(RES, "M_*.json"))):
        if "_cfg_" in f:
            continue
        d = json.load(open(f))
        by[(d["model"], d["instance_idx"])].append(d)
    return by


def main():
    by = load()
    print(f"=== Gate-K convergence (3000ep/pat300), dir={RES} ===\n")

    # coverage
    for m in MODELS:
        counts = [len(by.get((m, i), [])) for i in INSTANCES]
        print(f"  {m:14s} seeds/instance: {counts}  (target 5 each)")
    print()

    # per-instance median eNMSE + convergence diagnostics
    med = {m: {} for m in MODELS}
    for m in MODELS:
        for i in INSTANCES:
            runs = by.get((m, i), [])
            if not runs:
                continue
            en = sorted(r["mean_enmse"] for r in runs)
            etb = sorted(r.get("epochs_to_best", float("nan")) for r in runs)
            med[m][i] = median(en)
            print(f"  {m:14s} inst{i}: median eNMSE={median(en):.4f}  "
                  f"(n={len(en)}, range {en[0]:.4f}-{en[-1]:.4f}); "
                  f"median epochs_to_best={median(etb):.0f}")
    print()

    # paper-ready table rows (only instances where BOTH models have data)
    print("--- paper table (median test eNMSE) ---")
    print(f"{'Readout':<20} " + " ".join(f"Inst {i}" for i in INSTANCES))
    for m in MODELS:
        cells = []
        for i in INSTANCES:
            cells.append(f"{med[m][i]:.3f}" if i in med[m] else "  -  ")
        print(f"{LABEL[m]:<20} " + "   ".join(f"{c:>5}" for c in cells))
    print()

    # ordering: is MLP <= spline (MLP at least as good) on every complete instance?
    print("--- ordering (MLP - spline; negative => MLP better) ---")
    verdict = []
    for i in INSTANCES:
        if i in med["mrn_mlp_geom"] and i in med["mrkan_geom"]:
            diff = med["mrn_mlp_geom"][i] - med["mrkan_geom"][i]
            tag = "MLP better" if diff < 0 else ("tie" if abs(diff) < 1e-3 else "SPLINE better")
            verdict.append(diff <= 1e-3)
            print(f"  inst{i}: MLP={med['mrn_mlp_geom'][i]:.4f}  spline={med['mrkan_geom'][i]:.4f}  "
                  f"diff={diff:+.4f}  -> {tag}")
    if verdict:
        print(f"\n  MLP >= spline on {sum(verdict)}/{len(verdict)} complete instances "
              f"({'spline adds nothing at convergence' if all(verdict) else 'MIXED - re-examine'})")


if __name__ == "__main__":
    main()
