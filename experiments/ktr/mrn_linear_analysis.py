"""Within-mechanism ablation: does the GEOMETRIC ladder carry the result?

Compares mrn_linear (same MRN, linear rate ladder r_i=(i+1)/K, reach ~K steps) against
mrn_geom (geometric ladder r_i=2^-i, reach ~2048) on the shared instances/seeds, at the
near-Bayes bar (eNMSE<=0.05). If mrn_linear plateaus far above 0.05 and reaches near-Bayes
on ~none while mrn_geom reaches it in ~116 epochs, the geometric multi-timescale REACH is
load-bearing within the mechanism itself -- not merely "a large fixed-state bank".

Run: PYTHONPATH=$(pwd) .venv/bin/python -m experiments.ktr.mrn_linear_analysis
"""
import glob
import json
import numpy as np

TARGET = 0.05
HELD = 10
LIN_DIR = "experiments/ktr/_mrn_linear/results"
GEOM_DIRS = ["experiments/ktr/_lcurve/results", "experiments/ktr/_expand/results"]


def held_epoch(curve, target=TARGET, H=HELD):
    c = np.asarray(curve, float)
    for e in range(len(c)):
        if c[e] <= target and c[e:e + H].max() <= target:
            return e + 1
    return None


def load(pat, dirs, want_inst):
    out = []
    for rd in dirs:
        for f in glob.glob(f"{rd}/{pat}"):
            if "_cfg_" in f:
                continue
            r = json.load(open(f))
            if r.get("instance_idx") not in want_inst:
                continue
            cur = r.get("val_enmse_curve")
            if not cur:
                continue
            out.append(dict(inst=r.get("instance_idx"), seed=r.get("seed"),
                            cross=held_epoch(cur), plateau=float(min(cur)),
                            test=r.get("mean_enmse")))
    return out


def summarise(rows, label):
    if not rows:
        print(f"  {label}: (no results yet)")
        return
    crosses = [r["cross"] for r in rows if r["cross"] is not None]
    plats = [r["plateau"] for r in rows]
    med = float(np.median(crosses)) if crosses else None
    print(f"  {label}: {len(crosses)}/{len(rows)} reach near-Bayes | median epochs-to-0.05 "
          f"= {med} | median plateau = {np.median(plats):.3f} (best {min(plats):.3f})")


def main():
    print("=== mrn_linear (linear ladder) vs mrn_geom (geometric ladder) ===\n")
    lin = load("ML_mrnlin_i*_s*.json", [LIN_DIR], want_inst=set(range(10)))
    insts = sorted(set(r["inst"] for r in lin))
    print(f"mrn_linear instances present: {insts} ({len(lin)} runs)\n")
    geom = load("S_mrn_geom_i*_s*.json", GEOM_DIRS, want_inst=set(insts) or set(range(5)))
    summarise(lin, "mrn_linear (linear ladder, reach ~K)   ")
    summarise(geom, "mrn_geom   (geometric ladder, reach ~2048)")
    if lin:
        print("\n  per-instance mrn_linear plateau (median over seeds):")
        by = {}
        for r in lin:
            by.setdefault(r["inst"], []).append(r["plateau"])
        for i in sorted(by):
            print(f"    i{i}: plateau {np.median(by[i]):.3f} (n={len(by[i])})")


if __name__ == "__main__":
    main()
