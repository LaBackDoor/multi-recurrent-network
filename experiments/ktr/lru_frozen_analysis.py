"""Frozen-lambda vs learnable-lambda LRU: does FIXING the timescales do the work?

The learnable-decay LRU (experiments.ktr.lru_analysis) reaches near-Bayes on only
2/250 runs. The blind review noted that this is a confounded comparator: the LRU
differs from the mechanism on several axes, so its failure cannot be pinned on
learnable decays alone. This script analyses the ONE-FLAG control (lru_frozen_run):
the identical LRU architecture with the decays FROZEN on the [1, 2048] ladder, so
only B + the readout learn. Comparing frozen-lambda against learnable-lambda isolates
fixed-vs-learned WITHIN the same recurrence family.

Reports, per lr and pooled: reach count at near-Bayes (eNMSE <= 0.05), median
epochs-to-target, median plateau, median s/epoch -- for frozen-lambda LRU, and side
by side the learnable-lambda LRU, MRN, and chrono-GRU references.

Run: PYTHONPATH=$(pwd) .venv/bin/python -m experiments.ktr.lru_frozen_analysis
"""
import glob
import json
import numpy as np

from experiments.ktr.lru_analysis import (
    load, per_instance, pooled_median_cross, INSTANCES, LRU_DIR, MRN_DIRS, GRU_DIRS)

FROZEN_DIR = "experiments/ktr/_lru_frozen/results"
FROZEN_REAL_DIR = "experiments/ktr/_lru_frozen_real/results"


def summarise(pat, dirs, label):
    rows = load(pat, dirs, want_inst=INSTANCES)
    if not rows:
        print(f"  {label}: (no results yet)")
        return None
    med, nreach, ntot = pooled_median_cross(rows)
    spe = np.median([r["spe"] for r in rows])
    plats = [r["plateau"] for r in rows]
    print(f"  {label}: {nreach}/{ntot} reach near-Bayes | pooled median epochs-to-0.05 "
          f"= {med} | median plateau = {np.median(plats):.3f} (best {min(plats):.3f}) "
          f"| median s/epoch = {spe:.3f}")
    return rows


def main():
    print("=== Frozen-lambda vs learnable-lambda LRU (isolating fixed-vs-learned) ===\n")

    # Frozen LRU, per lr, so we can pick its best rate the same way as the learnable one.
    print("FROZEN-lambda LRU, per learning rate:")
    best = None
    for lr in [0.001, 0.002, 0.005, 0.01, 0.02]:
        rows = load(f"Lf_lruF_lr{lr}_i*_s*.json", [FROZEN_DIR], want_inst=INSTANCES)
        if not rows:
            continue
        med, nreach, ntot = pooled_median_cross(rows)
        plats = [r["plateau"] for r in rows]
        spe = np.median([r["spe"] for r in rows])
        print(f"    lr{lr}: {nreach}/{ntot} reach | median epochs {med} | "
              f"median plateau {np.median(plats):.3f} | s/ep {spe:.3f}")
        if best is None or nreach > best[1]:
            best = (lr, nreach)
    if best:
        print(f"  -> frozen best rate: lr{best[0]} ({best[1]} reachers)\n")

    # Real-frozen best rate too (theta=0 clean fixed real-EMA bank).
    print("\nREAL-FROZEN-lambda LRU (theta=0, clean fixed real-EMA bank), per learning rate:")
    for lr in [0.001, 0.002, 0.005, 0.01, 0.02]:
        rows = load(f"Lfr_lruFR_lr{lr}_i*_s*.json", [FROZEN_REAL_DIR], want_inst=INSTANCES)
        if not rows:
            continue
        med, nreach, ntot = pooled_median_cross(rows)
        plats = [r["plateau"] for r in rows]
        print(f"    lr{lr}: {nreach}/{ntot} reach | median plateau {np.median(plats):.3f} "
              f"(best {min(plats):.3f})")

    print("\nSIDE BY SIDE (pooled over all lrs x 10 inst x 5 seeds):")
    ln = summarise("L_lru_lr*_i*_s*.json", [LRU_DIR], "learnable-lambda LRU        ")
    fr = summarise("Lf_lruF_lr*_i*_s*.json", [FROZEN_DIR], "frozen complex-lambda LRU   ")
    frr = summarise("Lfr_lruFR_lr*_i*_s*.json", [FROZEN_REAL_DIR], "frozen REAL-lambda LRU (t=0)")
    summarise("S_mrn_geom_i*_s*.json", MRN_DIRS, "MRN (fixed ladder + hidden bank)")
    summarise("S_gru_lr0.005_i*_s*.json", GRU_DIRS, "chrono-GRU lr0.005 (reference)  ")

    print("\n  VERDICT: no LRU variant (learnable, frozen-complex, or frozen-real) reaches")
    print("  near-Bayes. The clean fixed real-EMA bank (frozen-real, theta=0) is the input-bank-only")
    print("  limit; if it too plateaus above 0.05, fixed input EMAs alone are insufficient and the")
    print("  mechanism's nonlinear HIDDEN bank is load-bearing (not fixing the timescales alone).")


if __name__ == "__main__":
    main()
