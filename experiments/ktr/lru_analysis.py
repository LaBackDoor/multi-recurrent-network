"""Analyse the LRU baseline (blind-review finding 4): a fused, learnable,
same-family comparator for the MRN.

Two questions:
  (1) UPDATE EFFICIENCY. Is the ~4x update-efficiency advantage specific to the
      MRN's FIXED timescales, or does any diagonal-linear-recurrence family member
      (here the LRU, whose decays are chrono-initialised over the same [1, 2048]
      ladder but then LEARNED) get it too? We compare median epochs-to-near-Bayes
      (target eNMSE <= 0.05, held-10 crossing) per instance against the MRN (116)
      and the chrono-GRU (458).
  (2) WALL-CLOCK. The LRU recurrence is a time-invariant diagonal linear map, so it
      is computed with a parallel scan (FFT) rather than a Python timestep loop. We
      report its measured s/epoch against the MRN's ~12.3 s to show a same-family
      model can be wall-clock-cheap.

Run: PYTHONPATH=$(pwd) .venv/bin/python -m experiments.ktr.lru_analysis
"""
import glob
import json
import numpy as np

TARGET = 0.05
HELD = 10
INSTANCES = list(range(10))
LRU_DIR = "experiments/ktr/_lru/results"
# MRN / GRU learning-curve dirs (same as lcurve_analysis / trunc_analysis).
MRN_DIRS = ["experiments/ktr/_lcurve/results", "experiments/ktr/_expand/results"]
GRU_DIRS = ["experiments/ktr/_lrsweep/results", "experiments/ktr/_expand/results"]


def held_epoch(curve, target=TARGET, H=HELD):
    c = np.asarray(curve, float)
    for e in range(len(c)):
        if c[e] <= target and c[e:e + H].max() <= target:
            return e + 1
    return None


def load(pat, dirs, want_inst=None):
    """run -> dict(inst, seed, cross, plateau, s_per_epoch)."""
    out = []
    for rd in dirs:
        for f in glob.glob(f"{rd}/{pat}"):
            if "_cfg_" in f:
                continue
            r = json.load(open(f))
            inst = r.get("instance_idx")
            if want_inst is not None and inst not in want_inst:
                continue
            cur = r.get("val_enmse_curve")
            if not cur:
                continue
            ep_run = r.get("epochs_run") or len(cur)
            out.append(dict(inst=inst, seed=r.get("seed"), cross=held_epoch(cur),
                            plateau=float(min(cur)),
                            spe=r.get("wall_clock_s", 0) / max(1, ep_run)))
    return out


def per_instance(rows):
    """inst -> (median cross over reachers, reach count, n, median plateau)."""
    by = {}
    for r in rows:
        by.setdefault(r["inst"], []).append(r)
    out = {}
    for inst, rs in by.items():
        crosses = [r["cross"] for r in rs if r["cross"] is not None]
        out[inst] = dict(
            med_cross=(float(np.median(crosses)) if crosses else None),
            reach=len(crosses), n=len(rs),
            med_plateau=float(np.median([r["plateau"] for r in rs])))
    return out


def pooled_median_cross(rows):
    c = [r["cross"] for r in rows if r["cross"] is not None]
    return (float(np.median(c)) if c else None), len(c), len(rows)


def main():
    print("=== LRU baseline analysis (finding 4: fused, learnable, same-family) ===\n")

    # Which lr(s) present in the finals dir?
    lrs = sorted({json.load(open(f)).get("config", {}).get("lr")
                  for f in glob.glob(f"{LRU_DIR}/L_lru_*.json") if "_cfg_" not in f
                  and "config" in json.load(open(f))})
    print(f"LRU learning rates present: {lrs}\n")

    for lr in lrs:
        tag = f"lr{lr}"
        rows = load(f"L_lru_{tag}_i*_s*.json", [LRU_DIR], want_inst=INSTANCES)
        if not rows:
            continue
        med, nreach, ntot = pooled_median_cross(rows)
        spe = np.median([r["spe"] for r in rows])
        print(f"--- LRU {tag}: {ntot} runs, {nreach} reach near-Bayes, "
              f"pooled median epochs-to-0.05 = {med}, median s/epoch = {spe:.3f} ---")
        pi = per_instance(rows)
        for inst in INSTANCES:
            if inst in pi:
                d = pi[inst]
                print(f"    i{inst}: cross={d['med_cross']} reach={d['reach']}/{d['n']} "
                      f"plateau={d['med_plateau']:.3f}")
        print()

    # Reference: MRN and GRU pooled.
    mrn = load("S_mrn_geom_i*_s*.json", MRN_DIRS, want_inst=INSTANCES)
    gru = load("S_gru_lr0.005_i*_s*.json", GRU_DIRS, want_inst=INSTANCES)
    for name, rows in [("mrn_geom", mrn), ("gru(lr0.005)", gru)]:
        med, nr, nt = pooled_median_cross(rows)
        spe = np.median([r["spe"] for r in rows]) if rows else float("nan")
        print(f"REFERENCE {name}: pooled median epochs-to-0.05 = {med} "
              f"({nr}/{nt} reach), median s/epoch = {spe:.3f}")


if __name__ == "__main__":
    main()
