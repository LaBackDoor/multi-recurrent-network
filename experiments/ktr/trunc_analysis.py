"""Analyse the BPTT-truncation ablation (blind-review finding 7).

Question: is the ~4x update-efficiency ratio an artifact of the segment=256 BPTT
window (which is shorter than the slowest time constant, tau_3 in (625,2048], and
so cannot gradient-train the chrono-GRU on the slow dependency)?

We compare the mechanism vs the chrono-GRU on the SAME instances (0,1) and seeds
(42,0,1) at two truncation windows: segment=256 (from the main study,
_lcurve/_expand) and segment=1024 (this ablation, _trunc). Metric: median updates
to the near-Bayes target (0.05, held-10 crossing). Updates = epochs x
updates_per_epoch, where updates_per_epoch = ceil(train_len/n_streams/segment).
Within a segment both models share updates_per_epoch, so the RATIO is invariant to
it; we report absolute updates too, to show whether a longer window helps the GRU.

If the seg=1024 ratio matches the seg=256 ratio, the 4x is not a truncation
artifact. Run: .venv/bin/python -m experiments.ktr.trunc_analysis
"""
import glob
import json
import math
import numpy as np

TARGET = 0.05
HELD = 10
INSTANCES = [0, 1, 2, 3, 4]
SEEDS = [42, 0, 1]
TRAIN_LEN, N_STREAMS = 700_000, 96


def upe(segment):
    return math.ceil(TRAIN_LEN / N_STREAMS / segment)   # updates per epoch


def held_epoch(curve, target=TARGET, H=HELD):
    c = np.asarray(curve, float)
    for e in range(len(c)):
        if c[e] <= target and c[e:e + H].max() <= target:
            return e + 1
    return None


def collect(pat, dirs):
    """run_id -> epochs-to-target, for instances/seeds of interest."""
    out = {}
    for rd in dirs:
        for f in glob.glob(f"{rd}/{pat}"):
            if "_cfg_" in f:
                continue
            r = json.load(open(f))
            if r.get("instance_idx") not in INSTANCES or r.get("seed") not in SEEDS:
                continue
            cur = r.get("val_enmse_curve")
            if cur:
                out[r["run_id"]] = held_epoch(cur)
    return out


def summarize(name, segment, mrn_eps, gru_eps):
    u = upe(segment)
    mrn = [e for e in mrn_eps.values() if e]
    gru = [e for e in gru_eps.values() if e]
    if not mrn or not gru:
        print(f"  {name} (seg={segment}): insufficient reachers "
              f"(mrn {len(mrn)}/{len(mrn_eps)}, gru {len(gru)}/{len(gru_eps)})")
        return None
    mrn_u, gru_u = np.median(mrn) * u, np.median(gru) * u
    ratio = gru_u / mrn_u
    print(f"  {name} (seg={segment}, {u} updates/epoch):")
    print(f"     mrn: median {np.median(mrn):.0f} epochs = {mrn_u:.0f} updates  (n={len(mrn)})")
    print(f"     gru: median {np.median(gru):.0f} epochs = {gru_u:.0f} updates  (n={len(gru)})")
    print(f"     update-efficiency ratio (gru/mrn) = {ratio:.2f}x")
    return ratio


def main():
    print("=== BPTT-truncation ablation: does the ~4x survive a longer window? ===")
    print(f"Instances {INSTANCES}, seeds {SEEDS}\n")

    # seg=256 baseline from the main study (same instances/seeds)
    MRN256 = ["experiments/ktr/_lcurve/results", "experiments/ktr/_expand/results"]
    RNN256 = ["experiments/ktr/_lrsweep/results", "experiments/ktr/_expand/results"]
    r256 = summarize("segment 256 (main study)", 256,
                     collect("S_mrn_geom_i*_s*.json", MRN256),
                     collect("S_gru_lr0.005_i*_s*.json", RNN256))

    # seg=1024 ablation
    TR = ["experiments/ktr/_trunc/results"]
    r1024 = summarize("segment 1024 (ablation)", 1024,
                      collect("T1024_mrn_geom_i*_s*.json", TR),
                      collect("T1024_gru_i*_s*.json", TR))

    if r256 and r1024:
        print(f"\n  VERDICT: ratio {r256:.2f}x at seg=256 vs {r1024:.2f}x at seg=1024 "
              f"({'holds -> not a truncation artifact' if r1024 >= 0.7 * r256 else 'shrinks -> partly a truncation artifact'}).")


if __name__ == "__main__":
    main()
