"""GRU capacity/state sweep analysis: does a wider, higher-state GRU close the update gap?

For each GRU width (H=64/128/256, i.e. 2.5x/10x the mechanism's params and state up to the
mechanism's ~200-300 traces), pick the fastest-majority-reaching lr and report the median
held-10 epochs-to-near-Bayes on instances 0-4, beside the mechanism's mrn_geom on the same
instances. If even the state-matched GRU needs many more epochs than mrn_geom's ~116, "just
use a bigger GRU" does not explain the update-efficiency advantage (review round 4).

Run: PYTHONPATH=$(pwd) .venv/bin/python -m experiments.ktr.gru_width_analysis
"""
import glob
import json

import numpy as np

GW = "experiments/ktr/_gruwidth/results"
MRN_DIRS = ["experiments/ktr/_lcurve/results", "experiments/ktr/_expand/results"]
LRTAG = {0.005: "p005", 0.01: "p01"}
HELD = 10
NEAR_BAYES = 0.05
INSTS = set(range(5))


def held_epoch_to(curve, target=NEAR_BAYES, H=HELD):
    c = np.asarray(curve, float)
    for e in range(len(c)):
        if c[e] <= target and c[e:e + H].max() <= target:
            return e + 1
    return None


def load(pat, dirs):
    if isinstance(dirs, str):
        dirs = [dirs]
    out = []
    for d in dirs:
        for f in glob.glob(f"{d}/{pat}"):
            if "_cfg_" in f:
                continue
            r = json.load(open(f))
            if r.get("instance_idx") not in INSTS:
                continue
            c = r.get("val_enmse_curve")
            if c:
                out.append(dict(inst=r["instance_idx"], cross=held_epoch_to(c),
                                plateau=float(min(c)), n_params=r.get("n_params")))
    return out


def summ(rows):
    crosses = [r["cross"] for r in rows if r["cross"] is not None]
    plats = [r["plateau"] for r in rows]
    med = float(np.median(crosses)) if crosses else None
    return med, len(crosses), len(rows), float(np.median(plats)) if plats else None, \
        (rows[0]["n_params"] if rows else None)


def main():
    print("=== GRU width/state sweep vs the mechanism (instances 0-4, EMA family) ===\n")
    # mechanism reference on the same 5 instances
    mrn = load("S_mrn_geom_i*_s*.json", MRN_DIRS)
    m_med, m_reach, m_n, m_plat, m_par = summ(mrn)
    print(f"mrn_geom (H16, ~5k):  median {m_med} ep to near-Bayes  reach {m_reach}/{m_n}  "
          f"plateau {m_plat:.3f}  params {m_par}\n")
    print(f"{'GRU width':>10} {'params':>8} {'best lr':>8} {'med ep':>7} {'reach':>7} {'plateau':>8} {'vs mrn':>8}")
    for H in [64, 128, 256]:
        best = None
        for lr in [0.005, 0.01]:
            rows = load(f"GW_gru_h{H}_lr{LRTAG[lr]}_i*_s*.json", GW)
            if not rows:
                continue
            med, reach, n, plat, par = summ(rows)
            reliable = med is not None and reach >= 0.5 * n
            key = (med if med is not None else 1e9)
            if best is None or (reliable and key < best[1]) or (best[2] is False and reliable):
                best = (lr, key, reliable, med, reach, n, plat, par)
        if best is None:
            print(f"{H:>10} {'--':>8} {'--':>8} {'(no results yet)':>7}")
            continue
        lr, _, _, med, reach, n, plat, par = best
        ratio = f"{med/m_med:.1f}x" if med and m_med else "-"
        meds = f"{med:.0f}" if med is not None else "-"
        print(f"{H:>10} {par or '?':>8} {lr:>8} {meds:>7} {reach:>4}/{n:<2} {plat:>8.3f} {ratio:>8}")
    print("\n(mrn_geom faster => the update advantage is not explained by GRU state volume;"
          "\n mechanism reaches near-Bayes in ~116 ep on all 10 instances.)")


if __name__ == "__main__":
    main()
