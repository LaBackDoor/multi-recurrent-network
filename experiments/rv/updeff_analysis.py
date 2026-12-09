"""Analyse the RV update-efficiency rerun (blind-review finding 8).

Question: on real data, does the multi-timescale memory also reach its plateau in
fewer gradient updates than the chrono-GRU (as it does ~4x on synthetic KT-R)?

For each asset we set a SHARED validation-MSE bar equal to the weaker model's
plateau (the higher of the two models' median best val MSE), so both models can
reach it, then measure median epochs-to-bar for each (mirroring KT-R's
time-to-equal-performance). Ratio = gru_epochs / mrn_epochs; >1 means the
mechanism is update-efficient on real data too. RV has ~29 updates/epoch at
segment=256 exactly as in the finals, so epochs and updates scale identically
here and the ratio is directly comparable to the synthetic headline.

Run: .venv/bin/python -m experiments.rv.updeff_analysis
"""
import glob
import json
import os
from collections import defaultdict
from statistics import median

RES = "experiments/rv/_updeff/results"
MODELS = ["mrn_geom", "gru"]
ASSET_TAG = {"SPX": ".SPX", "DJI": ".DJI", "FTSE": ".FTSE", "GDAXI": ".GDAXI"}


def load():
    by = defaultdict(dict)  # (model, asset) -> {seed: curve}
    for f in sorted(glob.glob(os.path.join(RES, "S_*.json"))):
        if "_cfg_" in f:
            continue
        d = json.load(open(f))
        cur = d.get("val_mse_curve")
        if cur:
            by[(d["model"], d["asset"])][d["seed"]] = cur
    return by


def epoch_to(curve, bar):
    for e, v in enumerate(curve):
        if v <= bar:
            return e + 1
    return None


def main():
    by = load()
    assets = sorted({a for (_, a) in by})
    print(f"=== RV update efficiency (dir={RES}) ===\n")
    faster = 0
    ratios = []
    for a in assets:
        mrn = by.get(("mrn_geom", a), {})
        gru = by.get(("gru", a), {})
        if not mrn or not gru:
            print(f"  {a}: missing ({len(mrn)} mrn, {len(gru)} gru)")
            continue
        mrn_best = median([min(c) for c in mrn.values()])
        gru_best = median([min(c) for c in gru.values()])
        bar = max(mrn_best, gru_best)              # weaker plateau: both reach it
        mrn_ep = [e for c in mrn.values() if (e := epoch_to(c, bar))]
        gru_ep = [e for c in gru.values() if (e := epoch_to(c, bar))]
        if not mrn_ep or not gru_ep:
            print(f"  {a}: bar unreached")
            continue
        me, ge = median(mrn_ep), median(gru_ep)
        r = ge / me if me else float("inf")
        ratios.append(r)
        faster += me < ge
        print(f"  {a}: bar={bar:.4f}  mrn_best={mrn_best:.4f} gru_best={gru_best:.4f} | "
              f"epochs-to-bar mrn={me:.0f} gru={ge:.0f}  ratio={r:.2f}x "
              f"({'MRN faster' if me < ge else 'GRU faster/tie'})")
    if ratios:
        print(f"\n  MRN faster to the shared bar on {faster}/{len(ratios)} assets; "
              f"median ratio {median(ratios):.2f}x")
        print("  (synthetic KT-R headline for reference: ~3.9x fewer updates)")


if __name__ == "__main__":
    main()
