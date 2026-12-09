"""24-asset RV panel analysis for the paper (blind-review ask #2 + finding 1/11/13).

Computes, on all admitted assets with results present, exactly the quantities the
paper reports, anchoring non-inferiority to har_log_roll (the \\harlog incumbent) and
fixing the champion to the linear-readout MRN (mrn_geom, the paper's primary):

  * per-asset test QLIKE (mean +- seed sd) for mrn_geom / gru / lstm / har_log_roll / persistence
  * NON-INFERIORITY mrn_geom vs har_log_roll: delta = max(0.05*QLIKE_val_HAR, 2*sigma_seed),
    CI-upper, which ARM binds, pass/fail, and whether any pass relies only on the floor arm
  * BEAT-RNN: Diebold-Mariano mrn_geom vs gru and vs lstm, per asset, Holm-corrected across
    the panel of assets (per baseline)
  * HAR beats persistence count (task-nontrivial check)

Run: PYTHONPATH=$(pwd) .venv/bin/python -m experiments.rv.panel_analysis
"""
import glob
import json

import numpy as np

from bench.stats.real import default_max_lag
from bench.stats.synth import holm
from bench.stats.tests import diebold_mariano, noninferiority
from experiments.rv.config import full_panel_assets
from experiments.rv.report import _align, load_results

RESULTS = "experiments/rv/_run/results"
HAR = "har_log_roll"      # the \harlog incumbent (paper's tab:rv row)
CH = "mrn_geom"           # primary linear-readout MRN
ALPHA = 0.05


def scan_divergent_seeds(models=("mrn_geom", "gru", "lstm", "mrkan_geom"), factor=2.0):
    """Flag (model, asset, seed) runs whose test QLIKE is > factor x the median of the
    asset's other seeds: optimization divergences under the single panel-wide lr."""
    flagged = []
    for m in models:
        by_asset = {}
        for f in glob.glob(f"{RESULTS}/S_{m}_*_s*.json"):
            if "_cfg" in f:
                continue
            r = json.load(open(f))
            by_asset.setdefault(r["asset"], []).append((r.get("seed"), float(r["qlike"])))
        for a, sq in by_asset.items():
            if len(sq) < 3:
                continue
            qs = np.array([q for _, q in sq])
            med = float(np.median(qs))
            for s, q in sq:
                if med > 0 and q > factor * med:
                    flagged.append((m, a, s, round(q, 4), round(med, 4)))
    return flagged


def main():
    agg = load_results(RESULTS)
    assets = [a for a in full_panel_assets() if (CH, a) in agg and (HAR, a) in agg]
    print(f"=== 24-asset RV panel analysis: {len(assets)} assets with {CH}+{HAR} present ===\n")

    ni_rows, gru_p, lstm_p, har_beats_pers = [], [], [], 0
    for a in assets:
        ca, ha = agg[(CH, a)], agg[(HAR, a)]
        se_a, se_b, common = _align(ca, ha)
        ml = default_max_lag(len(common), 1)
        arm5, armf = 0.05 * ha["val_qlike"], 2.0 * ca["qlike_std"]
        delta = max(arm5, armf)
        ni = noninferiority(se_a, se_b, delta, ml)
        ni_rows.append(dict(asset=a, delta=delta, ci=ni["ci_upper"], passes=bool(ni["passes"]),
                            binds=("5pct_val" if arm5 >= armf else "floor"), arm5=arm5, armf=armf,
                            mrn=ca["qlike"], mrn_sd=ca["qlike_std"], har=ha["qlike"],
                            diff=ca["qlike"] - ha["qlike"]))
        for base, plist in [("gru", gru_p), ("lstm", lstm_p)]:
            if (base, a) in agg:
                sa, sb, cm = _align(ca, agg[(base, a)])
                dm = diebold_mariano(sa, sb, default_max_lag(len(cm), 1))
                plist.append((a, dm["mean_diff"], dm["p_one_sided"]))
        if ("persistence", a) in agg:
            sh, sp, cp = _align(ha, agg[("persistence", a)])
            dmh = diebold_mariano(sh, sp, default_max_lag(len(cp), 1))
            if dmh["mean_diff"] < 0 and dmh["p_one_sided"] < ALPHA:
                har_beats_pers += 1

    n_ni = sum(r["passes"] for r in ni_rows)
    n_floor = sum(1 for r in ni_rows if r["binds"] == "floor")
    floor_only = sum(1 for r in ni_rows if r["passes"] and r["binds"] == "floor" and r["ci"] > r["arm5"])
    print(f"NON-INFERIORITY ({CH} vs {HAR}): {n_ni}/{len(ni_rows)} pass")
    print(f"  arm binding: 5%-of-validation on {len(ni_rows) - n_floor}/{len(ni_rows)}, "
          f"2-sigma floor on {n_floor}/{len(ni_rows)}")
    print(f"  passes relying ONLY on the floor arm (ci>arm5 & floor binds): {floor_only}\n")

    for base, plist in [("gru", gru_p), ("lstm", lstm_p)]:
        praw = [p if md < 0 else 1.0 for (a, md, p) in plist]
        rej = holm(praw, ALPHA)
        n_raw = sum(1 for (a, md, p) in plist if md < 0 and p < ALPHA)
        n_better = sum(1 for (a, md, p) in plist if md < 0)
        print(f"BEAT {base}: {CH} numerically better on {n_better}/{len(plist)}; "
              f"significant raw {n_raw}/{len(plist)}; after Holm {sum(rej)}/{len(plist)}")
    print(f"\nHAR beats persistence: {har_beats_pers}/{len(assets)} (task non-trivial)\n")

    div = scan_divergent_seeds()
    print(f"DIVERGENT (model,asset,seed) runs (test QLIKE > 2x asset seed-median): {len(div)}")
    for m, a, s, q, med in div:
        print(f"  {m} {a} seed{s}: qlike={q} (median {med})")
    print()

    gp = {a: (md, p) for a, md, p in gru_p}
    lp = {a: (md, p) for a, md, p in lstm_p}
    print("asset      mrn      sd      har      diff     gru_p   lstm_p   delta    ci      NI  arm")
    for r in ni_rows:
        a = r["asset"]
        print(f"{a:9s} {r['mrn']:.4f} {r['mrn_sd']:.4f} {r['har']:.4f} {r['diff']:+.4f} "
              f"{gp.get(a,(0,9))[1]:.3f}  {lp.get(a,(0,9))[1]:.3f}  {r['delta']:.4f}  {r['ci']:.4f}  "
              f"{'Y' if r['passes'] else 'N'}  {r['binds']}")


if __name__ == "__main__":
    main()
