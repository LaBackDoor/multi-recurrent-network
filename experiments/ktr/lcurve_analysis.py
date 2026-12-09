"""Analyse the learning-curve study -> HONEST sample-efficiency headline (supervisor-corrected).

Corrections applied vs the first pass:
  C1 (lr handicap): gru/lstm curves come from the full lr-grid sweep (experiments/ktr/_lrsweep);
      per model we pick the BEST lr (fastest median held-epochs to near-Bayes) so the baseline is
      un-handicapped. mrn_geom keeps its top-of-grid lr=0.02 (_lcurve) which is already its best.
  C2 (noise-dip / first-touch bias): epochs-to-target uses a NOISE-ROBUST "held-H" crossing
      (val must stay <= target for H=10 consecutive epochs), not the first lucky downspike.
  Wall-clock: report seconds-to-target too (the un-fused Python loop is ~130x slower/epoch), so
      the "fewer gradient updates" claim is never confused with a wall-clock speedup.
Outputs epochs- and wall-clock-to-target tables + experiments/ktr/sample_efficiency.png.
"""
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LCURVE = "experiments/ktr/_lcurve/results"      # mrn_geom (lr 0.02), inst0-2
LRSWEEP = "experiments/ktr/_lrsweep/results"     # gru/lstm x {0.005,0.01,0.02}, inst0-2
EXPAND = "experiments/ktr/_expand/results"       # N->10 (inst3-9) + low-lr {0.001,0.002} extension
MRN_DIRS = [LCURVE, EXPAND]
RNN_DIRS = [LRSWEEP, EXPAND]
LR_GRID = [0.001, 0.002, 0.005, 0.01, 0.02]
HELD = 10                                        # epochs a crossing must persist to count
NEAR_BAYES = 0.05
COLORS = {"mrn_geom": "#1b7837", "gru": "#762a83", "lstm": "#e08214"}

def load_curves(pat, results_dirs):
    if isinstance(results_dirs, str):
        results_dirs = [results_dirs]
    out = {}
    for rd in results_dirs:
        for f in glob.glob(f"{rd}/{pat}"):
            if "_cfg_" in f:
                continue
            r = json.load(open(f))
            if r.get("val_enmse_curve"):
                spe = (r["wall_clock_s"] / r["epochs_run"]) if r.get("epochs_run") else np.nan
                out[r["run_id"]] = (np.asarray(r["val_enmse_curve"], float), spe)
    return out

def held_epoch_to(curve, target, H=HELD):
    """First epoch (1-indexed) where val stays <= target for H consecutive epochs
    (or to the end of a converged run). Robust to single-epoch noise dips."""
    n = len(curve)
    for e in range(n):
        if curve[e] <= target:
            win = curve[e:e + H]
            if win.max() <= target:          # holds for the next H (or all remaining) epochs
                return e + 1
    return None

# --- mrn_geom (lr 0.02) ---
mrn = load_curves("S_mrn_geom_i*_s*.json", MRN_DIRS)
mrn_curves = [c for c, _ in mrn.values()]
mrn_spe = np.nanmedian([s for _, s in mrn.values()])

# --- gru/lstm: pick best lr per model, REACH-AWARE (anti-survivorship) ---
# A median-epochs computed over only the runs that reached the target is survivorship-
# biased when reach<50% (a lucky-fast subset looks fast because the slow runs are excluded).
# So we pick the lr with the HIGHEST reach-rate at near-Bayes (tie-break: fewest epochs).
# This is also the baseline-favorable *plateau* lr, so the resulting speed ratio is the
# most conservative honest claim: mrn wins even against the baseline's best-reaching lr.
best = {}
print("=== PER-LR baseline sweep (reach-rate & median held-epochs to near-Bayes) ===")
for model in ["gru", "lstm"]:
    per_lr = {}
    for lr in LR_GRID:
        runs = load_curves(f"S_{model}_lr{lr}_i*_s*.json", RNN_DIRS)
        if len(runs) < 15:
            continue
        curves_l = [c for c, _ in runs.values()]
        ep = [held_epoch_to(c, NEAR_BAYES) for c in curves_l]
        ep = [e for e in ep if e is not None]
        med = np.median(ep) if ep else np.inf
        plat = np.median([c.min() for c in curves_l])
        per_lr[lr] = (med, curves_l, np.nanmedian([s for _, s in runs.values()]), len(ep), plat)
    if per_lr:
        # Un-handicap the baseline: give it its FASTEST lr among those that
        # reach the target RELIABLY (>=50% of runs), so the fast median is not a
        # survivorship artifact. Picking highest-reach alone (the N=3 proxy) can
        # select a slow-but-steady lr at N=10 and INFLATE the ratio in the
        # mechanism's favor; the conservative, baseline-favorable choice is the
        # fastest lr the baseline can reliably reach. (At N=3 these coincided.)
        RELIABLE = 0.5
        reliable = {k: v for k, v in per_lr.items()
                    if v[0] != np.inf and v[3] >= RELIABLE * len(v[1])}
        pool = reliable or per_lr
        blr = min(pool, key=lambda k: pool[k][0])   # fastest median held-epochs
        best[model] = (blr, per_lr[blr][1], per_lr[blr][2])
        for lr in sorted(per_lr):
            m_, _, _, n_, p_ = per_lr[lr]
            mark = " <-selected" if lr == blr else ""
            print(f"  {model} lr{lr}: reach {n_:2}/15  med_ep={('%.0f'%m_) if m_!=np.inf else '-':>5}  "
                  f"plateau={p_:.4f}{mark}")

curves = {"mrn_geom": mrn_curves, "gru": best["gru"][1], "lstm": best["lstm"][1]}
spe = {"mrn_geom": mrn_spe, "gru": best["gru"][2], "lstm": best["lstm"][2]}
lrs = {"mrn_geom": 0.02, "gru": best["gru"][0], "lstm": best["lstm"][0]}
print(f"\nselected lrs (reach-aware): {lrs}")
print(f"per-epoch wall-clock (s): " + ", ".join(f"{m}={spe[m]:.2f}" for m in curves)
      + f"  (mrn is ~{spe['mrn_geom']/spe['gru']:.0f}x slower/epoch than GRU)")

# --- plateaus ---
print("\n=== ASYMPTOTIC PLATEAU (best val-eNMSE, median[IQR]) ===")
plateau = {}
for m in curves:
    b = np.array([c.min() for c in curves[m]]); plateau[m] = np.median(b)
    print(f"  {m:9}: {np.median(b):.4f} [{np.percentile(b,25):.4f}, {np.percentile(b,75):.4f}]")

# --- epochs- and wall-clock-to-target (held-H, robust) ---
print(f"\n=== HELD-{HELD} EPOCHS-to-target and WALL-CLOCK-to-target (median; n=reachers) ===")
print(f"{'target':>7} | {'mrn ep':>10} {'gru ep':>10} {'ep x':>5} | {'mrn s':>7} {'gru s':>7} {'wall':>16}")
for t in [0.10, 0.07, 0.05, 0.04, 0.03]:
    cell = {}
    for m in curves:
        ep = [held_epoch_to(c, t) for c in curves[m]]
        ep = [e for e in ep if e is not None]
        cell[m] = (np.median(ep), len(ep)) if ep else (None, 0)
    epx = f"{cell['gru'][0]/cell['mrn_geom'][0]:.1f}x" if cell['gru'][0] and cell['mrn_geom'][0] else "-"
    mw = cell['mrn_geom'][0]*spe['mrn_geom'] if cell['mrn_geom'][0] else None
    gw = cell['gru'][0]*spe['gru'] if cell['gru'][0] else None
    wall = f"GRU {mw/gw:.0f}x faster" if mw and gw else "-"
    def fmt(x): return f"{x[0]:.0f}(n{x[1]})" if x[0] else "-"
    print(f"{t:>7.2f} | {fmt(cell['mrn_geom']):>10} {fmt(cell['gru']):>10} {epx:>5} | "
          f"{mw or 0:7.0f} {gw or 0:7.0f} {wall:>16}")

# --- figure ---
maxlen = min(max(max((len(c) for c in curves[m]), default=1) for m in curves), 1600)
def med_band(clist, L):
    M = np.full((len(clist), L), np.nan)
    for i, c in enumerate(clist):
        M[i, :len(c)] = c[:L]
        if len(c) < L: M[i, len(c):] = c.min()
    return np.nanmedian(M, 0), np.nanpercentile(M, 25, 0), np.nanpercentile(M, 75, 0)
fig, ax = plt.subplots(figsize=(7, 4.5))
for m in ["mrn_geom", "gru", "lstm"]:
    med, lo, hi = med_band(curves[m], maxlen); x = np.arange(1, maxlen + 1)
    ax.plot(x, med, color=COLORS[m], lw=2, label=f"{m} (lr {lrs[m]}, plateau {plateau[m]:.3f})")
    ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.15)
ax.set_yscale("log"); ax.set_xscale("log")
ax.set_xlabel("training epoch (log scale)"); ax.set_ylabel("val eNMSE (median, IQR)")
ax.set_title("KT-R update efficiency (best-lr baselines, held-10; 10 inst x 5 seeds)")
ax.axhline(NEAR_BAYES, ls="--", c="gray", lw=0.8); ax.text(1.2, NEAR_BAYES*1.05, "0.05", color="gray", fontsize=8)
ax.legend(frameon=False, fontsize=8); ax.grid(True, which="both", alpha=0.2)
fig.tight_layout(); fig.savefig("experiments/ktr/sample_efficiency.png", dpi=140)
import os as _os
if _os.path.isdir("paper/figures"):
    fig.savefig("paper/figures/sample_efficiency.pdf")   # vector, used by the paper
    print("figure -> paper/figures/sample_efficiency.pdf")
print("\nfigure -> experiments/ktr/sample_efficiency.png")
