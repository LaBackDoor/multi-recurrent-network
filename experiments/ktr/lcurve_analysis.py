"""Analyse the learning-curve study -> sample-efficiency headline + capability-vs-speed.

Reads experiments/ktr/_lcurve/results/*.json (val_enmse_curve + lr_history per model/inst/seed).
Produces: (1) epochs-to-target ratios (mechanism vs GRU/LSTM), (2) asymptotic plateau per model
(does GRU reach the mechanism's floor?), (3) lr-anneal audit, (4) a paper figure
experiments/ktr/sample_efficiency.png.
"""
import os, json, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "experiments/ktr/_lcurve/results"
MODELS = ["mrn_geom", "gru", "lstm"]
COLORS = {"mrn_geom": "#1b7837", "gru": "#762a83", "lstm": "#e08214"}

curves = {m: [] for m in MODELS}   # list of np arrays (val-eNMSE per epoch)
lrs = {m: [] for m in MODELS}
for f in glob.glob(f"{RES}/S_*.json"):
    if "_cfg_" in f:
        continue
    r = json.load(open(f))
    m = r["model"]
    if m in curves and r.get("val_enmse_curve"):
        curves[m].append(np.asarray(r["val_enmse_curve"], float))
        if r.get("lr_history"):
            lrs[m].append(np.asarray(r["lr_history"], float))

def first_epoch_to(curve, target):
    idx = np.where(curve <= target)[0]
    return int(idx[0] + 1) if len(idx) else None   # 1-indexed epoch

def median_curve(clist, maxlen):
    """Median across runs at each epoch; runs shorter than maxlen hold their last (best) value."""
    M = np.full((len(clist), maxlen), np.nan)
    for i, c in enumerate(clist):
        M[i, :len(c)] = c[:maxlen]
        if len(c) < maxlen:
            M[i, len(c):] = c.min()   # after early-stop the model sits at its best
    return np.nanmedian(M, axis=0), np.nanpercentile(M, 25, axis=0), np.nanpercentile(M, 75, axis=0)

print(f"runs loaded: " + ", ".join(f"{m}={len(curves[m])}" for m in MODELS))
print(f"epochs_run (median): " + ", ".join(f"{m}={int(np.median([len(c) for c in curves[m]]))}" for m in MODELS if curves[m]))

# ---- plateau (asymptotic best eNMSE): capability-vs-speed ----
print("\n=== ASYMPTOTIC PLATEAU (best val-eNMSE per run, median±IQR) ===")
plateau = {}
for m in MODELS:
    if not curves[m]:
        continue
    best = np.array([c.min() for c in curves[m]])
    plateau[m] = np.median(best)
    print(f"  {m:9}: {np.median(best):.4f}  [{np.percentile(best,25):.4f}, {np.percentile(best,75):.4f}]")
if "mrn_geom" in plateau and "gru" in plateau:
    gap = plateau["gru"] - plateau["mrn_geom"]
    print(f"  -> GRU plateau − mrn_geom plateau = {gap:+.4f}  "
          f"({'CAPABILITY GAP (GRU never reaches the floor)' if gap > 0.01 else 'PURE SPEED (GRU reaches the mechanism floor)'})")

# ---- epochs-to-target ----
print("\n=== EPOCHS-TO-TARGET (median first epoch to reach target val-eNMSE; '-' = never) ===")
targets = [0.20, 0.15, 0.10, 0.07, 0.05, 0.04, 0.03]
print(f"{'target':>7} | " + " | ".join(f"{m:>9}" for m in MODELS) + " |  speedup(GRU/mrn)")
for t in targets:
    cells = {}
    for m in MODELS:
        ep = [first_epoch_to(c, t) for c in curves[m]]
        ep = [e for e in ep if e is not None]
        cells[m] = np.median(ep) if ep else None
    row = " | ".join(f"{('%.0f'%cells[m]) if cells[m] else '-':>9}" for m in MODELS)
    sp = (f"{cells['gru']/cells['mrn_geom']:.1f}x"
          if cells.get("gru") and cells.get("mrn_geom") else "-")
    print(f"{t:>7.2f} | {row} |  {sp}")

# ---- lr anneal audit (confound: did GRU's schedule actually reduce?) ----
print("\n=== LR ANNEAL AUDIT (did ReduceLROnPlateau fire? initial -> min lr) ===")
for m in MODELS:
    if lrs[m]:
        init = np.median([l[0] for l in lrs[m]]); mn = np.median([l.min() for l in lrs[m]])
        print(f"  {m:9}: {init:.1e} -> {mn:.1e}  ({'annealed x%d'%round(init/mn) if mn<init else 'NEVER reduced (confound risk)'})")

# ---- figure ----
maxlen = max(max((len(c) for c in curves[m]), default=1) for m in MODELS)
maxlen = min(maxlen, 1500)
fig, ax = plt.subplots(figsize=(7, 4.5))
for m in MODELS:
    if not curves[m]:
        continue
    med, lo, hi = median_curve(curves[m], maxlen)
    x = np.arange(1, maxlen + 1)
    ax.plot(x, med, color=COLORS[m], lw=2, label=f"{m} (plateau {plateau[m]:.3f})")
    ax.fill_between(x, lo, hi, color=COLORS[m], alpha=0.15)
ax.set_yscale("log"); ax.set_xscale("log")
ax.set_xlabel("training epoch"); ax.set_ylabel("val eNMSE (median, IQR band)")
ax.set_title("KT-R sample efficiency: convergence to near-Bayes (3 inst x 5 seeds)")
ax.axhline(0.05, ls="--", c="gray", lw=0.8); ax.text(1.2, 0.052, "0.05", color="gray", fontsize=8)
ax.legend(frameon=False, fontsize=9); ax.grid(True, which="both", alpha=0.2)
fig.tight_layout()
out = "experiments/ktr/sample_efficiency.png"
fig.savefig(out, dpi=140)
print(f"\nfigure -> {out}")
