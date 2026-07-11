"""KT-R report assembly: load runs, evaluate the hierarchical gate, emit GO/PIVOT.

Per (model, instance) we seed-average the per-sequence eNMSE (the 256 independent
sequences are the statistical units; the 5 model seeds are averaged to damp init
noise) and the validation MSE. The per-instance champion is the claimant with the
lowest seed-mean validation MSE; Gate M/K then run on the seed-averaged per-sequence
eNMSE (spec §2). Tier-S results feed Gate M; tier-M results feed Gate K.
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from bench.stats.synth import aggregate_gate, gate_K_instance, gate_M_instance

CLAIMANTS = ["mrn_geom", "mrn_mlp_geom", "mrkan_geom"]
GATE_BASELINES = ["gru", "lstm", "esn"]
STRUCTURAL = ["tcn", "window_linear"]


def load_results(results_dir: str) -> Dict[str, Tuple[dict, np.ndarray]]:
    out = {}
    for jf in glob.glob(os.path.join(results_dir, "*.json")):
        rid = os.path.basename(jf)[:-5]
        with open(jf) as f:
            res = json.load(f)
        per = np.load(os.path.join(results_dir, f"{rid}.per_seq.npy"))
        out[rid] = (res, per)
    return out


def _group(results):
    g = defaultdict(dict)
    for res, per in results.values():
        g[(res["model"], res["instance_idx"])][res["seed"]] = (res, per)
    return g


def _seed_avg(byseed):
    pers = np.stack([per for _, per in byseed.values()])
    vals = [res["best_val_mse"] for res, _ in byseed.values()]
    m = pers.mean(0)
    return m, float(np.mean(vals)), float(m.mean())


def evaluate_gate_M(results, instances, floors, *, margin=0.05, comp_margin=0.04):
    """Per-instance Gate M + aggregate. floors: {instance -> floor_window_optimal}."""
    grouped = _group(results)
    per_instance = []
    table = {}  # (model, instance) -> mean eNMSE
    for inst in instances:
        perseq, val = {}, {}
        for model in CLAIMANTS + GATE_BASELINES + STRUCTURAL:
            if (model, inst) in grouped:
                m, v, e = _seed_avg(grouped[(model, inst)])
                perseq[model], val[model] = m, v
                table[(model, inst)] = e
        claimants = [c for c in CLAIMANTS if c in val]
        if not claimants or not any(b in perseq for b in GATE_BASELINES):
            continue
        champ = min(claimants, key=lambda c: val[c])
        baselines = {b: perseq[b] for b in GATE_BASELINES if b in perseq}
        gm = gate_M_instance(perseq[champ], baselines, floors[inst],
                             margin=margin, comp_margin=comp_margin)
        gm.update(instance=inst, champion=champ)
        per_instance.append(gm)
    return per_instance, aggregate_gate(per_instance), table


def evaluate_gate_K(results, instances, *, margin=0.05):
    """Gate K at tier-M: MR-KAN vs the MLP-readout control."""
    grouped = _group(results)
    per_instance = []
    for inst in instances:
        if ("mrkan_geom", inst) not in grouped or ("mrn_mlp_geom", inst) not in grouped:
            continue
        mk, _, _ = _seed_avg(grouped[("mrkan_geom", inst)])
        mlp, _, _ = _seed_avg(grouped[("mrn_mlp_geom", inst)])
        gk = gate_K_instance(mk, mlp, margin=margin)
        gk["instance"] = inst
        per_instance.append(gk)
    return per_instance, aggregate_gate(per_instance)


def go_pivot(gate_M_agg: dict, gate_K_agg: dict, floor_cleared_by_window: bool) -> str:
    """The pre-registered decision (spec §8.1)."""
    if gate_M_agg["passed"] and gate_K_agg.get("passed"):
        return "GO -> stage-d with MR-KAN champion (mechanism + spline readout)."
    if gate_M_agg["passed"]:
        return "GO -> stage-d with MRN/MRN+MLP champion; KAN demoted (M and not K: sluggish-memory revival)."
    if floor_cleared_by_window:
        return "PIVOT: mechanism adds nothing over generic gating in-bias -> kill mechanism-forward program; salvage methods paper."
    return "PIVOT (bounded salvage): mechanism cannot exploit beyond-window info at all -> one diagnostic cycle, then terminal."


def render_report(tierS, tierK, instances, floors, *, copy_control=None, coverage=None) -> str:
    """Assemble the markdown GO/PIVOT report."""
    per_M, agg_M, table = evaluate_gate_M(tierS, instances, floors)
    per_K, agg_K = evaluate_gate_K(tierK, instances)
    lines = ["# KT-R Report", "", "## Per-instance eNMSE (seed-averaged; lower is better)", ""]
    header = "| model | " + " | ".join(f"inst {i}" for i in instances) + " |"
    lines += [header, "|" + "---|" * (len(instances) + 1)]
    for model in CLAIMANTS + GATE_BASELINES + STRUCTURAL:
        row = [model] + [f"{table.get((model, i), float('nan')):.3f}" for i in instances]
        lines.append("| " + " | ".join(row) + " |")
    lines += ["| **floor_opt** | " + " | ".join(f"{floors[i]:.3f}" for i in instances) + " |", ""]
    lines.append("## Gate M (kill gate, tier-S)")
    for gm in per_M:
        lines.append(f"- inst {gm['instance']}: champion **{gm['champion']}** eNMSE={gm['champ_enmse']:.3f} "
                     f"(bar {gm['comp_bar']:.3f}) competence={'OK' if gm['competence_ok'] else 'FAIL'} "
                     f"passed={gm['passed']} opposite={gm['any_opposite']}")
    lines.append(f"- **aggregate: {'PASS' if agg_M['passed'] else 'FAIL'}** "
                 f"({agg_M['n_won']}/{agg_M['n_instances']} instances, opposite={agg_M['any_opposite']})")
    lines += ["", "## Gate K (readout, tier-M)"]
    for gk in per_K:
        lines.append(f"- inst {gk['instance']}: MR-KAN vs MLP mean_diff={gk['mean_diff']:.3f} "
                     f"p={gk['p']:.3g} passed={gk['passed']}")
    lines.append(f"- **aggregate: {'PASS' if agg_K['passed'] else 'FAIL'}** ({agg_K['n_won']}/{agg_K['n_instances']})")
    if copy_control is not None:
        lines += ["", "## Copy control (predicted MR-KAN loss)", f"- {copy_control}"]
    if coverage is not None:
        lines += ["", "## Coverage curve", f"- {coverage}"]
    lines += ["", "## Decision (pre-registered GO/PIVOT)",
              go_pivot(agg_M, agg_K, floor_cleared_by_window=True)]
    return "\n".join(lines)
