"""KT-R synthetic-task statistics + gate evaluation (spec §2, §7).

On the synthetic we buy independence instead of modelling dependence: test on >=256
INDEPENDENT sequences, take each sequence's mean SE -> eNMSE, and compare models with
a paired t-test (Wilcoxon as a robustness check) across sequences. No DM/HAC, no
max_lag (that is reserved for stage d, where there is one historical series).

The gate is hierarchical (spec §2):
- Gate M (KILL): the champion must beat EACH of {GRU-chrono, LSTM-chrono, ESN} by
  >= `margin` eNMSE, Holm-significant across the 3, AND clear the beyond-window
  competence bar (champion eNMSE <= floor_window_optimal - `comp_margin`), on >=2/3
  instances with 0/3 significant-opposite.
- Gate K (secondary): MR-KAN vs the MLP-readout control at tier-M, same rule.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats


def paired_test(a: Sequence[float], b: Sequence[float]) -> dict:
    """Paired comparison of per-sequence eNMSE. mean_diff = mean(a - b) (>0 => a worse).

    t/p from the paired t-test; wilcoxon_p as a distribution-free robustness check.
    Because eNMSE is an affine transform of MSE with a shared denominator, this is
    identical to the paired test on raw SE (the constants cancel)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = a - b
    t, p = stats.ttest_rel(a, b)
    try:
        _, wp = stats.wilcoxon(d)
    except ValueError:  # all-zero differences
        wp = 1.0
    return {"t": float(t), "p": float(p), "wilcoxon_p": float(wp), "mean_diff": float(d.mean())}


def holm(pvalues: Sequence[float], alpha: float = 0.05) -> List[bool]:
    """Holm-Bonferroni step-down. Returns a reject mask aligned to `pvalues`."""
    p = list(pvalues)
    m = len(p)
    order = sorted(range(m), key=lambda i: p[i])
    reject = [False] * m
    for k, idx in enumerate(order):
        if p[idx] <= alpha / (m - k):
            reject[idx] = True
        else:
            break  # step-down: stop at the first non-rejection
    return reject


def gate_M_instance(
    champion: Sequence[float],
    baselines: Dict[str, Sequence[float]],
    floor_window_optimal: float,
    *,
    margin: float = 0.05,
    comp_margin: float = 0.04,
    alpha: float = 0.05,
) -> dict:
    """Evaluate Gate M on ONE instance (spec §2 conditions 1-3).

    `champion` / `baselines[*]`: per-sequence eNMSE arrays (lower is better).
    Passes iff the champion beats ALL baselines (Holm-significant AND mean margin
    >= `margin`), clears competence (mean eNMSE <= floor - comp_margin), and no
    baseline significantly beats it.
    """
    names = list(baselines)
    tests = {n: paired_test(baselines[n], champion) for n in names}  # base - champ
    reject = holm([tests[n]["p"] for n in names], alpha)
    per = {}
    all_beat = True
    any_opposite = False
    for i, n in enumerate(names):
        d = tests[n]["mean_diff"]  # >0 => baseline worse => champion better
        sig = reject[i]
        beats = bool(sig and d >= margin)
        opposite = bool(sig and d < 0)
        per[n] = {"mean_diff": d, "p": tests[n]["p"], "sig": sig,
                  "margin_ok": d >= margin, "beats": beats, "opposite": opposite}
        all_beat = all_beat and beats
        any_opposite = any_opposite or opposite
    champ_enmse = float(np.mean(champion))
    competence_ok = champ_enmse <= floor_window_optimal - comp_margin
    passed = bool(all_beat and competence_ok and not any_opposite)
    return {
        "passed": passed, "competence_ok": competence_ok, "any_opposite": any_opposite,
        "champ_enmse": champ_enmse, "floor": floor_window_optimal,
        "comp_bar": floor_window_optimal - comp_margin, "per_baseline": per,
    }


def gate_K_instance(
    mrkan: Sequence[float], mlp: Sequence[float], *, margin: float = 0.05, alpha: float = 0.05
) -> dict:
    """Gate K on one instance: MR-KAN vs the MLP-readout control (single comparison)."""
    t = paired_test(mlp, mrkan)  # mlp - mrkan; >0 => mrkan better
    sig = t["p"] <= alpha
    d = t["mean_diff"]
    return {
        "passed": bool(sig and d >= margin), "mean_diff": d, "p": t["p"], "sig": sig,
        "opposite": bool(sig and d < 0),
    }


def aggregate_gate(instance_results: List[dict], n_required: int = 2) -> dict:
    """Aggregate per-instance results (spec §2): pass iff >= n_required instances
    passed AND no instance shows a significant reversal."""
    n_won = sum(r["passed"] for r in instance_results)
    any_opposite = any(r.get("any_opposite", r.get("opposite", False)) for r in instance_results)
    return {
        "passed": bool(n_won >= n_required and not any_opposite),
        "n_won": n_won, "n_instances": len(instance_results), "any_opposite": any_opposite,
    }
