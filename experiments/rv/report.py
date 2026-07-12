"""RV/HAR report assembly + Gate R evaluation (spec §9.5).

Loads the run matrix, seed-averages the per-observation QLIKE loss per (model,asset)
(the 5 model seeds are averaged to damp init noise; HAR is deterministic), freezes
the per-asset champion (best mechanism family by **validation** QLIKE, decoupled from
Gate M), and evaluates the three-part Gate R:

* **R0 (validity):** HAR-log-roll beats persistence on every headline asset AND
  reproduces the §9.8 H=1 QLIKE within +-0.005.
* **R1 (deliverable claim):** champion non-inferior to best-of-three-HAR per asset
  (``noninferiority``, margin delta = 0.05*QLIKE_HAR(val), escape max(.,2*sigma_seed)),
  passing iff non-inferior on >=2/3 of assets AND on the panel mean.
* **R2 (beat generic RNNs):** champion DM-beats **both** chrono GRU and chrono LSTM
  on the panel mean (Holm across the two), per-asset majority, 0 significant-opposite.

Significance is Diebold-Mariano + HLN on the single historical series per asset
(``bench.stats.tests``/``bench.stats.real``), max_lag = ``default_max_lag(N, 1)``.
"""

from __future__ import annotations

import glob
import json
import math
import os
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from bench.stats.real import (
    default_max_lag, estimate_ar1_phi, null_calibration_fpr, panel_mean_dm,
)
from bench.stats.synth import holm
from bench.stats.tests import diebold_mariano, noninferiority
from experiments.rv.config import SEEDS as FINALS_SEEDS  # authoritative finals seeds (excludes SELECT_SEED=7)

MECHANISMS = ["mrn_geom", "mrn_mlp_geom", "mrkan_geom"]
GATE_BASELINES = ["gru", "lstm"]
HAR_BASELINES = ["persistence", "har_ols", "har_wls", "har_log", "har_log_roll"]
HAR_THREE = ["har_ols", "har_log", "har_log_roll"]
ALL_MODELS = HAR_BASELINES + MECHANISMS + GATE_BASELINES + ["esn"]

#: Frozen §9.8 H=1 QLIKE references (HAR-log-roll1008) -- the R0 reproduction anchor.
REF_9_8 = {".SPX": 0.2039, ".FTSE": 0.2227, ".GDAXI": 0.1438, ".DJI": 0.1995}
R0_TOL = 0.005
ALPHA = 0.05
K = 12


# --------------------------------------------------------------------------- #
# Loading + seed aggregation                                                   #
# --------------------------------------------------------------------------- #
def _mean_mass(masses: List[Optional[list]]) -> Optional[list]:
    present = [np.asarray(m, dtype=float) for m in masses if m is not None]
    return np.mean(present, axis=0).tolist() if present else None


def _aggregate(byseed: dict) -> dict:
    """Seed-average one (model,asset)'s per-obs loss + scalar metrics."""
    ress = [r for r, _ in byseed.values()]
    pers = [np.asarray(p, dtype=np.float64) for _, p in byseed.values()]
    L = min(len(p) for p in pers)
    per_mean = np.vstack([p[:L] for p in pers]).mean(axis=0)
    qs = [float(r["qlike"]) for r in ress]
    return {
        "model": ress[0]["model"], "asset": ress[0]["asset"], "kind": ress[0]["kind"],
        "per_obs": per_mean, "dates": list(ress[0]["test_dates"])[:L],
        "qlike": float(np.mean(qs)), "qlike_std": float(np.std(qs)),
        "val_qlike": float(np.mean([r["val_qlike"] for r in ress])),
        "rmse_log": float(np.mean([r["rmse_log"] for r in ress])),
        "n_params": ress[0].get("n_params"), "n_seeds": len(ress),
        "timescale_mass": _mean_mass([r.get("timescale_mass") for r in ress]),
    }


def load_results(results_dir: str) -> Dict[Tuple[str, str], dict]:
    """``{(model, asset): seed-averaged aggregate}`` from the results directory.

    ONLY the pre-registered finals seeds are aggregated. The HPO lr-selection trials
    (``hpo_*`` files, ``seed=SELECT_SEED=7``, explicitly held out of finals per spec
    §7/§9.5) sit in the same directory and are structurally identical (they carry
    ``qlike``/``asset``/a matching ``.per_obs.npy``), so a bare ``*.json`` glob folds
    seed 7 in and contaminates every seed-mean (and, being last-write-wins over the 3
    lr trials, can inject a diverged high-lr run). Filter by both filename and seed.
    """
    byseed: dict = defaultdict(dict)
    keep = set(FINALS_SEEDS)
    for jf in glob.glob(os.path.join(results_dir, "*.json")):
        base = os.path.basename(jf)
        if base.startswith("_cfg_") or base.startswith("hpo_"):
            continue
        with open(jf) as f:
            res = json.load(f)
        if "qlike" not in res or "asset" not in res:
            continue
        if res.get("seed") not in keep:  # never fold the held-out HPO-selection seed in
            continue
        rid = base[:-5]
        per = np.load(os.path.join(results_dir, f"{rid}.per_obs.npy"))
        byseed[(res["model"], res["asset"])][res["seed"]] = (res, per)
    return {k: _aggregate(v) for k, v in byseed.items()}


# --------------------------------------------------------------------------- #
# Alignment helpers (assets have slightly different test calendars)            #
# --------------------------------------------------------------------------- #
def _reindex(loss: np.ndarray, dates: list, common: list) -> np.ndarray:
    pos = {d: i for i, d in enumerate(dates)}
    return np.array([loss[pos[d]] for d in common], dtype=np.float64)


def _align(a: dict, b: dict) -> Tuple[np.ndarray, np.ndarray, list]:
    common = sorted(set(a["dates"]) & set(b["dates"]))
    return _reindex(a["per_obs"], a["dates"], common), \
        _reindex(b["per_obs"], b["dates"], common), common


def _best_by_val(agg: dict, assets: list, models: list) -> Dict[str, Tuple[str, dict]]:
    """Per asset, the model (among ``models`` present) with the lowest val QLIKE."""
    out = {}
    for a in assets:
        cands = [(m, agg[(m, a)]) for m in models if (m, a) in agg]
        if cands:
            out[a] = min(cands, key=lambda kv: kv[1]["val_qlike"])
    return out


def select_champion(agg: dict, assets: list) -> Dict[str, Tuple[str, dict]]:
    """Val-frozen per-asset mechanism champion (spec §9.5)."""
    return _best_by_val(agg, assets, MECHANISMS)


# --------------------------------------------------------------------------- #
# Gate R0 / R1 / R2                                                            #
# --------------------------------------------------------------------------- #
def evaluate_gate_R0(agg: dict, assets: list, *, tol: float = R0_TOL) -> dict:
    rows, ok = [], True
    for a in assets:
        roll, pers = agg.get(("har_log_roll", a)), agg.get(("persistence", a))
        if roll is None or pers is None:
            rows.append({"asset": a, "status": "MISSING"}); ok = False; continue
        ref = REF_9_8.get(a)
        beats = roll["qlike"] < pers["qlike"]
        repro = (ref is None) or (abs(roll["qlike"] - ref) <= tol)
        rows.append({"asset": a, "roll": roll["qlike"], "pers": pers["qlike"], "ref": ref,
                     "diff": None if ref is None else roll["qlike"] - ref,
                     "beats_persistence": beats, "reproduces": repro})
        ok = ok and beats and repro
    return {"passed": bool(ok and rows), "rows": rows}


def _panel_mean_series(items: List[Tuple[np.ndarray, list]]) -> Tuple[np.ndarray, list]:
    """Cross-asset mean of date-intersected loss series."""
    common = set(items[0][1])
    for _, c in items[1:]:
        common &= set(c)
    common = sorted(common)
    cols = [_reindex(loss, c, common) for loss, c in items]
    return np.mean(np.vstack(cols), axis=0), common


def evaluate_gate_R1(agg: dict, assets: list, champion_model: Optional[str] = None) -> dict:
    """Non-inferiority of the per-asset champion to the best HAR (spec §9.5).

    ``champion_model=None`` uses the pre-registered val-frozen mechanism bakeoff
    (``select_champion``). Passing an explicit model fixes the champion to it — used
    to report the pre-registered *expected* champion (the linear-readout MRN, spec
    §6/§8.1) separately from the automatic protocol, since the spline val-overfits and
    the val bakeoff is not robust on real RV.
    """
    if champion_model is None:
        champs = select_champion(agg, assets)
    else:
        champs = {a: (champion_model, agg[(champion_model, a)])
                  for a in assets if (champion_model, a) in agg}
    hars = _best_by_val(agg, assets, HAR_THREE)
    per_asset, champ_items, har_items, deltas = [], [], [], []
    for a in assets:
        if a not in champs or a not in hars:
            continue
        cm, ca = champs[a]; hm, ha = hars[a]
        se_a, se_b, common = _align(ca, ha)
        delta = max(0.05 * ha["val_qlike"], 2.0 * ca["qlike_std"])
        ni = noninferiority(se_a, se_b, delta, default_max_lag(len(common), 1))
        per_asset.append({"asset": a, "champion": cm, "har": hm, "delta": delta,
                          "ci_upper": ni["ci_upper"], "noninferior": bool(ni["passes"]),
                          "champ_qlike": ca["qlike"], "har_qlike": ha["qlike"]})
        champ_items.append((se_a, common)); har_items.append((se_b, common)); deltas.append(delta)
    if not per_asset:
        return {"passed": False, "per_asset": [], "panel": None, "note": "no champion/HAR pair"}
    champ_mean, common = _panel_mean_series(champ_items)
    har_mean, _ = _panel_mean_series(har_items)
    panel_delta = float(np.mean(deltas))
    pni = noninferiority(champ_mean, har_mean, panel_delta, default_max_lag(len(common), 1))
    n_ni = sum(r["noninferior"] for r in per_asset)
    need = math.ceil(2 / 3 * len(per_asset))
    passed = (n_ni >= need) and bool(pni["passes"])
    return {"passed": passed, "per_asset": per_asset,
            "panel": {"noninferior": bool(pni["passes"]), "ci_upper": pni["ci_upper"],
                      "delta": panel_delta},
            "n_noninferior": n_ni, "n_required": need}


def evaluate_gate_R2(agg: dict, assets: list, *, alpha: float = ALPHA) -> dict:
    champs = select_champion(agg, assets)
    per_base, panel_p_for_holm = {}, []
    order = []
    for base in GATE_BASELINES:
        per_asset, diffs, dates = [], [], []
        for a in assets:
            if a not in champs or (base, a) not in agg:
                continue
            _, ca = champs[a]; ba = agg[(base, a)]
            se_a, se_b, common = _align(ca, ba)
            dm = diebold_mariano(se_a, se_b, default_max_lag(len(common), 1))
            per_asset.append({"asset": a, "mean_diff": dm["mean_diff"], "p": dm["p_one_sided"],
                              "beats": dm["mean_diff"] < 0 and dm["p_one_sided"] < alpha,
                              "opposite": dm["mean_diff"] > 0 and (1 - dm["p_one_sided"]) < alpha})
            diffs.append(se_a - se_b); dates.append(np.asarray(common))
        if not diffs:
            per_base[base] = {"note": "missing", "per_asset": []}
            continue
        ml = default_max_lag(min(len(d) for d in diffs), 1)
        pm = panel_mean_dm(diffs, ml, dates=dates)
        # only a champion-better panel counts toward the Holm-corrected beat
        panel_p = pm["p_one_sided"] if pm["mean_diff"] < 0 else 1.0
        per_base[base] = {
            "per_asset": per_asset, "panel_mean_diff": pm["mean_diff"],
            "panel_p": pm["p_one_sided"], "n_beats": sum(r["beats"] for r in per_asset),
            "n_assets": len(per_asset), "n_opposite": sum(r["opposite"] for r in per_asset),
            "_panel_p_holm": panel_p,
        }
        order.append(base); panel_p_for_holm.append(panel_p)
    reject = holm(panel_p_for_holm, alpha) if panel_p_for_holm else []
    reject_map = {b: reject[i] for i, b in enumerate(order)}
    passed = bool(order)
    for base in GATE_BASELINES:
        r = per_base.get(base)
        if not r or "per_asset" not in r or not r["per_asset"]:
            passed = False; continue
        r["panel_beat"] = bool(reject_map.get(base, False) and r["panel_mean_diff"] < 0)
        r["majority"] = r["n_beats"] * 2 > r["n_assets"]
        r["no_opposite"] = r["n_opposite"] == 0
        passed = passed and r["panel_beat"] and r["majority"] and r["no_opposite"]
    return {"passed": passed, "baselines": per_base}


# --------------------------------------------------------------------------- #
# Interpretability + validity helpers                                          #
# --------------------------------------------------------------------------- #
def tau_ladder(k: int = K, base: float = 2.0) -> List[float]:
    """Effective memory timescale tau_i = -1/ln(1-r_i) of the geometric ladder r_i=base^-i."""
    taus = []
    for i in range(k):
        r = base ** (-i)
        taus.append(0.0 if r >= 1.0 else -1.0 / math.log(1.0 - r))
    return taus


def _null_calibration_note(agg: dict, assets: list) -> str:
    """Task-matched DM FPR at H=1 (spec §9.5: must land in [0.03, 0.07])."""
    champs = select_champion(agg, assets)
    phi, N = 0.0, 770
    for a in assets:  # estimate persistence of a real champion-vs-GRU differential
        if a in champs and ("gru", a) in agg:
            se_a, se_b, _ = _align(champs[a][1], agg[("gru", a)])
            phi = estimate_ar1_phi(se_a - se_b); N = len(se_a); break
    fpr = null_calibration_fpr(N=max(N, 30), H=1, phi=phi)
    ok = 0.03 <= fpr <= 0.07
    return f"task-matched DM FPR (H=1, phi={phi:.2f}, N={N}) = {fpr:.3f} " \
           f"[{'OK' if ok else 'OUT-OF-BAND'}; target 0.03-0.07]"


# --------------------------------------------------------------------------- #
# Markdown                                                                     #
# --------------------------------------------------------------------------- #
def _fmt(x, nd=4):
    return "--" if x is None or (isinstance(x, float) and not math.isfinite(x)) else f"{x:.{nd}f}"


def _admission_line(admission_path: Optional[str]) -> str:
    if not admission_path or not os.path.exists(admission_path):
        return "- admission.json: not found"
    with open(admission_path) as f:
        rec = json.load(f)
    controls = "; ".join(f"{n}: {'ADMIT' if v.get('admit') else 'REJECT'}"
                         for n, v in rec.get("controls", {}).items())
    return (f"- Admission (`admission.json`): **{rec.get('n_admitted')}/{rec.get('n_total')} "
            f"panel symbols admit** by A1∧A2∧A3. Negative controls -- {controls or 'none'} "
            f"(the pre-registered ETTh1 rejection: same rule that admits RV rejects the "
            f"seasonal dataset the mechanism provably fails).")


def render_report(agg: dict, assets: list, *, admission_path: Optional[str] = None,
                  params: Optional[dict] = None, finals_cmd: Optional[str] = None) -> str:
    have_mech = any((m, a) in agg for m in MECHANISMS for a in assets)
    champs = select_champion(agg, assets)
    L = ["# RV/HAR Benchmark Report (H=1)", "",
         "Realized-variance next-day forecasting on the sha-pinned Oxford-Man panel; "
         "HAR-log-roll1008 is the incumbent gate anchor. Champion = per-asset best "
         "mechanism family by **validation** QLIKE (val-frozen, decoupled from Gate M).",
         "", "## Data & admission", _admission_line(admission_path), ""]

    # ---- per-asset QLIKE table ----
    L += ["## Per-asset test QLIKE (variance levels; seed-mean; lower is better)", ""]
    L += ["| model | " + " | ".join(assets) + " |",
          "|" + "---|" * (len(assets) + 1)]
    for m in ALL_MODELS:
        if not any((m, a) in agg for a in assets):
            continue
        cells = []
        for a in assets:
            if (m, a) not in agg:
                cells.append("--"); continue
            q = _fmt(agg[(m, a)]["qlike"])
            if a in champs and champs[a][0] == m:
                q = f"**{q}**"  # per-asset champion
            cells.append(q)
        L.append(f"| {m} | " + " | ".join(cells) + " |")
    if any((m, a) in agg for m in MECHANISMS + GATE_BASELINES + ["esn"] for a in assets):
        L += ["", "*(bold = val-frozen champion; recurrent QLIKE is seed-mean over "
              f"{max((agg[k]['n_seeds'] for k in agg), default=1)} seeds)*"]
    if params:
        L += ["", "Trainable params (tier-S, D=1): "
              + ", ".join(f"{m}={params[m]}" for m in params) + "."]

    # ---- champion line ----
    L += ["", "## Champion (val-frozen, per asset)"]
    if champs:
        L += ["- " + ", ".join(f"{a}: **{champs[a][0]}** (val QLIKE {_fmt(champs[a][1]['val_qlike'])}, "
                               f"test {_fmt(champs[a][1]['qlike'])})" for a in assets if a in champs)]
    else:
        L += ["- no mechanism finals present (champion undefined)."]

    # ---- R0 ----
    r0 = evaluate_gate_R0(agg, assets)
    L += ["", f"## Gate R0 -- validity: {'PASS' if r0['passed'] else 'FAIL'}"]
    for row in r0["rows"]:
        if row.get("status") == "MISSING":
            L.append(f"- {row['asset']}: MISSING (need har_log_roll + persistence)"); continue
        L.append(f"- {row['asset']}: HAR-log-roll {_fmt(row['roll'])} vs persistence "
                 f"{_fmt(row['pers'])} ({'beats' if row['beats_persistence'] else 'LOSES'}); "
                 f"§9.8 ref {_fmt(row['ref'])} diff {_fmt(row['diff'])} "
                 f"({'reproduces' if row['reproduces'] else 'OUT-OF-TOL'})")

    # ---- R1 / R2 (need mechanism finals) ----
    if have_mech:
        r1 = evaluate_gate_R1(agg, assets)
        L += ["", f"## Gate R1 -- non-inferiority to HAR: {'PASS' if r1['passed'] else 'FAIL'}",
              f"- non-inferior on {r1.get('n_noninferior')}/{len(r1['per_asset'])} assets "
              f"(need >= {r1.get('n_required')}); "
              f"panel-mean non-inferior: {r1['panel']['noninferior'] if r1['panel'] else '--'} "
              f"(CI-upper {_fmt(r1['panel']['ci_upper']) if r1['panel'] else '--'} vs "
              f"delta {_fmt(r1['panel']['delta']) if r1['panel'] else '--'})"]
        for r in r1["per_asset"]:
            L.append(f"  - {r['asset']}: champ **{r['champion']}** {_fmt(r['champ_qlike'])} vs "
                     f"HAR {r['har']} {_fmt(r['har_qlike'])}; delta={_fmt(r['delta'])} "
                     f"CI-upper={_fmt(r['ci_upper'])} -> "
                     f"{'NON-INFERIOR' if r['noninferior'] else 'INFERIOR'}")

        # Scoped R1 on the pre-registered EXPECTED champion (linear-readout MRN, §6/§8.1),
        # reported because the automatic val bakeoff is not robust on real RV: the spline
        # val-overfits (wins val, loses test) and gets mis-selected on .SPX/.DJI above.
        r1m = evaluate_gate_R1(agg, assets, champion_model="mrn_geom")
        if r1m["per_asset"] and r1m["panel"]:
            L += ["", "### Gate R1 scoped to pre-registered linear-readout MRN (`mrn_geom`): "
                  f"{'NON-INFERIOR' if r1m['passed'] else 'INFERIOR'}",
                  f"- non-inferior on {r1m.get('n_noninferior')}/{len(r1m['per_asset'])} assets; "
                  f"panel-mean non-inferior: {r1m['panel']['noninferior']} "
                  f"(CI-upper {_fmt(r1m['panel']['ci_upper'])} vs delta {_fmt(r1m['panel']['delta'])})"]
            for r in r1m["per_asset"]:
                L.append(f"  - {r['asset']}: mrn_geom {_fmt(r['champ_qlike'])} vs HAR {r['har']} "
                         f"{_fmt(r['har_qlike'])}; CI-upper={_fmt(r['ci_upper'])} -> "
                         f"{'NON-INFERIOR' if r['noninferior'] else 'INFERIOR'}")

        r2 = evaluate_gate_R2(agg, assets)
        L += ["", f"## Gate R2 -- beat generic chrono-RNNs: {'PASS' if r2['passed'] else 'FAIL'}"]
        for base in GATE_BASELINES:
            b = r2["baselines"].get(base, {})
            if "per_asset" not in b or not b["per_asset"]:
                L.append(f"- {base}: MISSING"); continue
            L.append(f"- vs {base}: panel mean-diff {_fmt(b['panel_mean_diff'])} "
                     f"(p={_fmt(b['panel_p'], 3)}, Holm-beat={b.get('panel_beat')}); "
                     f"per-asset champion-beats {b['n_beats']}/{b['n_assets']} "
                     f"(majority={b.get('majority')}); sig-opposite={b['n_opposite']} "
                     f"({'0 -> OK' if b.get('no_opposite') else 'FAIL'})")
        L += ["", "### Statistical validity", "- " + _null_calibration_note(agg, assets)]

        # ---- interpretability ----
        L += ["", "## Interpretability: per-timescale readout mass vs HAR {1,5,22}"]
        taus = tau_ladder(K)
        L += [f"- geometric ladder tau_i (days): {', '.join(f'{t:.0f}' for t in taus)}",
              "- HAR fixes averages at {1, 5, 22} days; the mechanism learns a continuous "
              "readout mass over the ladder (does it rediscover HAR's scales and extend the tail?)."]
        shown = False
        for a in assets:
            if a in champs and champs[a][1].get("timescale_mass"):
                mass = np.asarray(champs[a][1]["timescale_mass"], float)
                frac = mass / mass.sum() if mass.sum() > 0 else mass
                L.append(f"  - {a} ({champs[a][0]}): mass-fraction per tau = "
                         f"[{', '.join(f'{x:.2f}' for x in frac)}]"); shown = True
        if not shown:
            L.append("  - (per-item readout mass populates when a linear-readout MRN champion "
                     "runs; MR-KAN spline banks are not linearly attributable.)")
    else:
        L += ["", "## Gate R1 / R2 -- PENDING (no mechanism finals yet)",
              "- R0 (validity) is evaluable from the baselines stage; R1/R2 require the "
              "recurrent finals (champion, GRU/LSTM gate baselines)."]
        if finals_cmd:
            L += [f"- launch finals with:\n\n  ```\n  {finals_cmd}\n  ```"]

    # ---- decision ----
    L += ["", "## Composed Gate R verdict"]
    if have_mech:
        r1p = evaluate_gate_R1(agg, assets)["passed"]
        r2p = evaluate_gate_R2(agg, assets)["passed"]
        verdict = ("R0∧R1∧R2 PASS -> non-inferior-to-HAR with interpretable multi-timescale "
                   "structure AND beats generic chrono-RNNs (the deliverable claim holds)."
                   if r0["passed"] and r1p and r2p else
                   f"R0={r0['passed']} R1={r1p} R2={r2p} -- see per-gate detail; the "
                   "deliverable claim (R1) is the load-bearing gate.")
        L.append(f"- {verdict}")
        r1m_pass = evaluate_gate_R1(agg, assets, champion_model="mrn_geom")["passed"]
        L += ["", "### Honest reading (for the writeup)",
              "- The pre-registered *composed* Gate R FAILS (R1 and R2). The automatic "
              "val-frozen bakeoff selects the spline (mrkan) on .SPX/.DJI, which val-overfits "
              "(wins val, loses test), so protocol-R1 fails; and the mechanism loses to "
              "GRU/LSTM, so R2 fails.",
              f"- Recoverable, scoped finding: the pre-registered linear-readout MRN "
              f"(`mrn_geom`, §6/§8.1) is {'NON-INFERIOR' if r1m_pass else 'INFERIOR'} to the "
              "best HAR on the headline panel (section above) -- the *mechanism* matches HAR, "
              "but val-selection is not robust and the spline/KAN readout adds nothing "
              "(consistent with KT-R Gate K, 'KAN demoted').",
              "- Scope: 4 headline assets x H=1 only (68/72 pre-registered asset x horizon "
              "cells unrun); pre-COVID sha-pinned mirror; interpretability mass is ~uniform "
              "(no sharp rediscovery of HAR's {1,5,22}). Honest scale: workshop / applied "
              "(§9.6 'Gate M pass, Gate R fail -> mechanism + boundary-of-competence paper')."]
    else:
        L.append(f"- R0={'PASS' if r0['passed'] else 'FAIL'} (validity); R1/R2 pending finals.")
    return "\n".join(L) + "\n"
