"""RV/HAR experiment configuration (spec §9.3-§9.5).

Resolves the tier-S param-matched recurrent widths at **D=1** (the RV information
set is past log-rv5 only, matched with HAR) with a HARD param cap, and builds the
run matrix: closed-form HAR baselines (deterministic, single fit) + recurrent
finals (mechanism family, chrono GRU/LSTM gate baselines, state-matched ESN) across
the headline four (or the full 24) x seeds.

Mirrors ``experiments.ktr.config``; the geometric ladder (K=12) is identical to
KT-R (spec §9.3: continuity beats re-tuning). Widths are recomputed here because
KT-R matched at D=8 -- at D=1 the same param budget buys wider recurrent cores.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict, List

import torch

from bench.models import count_params
from bench.models.baselines import (
    build_esn, build_gru, build_ktr_mrkan, build_ktr_mrn, build_ktr_mrn_mlp_mem,
    build_lstm,
)
from bench.data.rv_panel import HEADLINE, load_panel_frame, panel_symbols

# --- task constants (spec §9.3) ---
D = 1            # input = past standardized log-rv5 only (matched with HAR)
K = 12           # geometric memory ladder, identical to KT-R
CHRONO_TMAX = 2048.0  # 2^(K-1): chrono-init spreads GRU/LSTM timescales to the ladder reach

SEEDS = [42, 0, 1, 2, 3]
SELECT_SEED = 7  # held-out HPO-selection seed, not in finals

# --- model roster ---
HAR_BASELINES = ["persistence", "har_ols", "har_wls", "har_log", "har_log_roll"]
#: The three-HAR field for the R1 best-of-three non-inferiority anchor (spec §9.5),
#: matching the §9.8 reference table's three HAR columns (OLS-fix / log-fix / log-roll).
HAR_THREE = ["har_ols", "har_log", "har_log_roll"]
GATE_ANCHOR = "har_log_roll"  # R0 validity anchor

MECHANISMS = ["mrn_geom", "mrn_mlp_geom", "mrkan_geom"]  # champion family (val-frozen)
GATE_BASELINES = ["gru", "lstm"]                          # R2 chrono-RNN gate
ESN_MODEL = "esn"                                         # reported red-flag baseline
RECURRENT_MODELS = MECHANISMS + GATE_BASELINES + [ESN_MODEL]

TIER_S = 5000
CAP_FRAC = 0.10  # hard cap = target*(1+CAP_FRAC); never exceeded (KT-1 param-drift lesson)

# Focused lr grid (fixed architectures: param-matched widths, K=12 geometric) -- lr is
# the dominant free knob, so HPO ranks lr rather than running a full architecture search.
LR_GRID = {m: [0.003, 0.01, 0.03] for m in MECHANISMS + GATE_BASELINES}


def headline_assets() -> List[str]:
    return list(HEADLINE)


def full_panel_assets() -> List[str]:
    """All 24 admitted-by-length symbols (needs the sha-pinned panel present)."""
    return panel_symbols(load_panel_frame())


def match_width(build_fn: Callable[[int], object], target: int, candidates: List[int]) -> int:
    """Closest-to-``target`` width within the hard cap ``target*(1+CAP_FRAC)``
    (never exceed it; fall back to the smallest candidate if all overshoot)."""
    cap = target * (1 + CAP_FRAC)
    best_w, best_gap = None, None
    for w in candidates:
        n = count_params(build_fn(w))
        if n > cap:
            continue
        gap = abs(n - target)
        if best_gap is None or gap < best_gap:
            best_w, best_gap = w, gap
    if best_w is None:
        best_w = min(candidates, key=lambda w: count_params(build_fn(w)))
    return best_w


def _mechanism_state_dim(hidden: List[int], k: int = K) -> int:
    """Total carried memory-state size of an MRN core (for ESN state-matching)."""
    st = build_ktr_mrn(D, hidden, k).init_state(1)
    return int(sum(v.numel() for v in st.memory_banks.values()))


def tier_S_widths(d: int = D, k: int = K) -> Dict[str, dict]:
    """Param-matched tier-S (~5k) hyperparameters for every recurrent model at D=1.

    The ESN reservoir is state-matched to the MRN mechanism's total carried state
    (spec §6/§9.4): the most dangerous fair baseline is fixed random features at the
    same state budget as our fixed structured features."""
    mrn_h = match_width(lambda h: build_ktr_mrn(d, [h], k), TIER_S, list(range(8, 40)))
    mrkan_h = match_width(lambda h: build_ktr_mrkan(d, [h], k, grid_size=3), TIER_S, list(range(3, 16)))
    mrkan_np = count_params(build_ktr_mrkan(d, [mrkan_h], k, grid_size=3))
    mlp_h = match_width(
        lambda m: build_ktr_mrn_mlp_mem(d, [mrkan_h], k, mlp_hidden=m, grid_size=3),
        mrkan_np, list(range(2, 48)))
    gru_h = match_width(lambda h: build_gru(d, h), TIER_S, list(range(20, 64)))
    lstm_h = match_width(lambda h: build_lstm(d, h), TIER_S, list(range(18, 52)))
    reservoir = _mechanism_state_dim([mrn_h], k)
    return {
        "mrn_geom": {"hidden": [mrn_h], "K": k},
        "mrkan_geom": {"hidden": [mrkan_h], "K": k, "grid_size": 3},
        "mrn_mlp_geom": {"hidden": [mrkan_h], "K": k, "mlp_hidden": mlp_h, "grid_size": 3},
        "gru": {"hidden": gru_h, "chrono": True, "chrono_tmax": CHRONO_TMAX, "K": k},
        "lstm": {"hidden": lstm_h, "chrono": True, "chrono_tmax": CHRONO_TMAX, "K": k},
        "esn": {"reservoir": reservoir, "spectral_radius": 0.9, "leak": 0.3, "K": k},
    }


def param_report(widths: Dict[str, dict] | None = None) -> Dict[str, int]:
    """Trainable param count per recurrent model at the resolved widths (for the report)."""
    widths = widths or tier_S_widths()
    builders = {
        "mrn_geom": lambda w: build_ktr_mrn(D, w["hidden"], w["K"]),
        "mrkan_geom": lambda w: build_ktr_mrkan(D, w["hidden"], w["K"], grid_size=w["grid_size"]),
        "mrn_mlp_geom": lambda w: build_ktr_mrn_mlp_mem(D, w["hidden"], w["K"],
                                                        mlp_hidden=w["mlp_hidden"], grid_size=w["grid_size"]),
        "gru": lambda w: build_gru(D, w["hidden"]),
        "lstm": lambda w: build_lstm(D, w["hidden"]),
        "esn": lambda w: build_esn(D, w["reservoir"]),
    }
    return {m: count_params(builders[m](widths[m])) for m in RECURRENT_MODELS}


def _asset_tag(asset: str) -> str:
    return asset.lstrip(".") or asset


def gen_configs(assets: List[str], widths: Dict[str, dict], base_cfg: dict,
                models: List[str], seeds: List[int], tier: str) -> List[dict]:
    """Cartesian product model x asset x seed -> run configs (mirrors ktr)."""
    configs = []
    for model in models:
        for asset in assets:
            for seed in seeds:
                cfg = dict(base_cfg)
                cfg.update(widths.get(model, {}))
                cfg.update(run_id=f"{tier}_{model}_{_asset_tag(asset)}_s{seed}",
                           model=model, asset=asset, seed=int(seed), tier=tier)
                configs.append(cfg)
    return configs


def write_configs(configs: List[dict], out_dir: str) -> List[str]:
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for c in configs:
        p = os.path.join(out_dir, f"{c['run_id']}.json")
        with open(p, "w") as f:
            json.dump(c, f)
        paths.append(p)
    return paths
