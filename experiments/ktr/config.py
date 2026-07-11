"""KT-R instance freezing + run-config generation (spec §2, §4, §6).

Instances are frozen once (10M MC) and shared by every run. Widths are param-matched
per tier with a HARD cap; the run matrix is Gate M (8 models x 3 instances x 5 seeds
at tier-S) + Gate K (MR-KAN, MRN+MLP at tier-M) + copy control + coverage sweep.
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict, List

from bench.data.synth_integrator import draw_instance, save_instance
from bench.models import count_params
from bench.models.baselines import (
    build_gru, build_ktr_mrkan, build_ktr_mrn, build_ktr_mrn_mlp_mem, build_lstm,
)

#: Pre-registration tag used as the SHA-seed surrogate (freeze uses the real commit).
PREREG_TAG = "kt-r-prereg-v1"
N_INSTANCES = 3
SEEDS = [42, 0, 1, 2, 3]
SELECT_SEED = 7  # held-out HPO-selection seed, not in finals

CLAIMANTS = ["mrn_geom", "mrn_mlp_geom", "mrkan_geom"]
GATE_BASELINES = ["gru", "lstm", "esn"]
STRUCTURAL = ["tcn", "window_linear", "esn_500"]  # reported, non-gating (esn_500 = red-flag context)
GATE_M_MODELS = CLAIMANTS + GATE_BASELINES + STRUCTURAL
GATE_K_MODELS = ["mrkan_geom", "mrn_mlp_geom"]

TIER_S = 5000
TIER_M = 17000
CAP_FRAC = 0.10  # +-10% band; hard cap = target*(1+CAP_FRAC)


def freeze_instances(out_dir: str, *, tag: str = PREREG_TAG, n: int = N_INSTANCES,
                     mc_steps: int = 10_000_000) -> List[str]:
    """Freeze n instances to <out_dir>/inst{i}.npz and return their paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for i in range(n):
        spec = draw_instance(tag, i, estimate=True, mc_steps=mc_steps)
        p = os.path.join(out_dir, f"inst{i}.npz")
        save_instance(spec, p)
        paths.append(p)
    return paths


def match_width(build_fn: Callable[[int], object], target: int, candidates: List[int]) -> int:
    """Return the candidate width whose model is closest to `target` params within the
    hard cap (target*(1+CAP_FRAC)); never exceed the cap (KT-1's champion drifted +20%)."""
    cap = target * (1 + CAP_FRAC)
    best_w, best_gap = None, None
    for w in candidates:
        n = count_params(build_fn(w))
        if n > cap:
            continue
        gap = abs(n - target)
        if best_gap is None or gap < best_gap:
            best_w, best_gap = w, gap
    if best_w is None:  # all over cap -> take the smallest
        best_w = min(candidates, key=lambda w: count_params(build_fn(w)))
    return best_w


#: MR-KAN is architecturally floored ABOVE tier-S at grid=3 (the input bank
#: 12x KANLinear(8->h) dominates), so h=5 (~5823 params, +16% over TIER_S) is the
#: minimum viable width Fable pre-registered -- the fair readout comparison (Gate K)
#: therefore runs at tier-M, where MR-KAN and MRN+MLP both reach h>=12. Documented
#: floor, not a search inflation; a starved claimant we EXPECT to lose at tier-S.
MRKAN_TIER_S_HIDDEN = 5


def tier_S_widths(D: int = 8, K: int = 12) -> Dict[str, dict]:
    """Param-matched tier-S (~5k) hyperparameters for every Gate-M model."""
    mrn_h = match_width(lambda h: build_ktr_mrn(D, [h], K), TIER_S, list(range(8, 30)))
    gru_h = match_width(lambda h: build_gru(D, h), TIER_S, list(range(20, 60)))
    lstm_h = match_width(lambda h: build_lstm(D, h), TIER_S, list(range(18, 50)))
    h = MRKAN_TIER_S_HIDDEN
    # MLP-readout control shares MR-KAN's hidden; match its params to MR-KAN's (same-locus).
    mrkan_np = count_params(build_ktr_mrkan(D, [h], K, grid_size=3))
    mlp_h = match_width(lambda m: build_ktr_mrn_mlp_mem(D, [h], K, mlp_hidden=m, grid_size=3),
                        mrkan_np, list(range(2, 20)))
    return {
        "mrn_geom": {"hidden": [mrn_h], "K": K},
        "mrkan_geom": {"hidden": [h], "K": K, "grid_size": 3},
        "mrn_mlp_geom": {"hidden": [h], "K": K, "mlp_hidden": mlp_h, "grid_size": 3},
        "gru": {"hidden": gru_h}, "lstm": {"hidden": lstm_h},
        # multi-leak reservoir spanning [2, 2048] -> the fair random-features analog of the
        # ladder (a uniform leak cannot reach tau_3); state-matched (~160) to the mechanism.
        "esn": {"reservoir": 160, "leak": "multi", "tau_max": 2048.0},
        # RF = 1 + (kernel-1)*(2^layers - 1) = 1 + 4*255 = 1021 >= L=625 so the TCN CAN
        # reach the window-optimal floor (the §2 structural check); non-gating, cap-exempt.
        "tcn": {"channels": 16, "layers": 8, "kernel": 5, "L": 625},
        "window_linear": {"L": 625},
        "esn_500": {"reservoir": 500, "leak": "multi", "tau_max": 2048.0},  # larger RF bank (context)
    }


def tier_M_widths(D: int = 8, K: int = 12) -> Dict[str, dict]:
    """Gate-K tier (~17k): MR-KAN and MRN+MLP at a COMMON hidden, matched to each
    other's param count so the only difference is the readout (spline vs MLP)."""
    h = match_width(lambda w: build_ktr_mrkan(D, [w], K, grid_size=3), TIER_M, list(range(8, 44)))
    mrkan_np = count_params(build_ktr_mrkan(D, [h], K, grid_size=3))
    mlp_h = match_width(lambda m: build_ktr_mrn_mlp_mem(D, [h], K, mlp_hidden=m, grid_size=3),
                        mrkan_np, list(range(2, 48)))
    return {
        "mrkan_geom": {"hidden": [h], "K": K, "grid_size": 3},
        "mrn_mlp_geom": {"hidden": [h], "K": K, "mlp_hidden": mlp_h, "grid_size": 3},
    }


def gen_configs(spec_paths: List[str], widths: Dict[str, dict], train_cfg: dict,
                models: List[str], seeds: List[int], tier: str) -> List[dict]:
    """Cartesian product model x instance x seed -> run configs."""
    configs = []
    for model in models:
        for inst, sp in enumerate(spec_paths):
            for seed in seeds:
                cfg = dict(train_cfg)
                cfg.update(widths.get(model, {}))
                cfg.update(run_id=f"{tier}_{model}_i{inst}_s{seed}", model=model,
                           instance_idx=inst, seed=seed, spec_path=sp, tier=tier)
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
