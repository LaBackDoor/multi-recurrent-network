"""KT-1 experiment configuration (spec §1, §5, §9).

Resolves the tier-S param-matched structures (MR-KAN anchors tier S; V0 and the
V0b control are matched into [MR-KAN params, +20%] so the control is never
param-starved) and builds the HPO + finals run matrices with device assignment
(recurrent -> GPUs, packed; linear -> CPU).
"""

from bench.hpo.search import RECURRENT_MODELS, hpo_configs
from bench.models import count_params
from bench.models.dlinear import DLinear, NLinear, RLinear
from bench.models.mrn_mlp_mem import build_mrkan_v1, build_mrn_mlp_mem
from bench.models.recurrent import build_mrn_v0
from bench.parammatch import match_width

L, H = 336, 96
K = 4
TIER_S = (5000, 6000)
FINALS_SEEDS = (42, 0, 1, 2, 3)
SELECTION_SEED = 7
HPO_TRIALS = 24
MAX_EPOCHS = 200  # finals: train the selected config to convergence
PATIENCE = 20
HPO_MAX_EPOCHS = 50  # HPO trials only need enough to *rank* configs, not converge
HPO_PATIENCE = 12

DM_MAX_LAG = 2 * H  # 192 — calibrated so the overlapping-window null hits nominal α
NONINF_MARGIN = 0.02  # C1 δ
DLINEAR_PUBLISHED_MSE = 0.386
DLINEAR_TOL = 0.05  # flag if our DLinear diverges >5% from published

GATE_LINEAR = "dlinear"  # C1 gate baseline
CONTROL = "mrn_mlp_mem"  # C2 same-locus control
CHAMPION = "mrkan_v1"
KT1_MODELS = ["dlinear", "nlinear", "rlinear", "mrn", "mrn_mlp_mem", "mrkan_v1"]
GPUS = ["cuda:0", "cuda:1"]


def resolve_structures() -> dict:
    """Param-match the tier-S models. Returns {model: {hidden,K,mlp_hidden?,params}}."""
    w_kan, p_kan = match_width(lambda w: build_mrkan_v1(L, H, [w], K), *TIER_S)
    lo, hi = p_kan, int(round(p_kan * 1.2))
    w_mrn, p_mrn = match_width(
        lambda w: build_mrn_v0(L, H, [w], K), lo, hi, widths=range(2, 128)
    )
    mh, p_ctrl = match_width(
        lambda m: build_mrn_mlp_mem(L, H, [w_kan], K, m), lo, hi, widths=range(2, 128)
    )
    return {
        "mrkan_v1": {"hidden": [w_kan], "K": K, "params": p_kan},
        "mrn": {"hidden": [w_mrn], "K": K, "params": p_mrn},
        "mrn_mlp_mem": {"hidden": [w_kan], "K": K, "mlp_hidden": mh, "params": p_ctrl},
        "dlinear": {"params": count_params(DLinear(L, H))},
        "nlinear": {"params": count_params(NLinear(L, H))},
        "rlinear": {"params": count_params(RLinear(L, H))},
    }


def _model_base(model: str, structures: dict) -> dict:
    cfg = {
        "L": L,
        "H": H,
        "dataset": "etth1",
        "max_epochs": HPO_MAX_EPOCHS,
        "patience": HPO_PATIENCE,
        "device": "cpu",  # overwritten below
    }
    s = structures.get(model, {})
    for key in ("hidden", "K", "mlp_hidden"):
        if key in s:
            cfg[key] = s[key]
    return cfg


def _assign_device(model: str, rec_index: int) -> str:
    """Recurrent runs pack onto the GPUs (round-robin); linear runs go to CPU."""
    if model in RECURRENT_MODELS:
        return GPUS[rec_index % len(GPUS)]
    return "cpu"


def build_hpo_matrix(structures: dict, models=None) -> list:
    """24 HPO configs per model, devices assigned (recurrent spread over GPUs)."""
    models = models or KT1_MODELS
    cfgs = []
    rec_index = 0
    for model in models:
        base = _model_base(model, structures)
        trials = hpo_configs(model, base, n_trials=HPO_TRIALS, selection_seed=SELECTION_SEED)
        for c in trials:
            c["device"] = _assign_device(model, rec_index)
            if model in RECURRENT_MODELS:
                rec_index += 1
        cfgs += trials
    return cfgs


def finalize(model: str, best_cfg: dict) -> list:
    """Emit the 5 finals-seed run configs from a winning HPO config."""
    finals = []
    for j, seed in enumerate(FINALS_SEEDS):
        cfg = dict(best_cfg)
        cfg["seed"] = int(seed)
        cfg["device"] = _assign_device(model, j)
        cfg["max_epochs"] = MAX_EPOCHS  # finals converge fully (HPO used a short budget)
        cfg["patience"] = PATIENCE
        cfg["run_id"] = f"kt1_{model}_final_s{seed}"
        if model == CHAMPION:
            cfg["diagnostics"] = True  # out-of-grid diagnostic on MR-KAN finals
        finals.append(cfg)
    return finals
