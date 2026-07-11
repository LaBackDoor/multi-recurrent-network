"""Model registry: name -> constructed ``nn.Module`` for the KT-1 model set.

Names: ``dlinear``, ``nlinear``, ``rlinear``, ``mrn``, ``mrn_mlp_mem``,
``mrkan_v1``. Linear baselines ignore the recurrent ``**cfg`` keys; recurrent
builders read ``hidden``/``K`` (and ``mlp_hidden``/``grid_size`` where relevant).
"""

import torch.nn as nn

from bench.models import count_params
from bench.models.dlinear import DLinear, NLinear, RLinear
from bench.models.recurrent import build_mrn_v0
from bench.models.mrn_mlp_mem import build_mrkan_v1, build_mrn_mlp_mem

__all__ = ["build", "count_params"]


def build(name: str, L: int, H: int, **cfg) -> nn.Module:
    """Construct the model named ``name`` for lookback ``L`` and horizon ``H``.

    Recognised ``cfg`` keys (per model): ``hidden``, ``K``, ``mlp_hidden``,
    ``grid_size``, ``kernel``, ``device``. Unused keys are ignored so a single
    KT-1 config dict can drive every model.
    """
    if name == "dlinear":
        return DLinear(L, H, kernel=cfg.get("kernel", 25))
    if name == "nlinear":
        return NLinear(L, H)
    if name == "rlinear":
        return RLinear(L, H)
    if name == "mrn":
        return build_mrn_v0(
            L,
            H,
            hidden=cfg["hidden"],
            K=cfg["K"],
            rate_schedule=cfg.get("rate_schedule", "linear"),
            memory_init=cfg.get("memory_init", "uniform"),
            device=cfg.get("device"),
        )
    if name == "mrkan_v1":
        return build_mrkan_v1(
            L,
            H,
            hidden=cfg["hidden"],
            K=cfg["K"],
            grid_size=cfg.get("grid_size", 3),
            rate_schedule=cfg.get("rate_schedule", "linear"),
            device=cfg.get("device"),
        )
    if name == "mrn_mlp_mem":
        return build_mrn_mlp_mem(
            L,
            H,
            hidden=cfg["hidden"],
            K=cfg["K"],
            mlp_hidden=cfg["mlp_hidden"],
            grid_size=cfg.get("grid_size", 3),
            rate_schedule=cfg.get("rate_schedule", "linear"),
            device=cfg.get("device"),
        )
    raise ValueError(
        f"unknown model {name!r}; expected one of "
        "dlinear, nlinear, rlinear, mrn, mrn_mlp_mem, mrkan_v1"
    )
