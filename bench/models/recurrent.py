"""Direct-H recurrent head + MRN baseline V0 builder.

``DirectHRecurrent`` wraps an MRN/MRKAN core whose ``nn_structure`` is
``[1, *hidden, H]``: it runs the core over ``X:[B, L, 1]`` -> ``[B, L, H]`` and
returns the LAST timestep ``[:, -1, :]`` -> ``[B, H]``. The final state has seen
exactly the L-window (causal, leakage-free) and the loss backprops through all L
steps — a standard LTSF direct head, apples-to-apples with DLinear (spec §5.2).
"""

import math
from typing import List, Optional

import torch
import torch.nn as nn

from src.model.mrn import MRN
from sample.timeseries import init_baseline_weights

from bench.models import count_params  # re-export (single canonical definition)

__all__ = ["DirectHRecurrent", "build_mrn_v0", "count_params", "memory_ratios"]


def memory_ratios(K: int, schedule: str = "linear", base: float = 2.0) -> Optional[List[float]]:
    """Per-item sluggish-update ratios r_i for a K-item memory bank.

    - ``"linear"`` (default): returns None so the cell uses its canonical
      (i+1)/K ladder -- effective memory half-lives ~ {K, ...} steps.
    - ``"geometric"``: r_i = base^-i for i=0..K-1, i.e. {1, 1/2, 1/4, ...}. The
      slowest item reaches a half-life ~ base^(K-1) steps, so at K=8/base=2 the
      bank spans lags 0..~88 (covering ETTh1's 24-step daily cycle), which the
      linear ladder cannot reach without K>=36.
    """
    if schedule == "linear":
        return None
    if schedule == "geometric":
        return [base ** (-i) for i in range(K)]
    if schedule == "equal_reach":
        # Equal-reach, linear-in-tau ladder: item 0 instantaneous (r=1, as in the
        # geometric ladder), items 1..K-1 at timescales LINEARLY spaced between the
        # geometric ladder's fastest and slowest poles. Same reach and same endpoints
        # as "geometric" (tau_max ~ base^(K-1)) but linear rather than log spacing, so
        # it cannot simultaneously resolve the fast timescales AND reach the slow one at
        # this K -- the control that isolates geometric SPACING from mere REACH (the
        # linear (i+1)/K ladder confounds the two by also losing reach). Review round 3.
        geom_taus = [-1.0 / math.log(1.0 - base ** (-i)) for i in range(1, K)]
        tmin, tmax = min(geom_taus), max(geom_taus)
        lin_taus = [tmin + (tmax - tmin) * j / (K - 2) for j in range(K - 1)]
        return [1.0] + [1.0 - math.exp(-1.0 / t) for t in lin_taus]
    raise ValueError(
        f"schedule must be 'linear', 'geometric', or 'equal_reach', got {schedule!r}"
    )


class DirectHRecurrent(nn.Module):
    """Direct-H readout: last-timestep output of a sequence-to-sequence core."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, 1] -> [B, H]
        return self.core(x)[:, -1, :]


def build_mrn_v0(
    L: int,
    H: int,
    hidden: List[int],
    K: int,
    rate_schedule: str = "linear",
    memory_init: str = "uniform",
    device: Optional[torch.device] = None,
) -> DirectHRecurrent:
    """MRN baseline (V0): ``nn_structure=[1, *hidden, H]`` with K memory items in
    every non-output layer, thesis ``init_baseline_weights`` applied, wrapped in a
    direct-H head.

    ``memory_structure = [K] * (len(hidden) + 1)`` places one K-item bank on the
    input layer and one on each hidden layer (for a single hidden layer this is
    ``[K, K]``). Built on CPU by default so downstream code can ``.to(device)``.

    ``rate_schedule`` selects the sluggish-update ratio ladder ("linear"
    canonical (i+1)/K, or "geometric" 2^-i for far longer memory reach).
    ``memory_init`` selects the memory-projection init ("uniform" thesis 0.01,
    or "xavier" to match the feedforward path strength). ``init_baseline_weights``
    only touches feedforward weights, so a Xavier memory init survives it.
    """
    device = device if device is not None else torch.device("cpu")
    core = MRN(
        nn_structure=[1] + list(hidden) + [H],
        memory_structure=[K] * (len(hidden) + 1),
        memory_rates=memory_ratios(K, rate_schedule),
        memory_weight_init=memory_init,
        device=device,
    )
    init_baseline_weights(core)
    return DirectHRecurrent(core)
