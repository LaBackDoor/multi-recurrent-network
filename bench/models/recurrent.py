"""Direct-H recurrent head + MRN baseline V0 builder.

``DirectHRecurrent`` wraps an MRN/MRKAN core whose ``nn_structure`` is
``[1, *hidden, H]``: it runs the core over ``X:[B, L, 1]`` -> ``[B, L, H]`` and
returns the LAST timestep ``[:, -1, :]`` -> ``[B, H]``. The final state has seen
exactly the L-window (causal, leakage-free) and the loss backprops through all L
steps — a standard LTSF direct head, apples-to-apples with DLinear (spec §5.2).
"""

from typing import List, Optional

import torch
import torch.nn as nn

from src.model.mrn import MRN
from sample.timeseries import init_baseline_weights

from bench.models import count_params  # re-export (single canonical definition)

__all__ = ["DirectHRecurrent", "build_mrn_v0", "count_params"]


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
    device: Optional[torch.device] = None,
) -> DirectHRecurrent:
    """MRN baseline (V0): ``nn_structure=[1, *hidden, H]`` with K memory items in
    every non-output layer, thesis ``init_baseline_weights`` applied, wrapped in a
    direct-H head.

    ``memory_structure = [K] * (len(hidden) + 1)`` places one K-item bank on the
    input layer and one on each hidden layer (for a single hidden layer this is
    ``[K, K]``). Built on CPU by default so downstream code can ``.to(device)``.
    """
    device = device if device is not None else torch.device("cpu")
    core = MRN(
        nn_structure=[1] + list(hidden) + [H],
        memory_structure=[K] * (len(hidden) + 1),
        device=device,
    )
    init_baseline_weights(core)
    return DirectHRecurrent(core)
