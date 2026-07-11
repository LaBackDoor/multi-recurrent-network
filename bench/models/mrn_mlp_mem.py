"""MR-KAN v1 builder + the same-locus MRN+MLP control (V0b).

``build_mrkan_v1`` is the treatment: memory->hidden projections are KANLinear,
built with the z-score grid range ``(-3, 3)`` (spec §6).

``build_mrn_mlp_mem`` is the control: an MR-KAN v1 whose every memory-bank
KANLinear edge is replaced, at the identical locus, by an ``MLPEdge`` of matched
in/out width, then ``use_fused_context`` is forced off so the bank loop path
invokes each edge's ``forward``. Everything else (chain topology, sluggish
ratios, sigmoid hidden, plain-Linear input/output paths, the direct-H head) is
byte-for-byte the MR-KAN path, so V1 vs V0b is exactly spline-edge vs MLP-edge
of the same fixed multi-timescale memory (spec §5.5). After the swap ZERO
KANLinear remains in the control.
"""

from typing import List, Optional

import torch

from src.model.kan import MRKAN

from bench.models.recurrent import DirectHRecurrent, memory_ratios
from bench.models.edges import MLPEdge

__all__ = ["build_mrkan_v1", "build_mrn_mlp_mem"]


def build_mrkan_v1(
    L: int,
    H: int,
    hidden: List[int],
    K: int,
    grid_size: int = 3,
    rate_schedule: str = "linear",
    device: Optional[torch.device] = None,
) -> DirectHRecurrent:
    """MR-KAN v1 wrapped in a direct-H head.

    ``nn_structure = [1, *hidden, H]``; ``memory_structure = [K] * (len(hidden)
    + 1)`` (K per non-output layer -> ``[K, K]`` for a single hidden layer);
    ``kan_grid_range = (-3.0, 3.0)`` for the standardized regime;
    ``kan_grid_size = grid_size``. Built on CPU by default.

    ``rate_schedule`` selects the sluggish-update ratio ladder ("linear"
    canonical (i+1)/K, or "geometric" 2^-i for far longer memory reach).
    """
    device = device if device is not None else torch.device("cpu")
    core = MRKAN(
        nn_structure=[1] + list(hidden) + [H],
        memory_structure=[K] * (len(hidden) + 1),
        memory_rates=memory_ratios(K, rate_schedule),
        kan_grid_range=(-3.0, 3.0),
        kan_grid_size=grid_size,
        device=device,
    )
    return DirectHRecurrent(core)


def build_mrn_mlp_mem(
    L: int,
    H: int,
    hidden: List[int],
    K: int,
    mlp_hidden: int,
    grid_size: int = 3,
    rate_schedule: str = "linear",
    device: Optional[torch.device] = None,
) -> DirectHRecurrent:
    """Same-locus MRN+MLP control (V0b): build MR-KAN v1, then swap every memory
    KANLinear edge for an ``MLPEdge`` and force the bank loop path.

    ``rate_schedule`` is threaded through to the underlying MR-KAN so the
    control shares the treatment's fixed multi-timescale memory ladder.
    """
    wrapped = build_mrkan_v1(
        L, H, hidden, K, grid_size=grid_size, rate_schedule=rate_schedule, device=device
    )
    core = wrapped.core
    core_device = next(core.parameters()).device

    for bank in core.cell.memory_banks.values():
        for tgt_key, per_item in bank.memory_kans.items():
            out_features = bank.target_layer_sizes[int(tgt_key)]
            for i in range(len(per_item)):
                # per_item[i] is a KANLinear(in=bank.layer_size, out=out_features);
                # replace it with a shape-matched MLPEdge (xavier-init inside).
                per_item[i] = MLPEdge(
                    bank.layer_size,
                    out_features,
                    mlp_hidden,
                    use_layernorm=(bank.layer_size > 1),
                )
        # The fused context path stacks per-item KAN tensors (base_weight/grid/…)
        # which MLPEdge lacks, so force the per-item loop path.
        bank.use_fused_context = False

    core.to(core_device)
    return wrapped
