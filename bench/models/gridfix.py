"""Out-of-grid diagnostic for MR-KAN memory edges (spec §6/§10-test).

Grid calibration is OFF in the KT-1 finals, so a KANLinear's active knot span is
fixed by ``kan_grid_range``. If the memory states a bank actually sees at run
time fall outside that span, the spline branch extrapolates on saturated basis
functions. ``out_of_grid_fraction`` measures how often that happens using the
REAL evolved memory references (``collect_memory_references``), not random
probes.

For each memory bank it takes the source layer's reference rows and, per
KANLinear in the bank, counts a row as "outside" when any input feature lies
beyond the active knot span ``kan.grid[:, spline_order:-spline_order]`` (its
min/max per input feature are exactly the grid-range endpoints).
"""

from typing import Iterable

import torch
import torch.nn as nn

from src.model.kan.kan_linear import KANLinear

__all__ = ["out_of_grid_fraction"]


@torch.no_grad()
def out_of_grid_fraction(
    mrkan_model: nn.Module,
    dataloader: Iterable,
    n_batches: int = 4,
) -> float:
    """Fraction of memory-edge reference rows lying outside the active grid span.

    Args:
        mrkan_model: a ``DirectHRecurrent`` wrapping an ``MRKAN`` core (accessed
            via ``mrkan_model.core``).
        dataloader: any iterable of ``[B, T, 1]`` batches (or ``(inputs, ...)``
            tuples); passed straight to ``collect_memory_references``.
        n_batches: batches to roll when collecting references.

    Returns:
        Overall outside fraction in ``[0, 1]`` (0.0 when there is nothing to
        measure).
    """
    core = mrkan_model.core
    refs = core.collect_memory_references(dataloader, n_batches=n_batches)

    total_outside = 0
    total_rows = 0
    for src_key, bank in core.cell.memory_banks.items():
        src = int(src_key)
        if src not in refs:
            continue
        R = refs[src]  # [N, layer_size]
        for per_item in bank.memory_kans.values():
            for kan in per_item:
                if not isinstance(kan, KANLinear):
                    continue
                # Active knots (drop the spline_order padding knots on each end).
                active = kan.grid[:, kan.spline_order : -kan.spline_order]  # [in, grid_size+1]
                lo = active[:, 0]   # [in]  min knot per input feature
                hi = active[:, -1]  # [in]  max knot per input feature
                Rd = R.to(active.device)
                outside = ((Rd < lo) | (Rd > hi)).any(dim=1)  # [N]
                total_outside += int(outside.sum().item())
                total_rows += Rd.shape[0]

    if total_rows == 0:
        return 0.0
    return total_outside / total_rows
