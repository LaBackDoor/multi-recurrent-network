"""Parameter matching for the KT-1 tiers.

K (memory items per bank) is a fixed pre-registered constant; the hidden/MLP
width is the single param-match knob (spec §5.6). ``match_width`` sweeps widths
and returns the smallest one whose parameter count reaches ``target_lo``,
preferring the first that also lands within ``[target_lo, target_hi]``.
"""

from typing import Callable, Iterable, Tuple

import torch.nn as nn

from bench.models import count_params

__all__ = ["match_width"]


def match_width(
    builder: Callable[[int], nn.Module],
    target_lo: int,
    target_hi: int,
    widths: Iterable[int] = range(2, 65),
) -> Tuple[int, int]:
    """Pick the smallest width whose model has ``count_params >= target_lo``.

    Args:
        builder: callable ``width -> nn.Module``.
        target_lo: minimum acceptable parameter count.
        target_hi: upper end of the preferred window ``[target_lo, target_hi]``.
        widths: candidate widths to try, in ascending order.

    Returns:
        ``(chosen_width, param_count)``. If some width lands inside
        ``[target_lo, target_hi]`` the first such width is returned; otherwise
        the first width that merely reaches ``target_lo`` (nearest above the
        floor); if nothing reaches ``target_lo``, the largest width tried.
    """
    first_above_lo: Tuple[int, int] | None = None
    last: Tuple[int, int] | None = None
    for width in widths:
        params = count_params(builder(width))
        last = (width, params)
        if target_lo <= params <= target_hi:
            return (width, params)
        if params >= target_lo and first_above_lo is None:
            first_above_lo = (width, params)
    if first_above_lo is not None:
        return first_above_lo
    if last is None:
        raise ValueError("widths was empty; nothing to match")
    return last
