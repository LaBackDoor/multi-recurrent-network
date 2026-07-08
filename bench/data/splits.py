"""Canonical Informer 12/4/4 split borders for ETT datasets (spec sec 4.2).

The split is defined in raw-row coordinates. For ETTh (hourly) the base unit is
``12 * 30 * 24 = 8640`` rows (12 months); train = 1 unit, val = test = unit // 3
(4 months each). ETTm (15-minute) variants multiply the unit by 4.

Valid window *starts* for split k are ``range(start, stop - L - H + 1)`` so that
every window has room for its ``L`` input **and** its ``H`` target. The split
deliberately stops at the canonical border (row 14,400 for ETTh1), never a
silent fallback to ``len(df)`` -- this keeps the protocol comparable to the
literature and prevents train/val/test bleed.
"""
from __future__ import annotations


def informer_ett_borders(n: int, L: int, H: int, freq: str) -> list[tuple[int, int, int]]:
    """Return the canonical Informer 12/4/4 borders for an ETT series.

    Args:
        n: Number of available data rows (used only for a sanity assertion).
        L: Lookback / input window length.
        H: Forecast horizon (target length).
        freq: ``"h"`` for hourly ETTh (unit = 12*30*24) or ``"m"`` for ETTm
            (unit multiplied by 4).

    Returns:
        A list of three ``(start, stop, first_target_index)`` triples, one per
        split (train, val, test), where valid window starts are
        ``range(start, stop - L - H + 1)`` and ``first_target_index`` is the
        absolute row of the first forecast target (== ``start + L``).
    """
    if freq not in ("h", "m"):
        raise ValueError(f"freq must be 'h' (hourly ETTh) or 'm' (ETTm), got {freq!r}")
    unit = 12 * 30 * 24 * (4 if freq == "m" else 1)
    n_train = unit
    n_val = unit // 3
    n_test = unit // 3

    # Window START per split (train begins at 0; val/test begin L rows early so
    # their first target lands exactly on the split boundary, no wasted rows).
    border1s = [0, n_train - L, n_train + n_val - L]
    # Window END (exclusive) per split -- the canonical stop, never len(df).
    border2s = [n_train, n_train + n_val, n_train + n_val + n_test]

    assert border2s[-1] <= n, (
        f"canonical split stop {border2s[-1]} exceeds available rows {n}; "
        f"the series is too short for L={L}, H={H}, freq={freq!r}"
    )

    # first_target_index == start + L: L steps after each split's own start.
    # For val/test this equals border2s[k-1] (the previous split's end);
    # for train it is simply L (its start is 0).
    return [(border1s[k], border2s[k], border1s[k] + L) for k in range(3)]
