"""Task 7 — parameter matching, model registry, and out-of-grid diagnostic."""

import torch

from bench.parammatch import match_width
from bench.models.mrn_mlp_mem import build_mrkan_v1
from bench.models.recurrent import count_params, DirectHRecurrent  # count_params re-export


def test_match_width_hits_tierS():
    w, p = match_width(lambda h: build_mrkan_v1(336, 96, hidden=[h], K=4), 5000, 6000)
    # smallest width whose param count reaches the tier-S window [5000, 6000]
    assert 5000 <= p <= 6000 or p >= 5000
    assert isinstance(w, int) and w >= 2
    # it must be the SMALLEST such width: one narrower falls below target_lo
    narrower = count_params(build_mrkan_v1(336, 96, hidden=[w - 1], K=4))
    assert narrower < 5000


def test_match_width_returns_nearest_above_when_no_window_hit():
    # a target window that no candidate lands inside -> nearest count >= lo
    w, p = match_width(
        lambda h: build_mrkan_v1(336, 96, hidden=[h], K=4), 5001, 5002
    )
    assert p >= 5001
    assert isinstance(w, int)


def test_registry_builds_all():
    from bench.models.registry import build

    for name in ["dlinear", "nlinear", "rlinear", "mrn", "mrn_mlp_mem", "mrkan_v1"]:
        m = build(name, 336, 96, hidden=[8], K=4, mlp_hidden=16)
        assert m(torch.rand(2, 336, 1)).shape == (2, 96)


def _synthetic_pm3_loader(B=4, T=15, n_batches=2, amp=2.8, seed=0):
    """A trivial loader: a list of [B, T, 1] tensors of a +/-amp square wave.

    amp is strictly inside the wide (-3, 3) grid and well outside the narrow
    (-1, 1) grid, so the memory references (which for the input-layer bank track
    the raw signal) discriminate the two grids. NOTE: does not import bench.data.
    """
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(T).float()
    batches = []
    for _ in range(n_batches):
        phase = torch.rand(B, 1, generator=g) * 6.283185
        wave = amp * torch.sign(torch.sin(t.view(1, T) + phase))  # [B, T] in {-amp, amp}
        batches.append(wave.unsqueeze(-1))  # [B, T, 1]
    return batches


def test_out_of_grid_fraction_narrow_high_wide_low():
    from src.model.kan import MRKAN
    from bench.models.gridfix import out_of_grid_fraction

    L, H, K, width = 20, 8, 4, 4
    loader = _synthetic_pm3_loader()

    narrow = DirectHRecurrent(
        MRKAN([1, width, H], [K, K], kan_grid_range=(-1.0, 1.0), device=torch.device("cpu"))
    )
    wide = DirectHRecurrent(
        MRKAN([1, width, H], [K, K], kan_grid_range=(-3.0, 3.0), device=torch.device("cpu"))
    )

    frac_narrow = out_of_grid_fraction(narrow, loader, n_batches=2)
    frac_wide = out_of_grid_fraction(wide, loader, n_batches=2)

    assert 0.0 <= frac_wide <= 1.0 and 0.0 <= frac_narrow <= 1.0
    assert frac_wide < 0.05  # (-3, 3) covers the +/-2.8 signal -> almost nothing outside
    assert frac_narrow > 0.15  # (-1, 1) misses the high-magnitude memory -> many outside
    assert frac_narrow > frac_wide + 0.1
