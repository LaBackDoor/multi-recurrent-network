"""Task 4 — DLinear / NLinear / RLinear canonical LTSF-Linear baselines.

Param count is the canonical anchor: channel-shared DLinear at L=336,H=96 has
exactly 2*(336*96 + 96) = 64704 parameters (seasonal + trend Linear(L,H)).
"""

import torch

from bench.models.dlinear import DLinear, NLinear, RLinear, count_params


def test_dlinear_shape_and_paramcount():
    m = DLinear(336, 96)
    assert m(torch.randn(4, 336, 1)).shape == (4, 96)
    assert count_params(m) == 2 * (336 * 96 + 96)  # 64704, shared seasonal+trend


def test_nlinear_rlinear_shapes():
    assert NLinear(336, 96)(torch.randn(2, 336, 1)).shape == (2, 96)
    assert RLinear(336, 96)(torch.randn(2, 336, 1)).shape == (2, 96)


def test_dlinear_kernel_argument():
    # kernel is configurable and does not change the (L, H) param budget
    m = DLinear(336, 96, kernel=13)
    assert m(torch.randn(2, 336, 1)).shape == (2, 96)
    assert count_params(m) == 64704
