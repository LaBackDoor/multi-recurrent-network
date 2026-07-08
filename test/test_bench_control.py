"""Task 6 — MLPEdge + same-locus MRN+MLP control (V0b).

The control is byte-for-byte an MR-KAN v1 except each memory-bank KANLinear edge
is swapped for an MLPEdge at the identical locus, and the bank loop path is
forced (use_fused_context=False). After the swap NO KANLinear may remain.
"""

import torch

from src.model.kan.kan_linear import KANLinear
from bench.models.edges import MLPEdge
from bench.models.mrn_mlp_mem import build_mrkan_v1, build_mrn_mlp_mem


def test_mlpedge_shapes_and_ln_disable():
    assert MLPEdge(1, 8, 16, use_layernorm=True).layer_norm is None  # in=1 -> LN off
    assert MLPEdge(8, 8, 16, use_layernorm=True).layer_norm is not None
    assert MLPEdge(8, 8, 16, use_layernorm=True)(torch.rand(4, 8)).shape == (4, 8)
    # in=1 edge is still a valid drop-in [B,1] -> [B,out]
    assert MLPEdge(1, 8, 16, use_layernorm=False)(torch.rand(4, 1)).shape == (4, 8)


def test_control_same_locus_no_kan_edges():
    ctrl = build_mrn_mlp_mem(336, 96, hidden=[8], K=4, mlp_hidden=16)
    kans = [m for m in ctrl.modules() if isinstance(m, KANLinear)]
    assert len(kans) == 0  # every memory edge swapped -> zero KANLinear
    for bank in ctrl.core.cell.memory_banks.values():
        assert bank.use_fused_context is False  # loop path forced
    assert ctrl(torch.rand(2, 336, 1)).shape == (2, 96)


def test_control_edges_are_mlp_edges_with_matched_io():
    ctrl = build_mrn_mlp_mem(336, 96, hidden=[8], K=4, mlp_hidden=16)
    for bank in ctrl.core.cell.memory_banks.values():
        for tgt_key, per_item in bank.memory_kans.items():
            out = bank.target_layer_sizes[int(tgt_key)]
            for edge in per_item:
                assert isinstance(edge, MLPEdge)
                assert edge.in_features == bank.layer_size
                assert edge.out_features == out
                # LN disabled exactly when the source layer width is 1
                if bank.layer_size == 1:
                    assert edge.layer_norm is None
                else:
                    assert edge.layer_norm is not None


def test_v1_builds_with_grid_range():
    m = build_mrkan_v1(336, 96, hidden=[8], K=4)
    assert m(torch.rand(2, 336, 1)).shape == (2, 96)
    # v1 memory KANs carry the z-score grid range (-3, 3)
    kans = [mod for mod in m.modules() if isinstance(mod, KANLinear)]
    assert len(kans) > 0
    for kan in kans:
        assert kan.grid_range == (-3.0, 3.0)
