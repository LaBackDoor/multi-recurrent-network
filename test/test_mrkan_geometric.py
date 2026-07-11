"""Tests for the configurable memory-ratio ladder wired into MR-KAN, mirroring
test_mrn_geometric.py.

Structural note vs the MRN mirror: MRN's MemoryBank keeps THREE ratio buffers
(the human-readable ``layer_link_ratios`` plus the derived ``_ratios`` /
``_one_minus_ratios`` [1,K,1] views the fused update reads), and needs a
``_load_from_state_dict`` override to keep them in sync on load. MR-KAN's
KANMemoryBank keeps only the single persistent ``layer_link_ratios`` buffer and
reads ``layer_link_ratios.view(1, -1, 1)`` inline in ``update_memory`` -- there
is no derived view to desync -- so these tests assert on that one buffer and the
checkpoint-travel case works out of the box (no override required).

These guard the GEOMETRIC schedule (r_i = 2^-i) end-to-end: that it populates
every bank, that the default build stays bit-exact linear, that a geometric model
forwards finite output with fused==loop parity, that the schedule travels with the
checkpoint (loading into a default-built linear MR-KAN restores it), and that the
builder + registry paths wire it through.
"""
import pytest
import torch

from bench.models.mrn_mlp_mem import build_mrkan_v1, build_mrn_mlp_mem
from bench.models.registry import build
from src.model.kan import MRKAN

CPU = torch.device("cpu")


def _geom(K):
    return [2.0 ** -i for i in range(K)]


def _linear(K):
    return [(i + 1) / K for i in range(K)]


def _build_geo(hidden=8, H=16, K=8, seed=0):
    torch.manual_seed(seed)
    return MRKAN(
        nn_structure=[1, hidden, H],
        memory_structure=[K, K],
        memory_rates=_geom(K),
        kan_grid_range=(-3.0, 3.0),
        device=CPU,
    )


def test_geometric_ratios_populate_every_bank_buffer():
    """The geometric ladder must reach every memory bank's persistent
    layer_link_ratios buffer (the buffer update_memory reads), not just the
    layer-0 bank."""
    K = 12
    want = torch.tensor(_geom(K))
    banks = _build_geo(K=K).cell.memory_banks
    assert banks, "precondition: model has memory banks"
    for bank in banks.values():
        assert torch.allclose(bank.layer_link_ratios, want, atol=1e-6)


def test_default_ladder_is_linear_bit_exact():
    """No memory_rates -> the thesis-canonical (i+1)/K ladder, unchanged."""
    K = 12
    torch.manual_seed(0)
    m = MRKAN(nn_structure=[1, 8, 16], memory_structure=[K, K], device=CPU)
    want = torch.tensor(_linear(K))  # same float32 arithmetic the bank uses
    for bank in m.cell.memory_banks.values():
        assert torch.equal(bank.layer_link_ratios, want)


def test_geometric_forward_is_finite_and_fused_matches_loop():
    """A geometric MR-KAN forwards finite output on a small [B, T, 1] input, and
    the fused batched context path agrees with the per-item loop path -- so the
    geometric ratios drive both consistently."""
    model = _build_geo()
    x = torch.randn(3, 20, 1)
    state = model.init_state(3)

    model.set_fused_context(True)
    out_fused = model(x, states=state.clone())
    assert torch.isfinite(out_fused).all()
    assert out_fused.shape == (3, 20, 16)

    model.set_fused_context(False)
    out_loop = model(x, states=state.clone())
    torch.testing.assert_close(out_fused, out_loop, rtol=1e-5, atol=1e-6)

    # the toggle actually reached every bank
    model.set_fused_context(True)
    assert all(b.use_fused_context for b in model.cell.memory_banks.values())


def test_geometric_schedule_travels_with_checkpoint():
    """Footgun fix (verified for the KAN bank): a geometric checkpoint loaded
    into a DEFAULT-built (linear) MR-KAN of the same shape restores the geometric
    schedule -- it must NOT silently run linear. The KAN bank's layer_link_ratios
    is persistent and has no derived views, so this works with no load override."""
    K = 8
    geo = _build_geo(K=K, seed=1)
    torch.manual_seed(2)  # different weights, DEFAULT (linear) schedule
    default = MRKAN(nn_structure=[1, 8, 16], memory_structure=[K, K], device=CPU)

    want = torch.tensor(_geom(K))
    assert not torch.allclose(
        default.cell.memory_banks["0"].layer_link_ratios, want, atol=1e-6
    ), "precondition: default build is linear, not geometric"

    default.load_state_dict(geo.state_dict())

    for bank in default.cell.memory_banks.values():
        assert torch.allclose(bank.layer_link_ratios, want, atol=1e-6)
    # forwards identically to the source geometric model on the same init state
    x = torch.randn(3, 15, 1)
    state = geo.init_state(3)
    torch.testing.assert_close(
        default(x, states=state.clone()), geo(x, states=state.clone()),
        rtol=1e-6, atol=1e-6,
    )


def test_build_mrkan_v1_wires_geometric_and_defaults_linear():
    K = 12
    geo = build_mrkan_v1(336, 96, hidden=[8], K=K, rate_schedule="geometric")
    want_geo = torch.tensor(_geom(K))
    banks = geo.core.cell.memory_banks
    assert banks, "precondition: builder produced memory banks"
    for bank in banks.values():
        assert torch.allclose(bank.layer_link_ratios, want_geo, atol=1e-6)

    lin = build_mrkan_v1(336, 96, hidden=[8], K=K)  # default rate_schedule
    want_lin = torch.tensor(_linear(K))
    for bank in lin.core.cell.memory_banks.values():
        assert torch.equal(bank.layer_link_ratios, want_lin)


def test_build_mrn_mlp_mem_threads_rate_schedule():
    """The MLP-readout control shares the treatment's geometric memory ladder
    (the KANLinear edges are swapped for MLPEdges, but layer_link_ratios is the
    bank's own buffer and is untouched by that swap)."""
    K = 12
    m = build_mrn_mlp_mem(336, 96, hidden=[8], K=K, mlp_hidden=4, rate_schedule="geometric")
    want = torch.tensor(_geom(K))
    for bank in m.core.cell.memory_banks.values():
        assert torch.allclose(bank.layer_link_ratios, want, atol=1e-6)


def test_registry_wires_geometric_for_both_kan_models():
    K = 12
    want = torch.tensor(_geom(K))
    mrkan = build("mrkan_v1", 336, 96, hidden=[8], K=K, rate_schedule="geometric")
    for bank in mrkan.core.cell.memory_banks.values():
        assert torch.allclose(bank.layer_link_ratios, want, atol=1e-6)

    ctrl = build(
        "mrn_mlp_mem", 336, 96, hidden=[8], K=K, mlp_hidden=4, rate_schedule="geometric"
    )
    for bank in ctrl.core.cell.memory_banks.values():
        assert torch.allclose(bank.layer_link_ratios, want, atol=1e-6)

    # registry default stays linear
    lin = build("mrkan_v1", 336, 96, hidden=[8], K=K)
    want_lin = torch.tensor(_linear(K))
    for bank in lin.core.cell.memory_banks.values():
        assert torch.equal(bank.layer_link_ratios, want_lin)
