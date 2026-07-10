"""Tests for the configurable memory-ratio ladder + xavier memory init, and
their interaction with the fused memory-context path.

The fused branch's equivalence tests (test_mrn_fused.py) cover only the default
LINEAR ladder. These guard the GEOMETRIC schedule (r_i = 2^-i) end-to-end: that
it drives the *fused update buffers* (not merely the human-readable record), that
fused==loop and precompute==in-loop still hold for a geometric model, that xavier
memory init takes effect, and that the ratio buffers stay out of the state_dict.

Motivated by the kernel-vs-ACF analytic: the shipped linear K=4 ladder is blind
past lag ~11 while ETTh1's autocorrelation mass lives at lags >10 (daily=24).
"""
import pytest
import torch

from bench.models.recurrent import build_mrn_v0, memory_ratios
from src.model.cell import MemoryBank
from src.model.mrn import MRN

CPU = torch.device("cpu")


def _geom(K):
    return [2.0 ** -i for i in range(K)]


def _build_geo(hidden=21, K=8, init="xavier", seed=0):
    torch.manual_seed(seed)
    return MRN(
        nn_structure=[1, hidden, 96],
        memory_structure=[K, K],
        memory_rates=_geom(K),
        memory_weight_init=init,
        device=CPU,
    )


def test_geometric_ratios_populate_all_update_buffers():
    """The fused _ratios/_one_minus_ratios must be geometric, not hardcoded
    linear -- the exact trap the merge had to resolve."""
    K = 8
    want = torch.tensor(_geom(K))
    for bank in _build_geo(K=K).cell.memory_banks.values():
        assert torch.allclose(bank.layer_link_ratios, want, atol=1e-6)
        assert torch.allclose(bank._ratios.view(-1), want, atol=1e-6)
        assert torch.allclose(
            bank._one_minus_ratios.view(-1), 1.0 - want, atol=1e-6
        )


def test_default_ladder_is_linear_bit_exact():
    torch.manual_seed(0)
    m = MRN(nn_structure=[1, 12, 96], memory_structure=[4, 4], device=CPU)
    want = torch.tensor([(i + 1) / 4 for i in range(4)])  # 0.25,0.5,0.75,1.0 exact
    for bank in m.cell.memory_banks.values():
        assert torch.equal(bank._ratios.view(-1), want)


@pytest.mark.parametrize("precompute", [False, True])
def test_geometric_fused_matches_loop(precompute):
    """Fused GEMM (+ optional input-context precompute) equals the per-item loop
    for a geometric model, on the SAME initial memory."""
    m = _build_geo()
    x = torch.randn(4, 40, 1)
    state = m.init_state(4)

    m.set_fused_context(False)
    m.set_precompute_input_context(False)
    ref = m(x, states=state.clone())

    m.set_fused_context(True)
    m.set_precompute_input_context(precompute)
    got = m(x, states=state.clone())

    assert torch.allclose(ref, got, atol=1e-5, rtol=1e-4)


def test_xavier_memory_init_is_stronger_than_uniform():
    xav_max = max(
        p.abs().max().item()
        for b in _build_geo(init="xavier").cell.memory_banks.values()
        for p in b.memory_weights["1"]
    )
    uni_max = max(
        p.abs().max().item()
        for b in _build_geo(init="uniform").cell.memory_banks.values()
        for p in b.memory_weights["1"]
    )
    assert uni_max <= 0.011  # ~U(-0.01, 0.01), the thesis-canonical weak init
    assert xav_max > 0.1  # xavier is ~10-50x stronger (fixes the D2 imbalance)


def test_custom_ratios_shape_mismatch_raises():
    with pytest.raises(ValueError, match="custom_ratios must have shape"):
        MemoryBank(
            num_items=4,
            layer_size=3,
            target_layer_sizes={1: 5},
            custom_ratios=torch.tensor([0.5, 0.25]),
            device=CPU,
        )


def test_ratio_buffers_are_not_persisted():
    """persistent=False keeps pre-feature checkpoints strict-loadable."""
    keys = list(_build_geo().state_dict().keys())
    assert not any(
        name in k
        for k in keys
        for name in ("layer_link_ratios", "_ratios", "_one_minus_ratios")
    )


def test_memory_ratios_helper():
    assert memory_ratios(4, "linear") is None
    assert memory_ratios(8, "geometric") == _geom(8)
    with pytest.raises(ValueError):
        memory_ratios(4, "bogus")


def test_build_mrn_v0_wires_geometric_into_fused_buffer():
    m = build_mrn_v0(
        336, 96, hidden=[21], K=8, rate_schedule="geometric", memory_init="xavier"
    )
    bank = m.core.cell.memory_banks["0"]
    assert torch.allclose(bank._ratios.view(-1), torch.tensor(_geom(8)), atol=1e-6)
