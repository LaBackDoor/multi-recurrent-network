"""Tests for the configurable memory-ratio ladder + xavier memory init, and
their interaction with the fused memory-context path.

The fused branch's equivalence tests (test_mrn_fused.py) cover only the default
LINEAR ladder. These guard the GEOMETRIC schedule (r_i = 2^-i) end-to-end: that
it drives the *fused update buffers* (not merely the human-readable record), that
fused==loop and precompute==in-loop still hold for a geometric model, that xavier
memory init takes effect, and that the ratio buffers are persistent so a trained
schedule travels with the checkpoint (while pre-feature checkpoints still load).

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


def _run(model, x, state, backward):
    """Forward (+ optional backward); return (output, grads, final memory)."""
    model.zero_grad(set_to_none=True)
    out, final_state = model(x, states=state.clone(), return_state=True)
    grads = None
    if backward:
        out.square().mean().backward()
        grads = {
            name: p.grad.detach().clone()
            for name, p in model.named_parameters()
            if p.grad is not None
        }
    memory = {k: v.detach().clone() for k, v in final_state.memory_banks.items()}
    return out.detach().clone(), grads, memory


@pytest.mark.parametrize("precompute", [False, True])
def test_geometric_fused_matches_loop_output_state_and_grads(precompute):
    """For a GEOMETRIC model, the fused GEMM (+ optional input-context
    precompute) must match the per-item loop in output, final memory AND
    gradients -- BPTT through the geometric memory is the point of the fused
    work, so equivalence must hold on the backward pass too, not just outputs."""
    model = _build_geo()
    x = torch.randn(4, 40, 1)
    state = model.init_state(4)

    model.set_fused_context(False)
    model.set_precompute_input_context(False)
    out_loop, grads_loop, mem_loop = _run(model, x, state, backward=True)

    model.set_fused_context(True)
    model.set_precompute_input_context(precompute)
    out_fused, grads_fused, mem_fused = _run(model, x, state, backward=True)

    torch.testing.assert_close(out_fused, out_loop, rtol=1e-5, atol=1e-6)
    assert mem_loop.keys() == mem_fused.keys()
    for key in mem_loop:
        torch.testing.assert_close(mem_fused[key], mem_loop[key], rtol=1e-5, atol=1e-6)
    assert grads_loop.keys() == grads_fused.keys()
    assert grads_loop, "no parameter received a gradient"
    for name in grads_loop:
        torch.testing.assert_close(
            grads_fused[name], grads_loop[name], rtol=1e-4, atol=1e-6,
            msg=lambda m, n=name: f"gradient mismatch on {n}\n{m}",
        )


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


def test_geometric_schedule_travels_with_checkpoint():
    """Footgun fix: a geometric checkpoint loaded into a DEFAULT-built (linear)
    MRN of the same shape restores the geometric schedule -- it must NOT silently
    run linear."""
    geo = _build_geo(seed=1)
    torch.manual_seed(2)  # different weights, DEFAULT (linear) schedule
    default = MRN(nn_structure=[1, 21, 96], memory_structure=[8, 8], device=CPU)

    want = torch.tensor(_geom(8))
    assert not torch.allclose(
        default.cell.memory_banks["0"]._ratios.view(-1), want, atol=1e-6
    ), "precondition: default build is linear, not geometric"

    default.load_state_dict(geo.state_dict())

    for bank in default.cell.memory_banks.values():
        assert torch.allclose(bank._ratios.view(-1), want, atol=1e-6)
        assert torch.allclose(bank._one_minus_ratios.view(-1), 1.0 - want, atol=1e-6)
    # forwards identically to the source geometric model on the same init state
    x = torch.randn(3, 30, 1)
    state = geo.init_state(3)
    torch.testing.assert_close(
        default(x, states=state.clone()), geo(x, states=state.clone()),
        rtol=1e-6, atol=1e-6,
    )


def test_pre_feature_checkpoint_loads_strict():
    """A checkpoint predating the ratio buffers (no ratio keys) still loads under
    strict=True, keeping the built model's constructed schedule."""
    sd = _build_geo().state_dict()
    for k in list(sd):
        if any(n in k for n in ("layer_link_ratios", "_ratios", "_one_minus_ratios")):
            del sd[k]

    torch.manual_seed(3)
    fresh = MRN(nn_structure=[1, 21, 96], memory_structure=[8, 8], device=CPU)  # linear
    fresh.load_state_dict(sd, strict=True)  # must not raise on the absent buffers

    linear = torch.tensor([(i + 1) / 8 for i in range(8)])
    assert torch.allclose(
        fresh.cell.memory_banks["0"]._ratios.view(-1), linear, atol=1e-6
    ), "constructed linear schedule must survive a pre-feature load"


def test_partial_state_dict_rederives_views_from_record():
    """Hardening (Fable finding 2): a hand-filtered dict carrying layer_link_ratios
    but NOT the derived [1,K,1] views must not desync. The views are re-derived from
    the record on load, so the fused update (which reads _ratios) runs the schedule
    the record claims -- never the built model's linear default -- and the dropped
    keys are not reported missing."""
    geo_sd = _build_geo().state_dict()
    want = torch.tensor(_geom(8))
    # Drop only the derived views (leading dot excludes layer_link_ratios, which
    # also ends in "_ratios"); keep the human-readable geometric record.
    partial = {
        k: v for k, v in geo_sd.items()
        if not (k.endswith("._ratios") or k.endswith("._one_minus_ratios"))
    }
    assert any(k.endswith(".layer_link_ratios") for k in partial), "precondition"
    assert not any(k.endswith("._ratios") for k in partial), "precondition"

    torch.manual_seed(4)  # different weights, DEFAULT (linear) schedule
    linear_built = MRN(nn_structure=[1, 21, 96], memory_structure=[8, 8], device=CPU)
    result = linear_built.load_state_dict(partial, strict=False)

    assert result.missing_keys == [], "dropped view keys must be tolerated"
    assert result.unexpected_keys == []
    for bank in linear_built.cell.memory_banks.values():
        assert torch.allclose(bank.layer_link_ratios, want, atol=1e-6)
        # re-derived to match the record, NOT left at the linear default
        assert torch.allclose(bank._ratios.view(-1), want, atol=1e-6)
        assert torch.allclose(bank._one_minus_ratios.view(-1), 1.0 - want, atol=1e-6)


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
