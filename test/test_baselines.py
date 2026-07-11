"""Tests for KT-R baselines (spec §6): stateful adapters, chrono GRU/LSTM, ESN ridge
readout, window models, and tier-S/tier-M param feasibility (Fable's measured widths)."""

import numpy as np
import torch

from bench.models import count_params
from bench.models.baselines import (
    build_esn, build_gru, build_ktr_mrkan, build_ktr_mrn, build_lstm, build_tcn,
    build_window_linear, fit_esn,
)
from bench.train.stateful import per_sequence_se, run_stateful

CPU = torch.device("cpu")


def test_mrn_adapter_in_stateful_interface():
    m = build_ktr_mrn(D=3, hidden=[4], K=2, device=CPU)
    state = m.init_state(2)
    X = torch.randn(2, 5, 3)
    pred, new_state = m.forward_seq(X, state)
    assert pred.shape == (2, 5)
    assert m.detach_state(new_state) is not None
    # integrates with the stateful eval loop
    se = run_stateful(m, X, torch.zeros(2, 5), burn_in=1, segment=3, device=CPU)
    assert se.shape == (2, 4)


def test_mrkan_adapter_geometric_and_stateful():
    """MR-KAN builder (post-T3): geometric memory ratios + stateful forward_seq work."""
    m = build_ktr_mrkan(D=3, hidden=[4], K=8, grid_size=3, device=CPU)
    bank = m.core.cell.memory_banks["0"]
    assert torch.allclose(bank.layer_link_ratios[:3],
                          torch.tensor([1.0, 0.5, 0.25]), atol=1e-6)
    pred, st = m.forward_seq(torch.randn(2, 5, 3), m.init_state(2))
    assert pred.shape == (2, 5) and m.detach_state(st) is not None


def test_gru_chrono_bias_is_spread():
    torch.manual_seed(0)  # chrono init draws U(1,tmax-1); seed for determinism
    m = build_gru(D=3, hidden=16, chrono_tmax=100.0, chrono=True)
    # PyTorch z gates the OLD state -> retention = z; chrono b_z = +log(U(1,99)) is
    # POSITIVE and spread, so the reset units RETAIN (sigmoid(b_z) high) -> long memory.
    z = dict(m.rnn.named_parameters())["bias_ih_l0"].detach()[16:32]
    assert (z >= -0.01).all() and z.std() > 0.5          # non-negative, widely spread
    assert torch.sigmoid(z).mean() > 0.7                  # avg retention >70% (NOT memoryless)
    # vanilla flag -> PyTorch default uniform(+-1/sqrt(H)) init: small, not chrono-spread
    v = dict(build_gru(D=3, hidden=16, chrono=False).rnn.named_parameters())
    assert v["bias_ih_l0"].detach()[16:32].abs().max() < 0.5


def test_lstm_chrono_forget_bias_positive_and_spread():
    m = build_lstm(D=3, hidden=16, chrono_tmax=100.0, chrono=True)
    b = dict(m.rnn.named_parameters())["bias_ih_l0"].detach()
    f = b[16:32]  # forget gate [i,f,g,o]
    assert f.mean() > 0 and f.std() > 0.1
    assert torch.allclose(b[0:16], -f)  # input gate = -forget


def test_gru_lstm_forward_shapes():
    for build, kind in [(build_gru, "gru"), (build_lstm, "lstm")]:
        m = build(D=4, hidden=8)
        pred, st = m.forward_seq(torch.randn(3, 7, 4), m.init_state(3))
        assert pred.shape == (3, 7)
        assert m.detach_state(st) is not None


def test_esn_ridge_fit_reduces_error_and_sets_readout():
    rng = np.random.default_rng(0)
    Xtr = rng.standard_normal((4000, 3)).astype("float32")
    Xva = rng.standard_normal((1500, 3)).astype("float32")
    tgt = lambda X: (0.7 * X[:, 0] + 0.3 * X[:, 1]).astype("float32")
    esn = build_esn(D=3, reservoir=40, seed=1)
    before = esn.readout.weight.detach().clone()
    res = fit_esn(esn, Xtr, tgt(Xtr), Xva, tgt(Xva), burn_in=100, device=CPU)
    assert res["best_val_mse"] < 0.5  # beats predict-mean (~0.58 var of target)
    assert not torch.allclose(esn.readout.weight.detach(), before)  # readout was set
    se = per_sequence_se(esn, Xva[None], tgt(Xva)[None], burn_in=100, segment=256, device=CPU)
    assert se.shape == (1,) and np.isfinite(se).all()


def test_window_models_forward_shape():
    wl = build_window_linear(L=20, D=8)
    tcn = build_tcn(D=8, channels=8, layers=3)
    X = torch.randn(5, 20, 8)
    assert wl(X).shape == (5,)
    assert tcn(X).shape == (5,)


def test_tier_s_param_feasibility_matches_fable():
    """Fable measured (D=8, K=12, tier-S): MRN linear-readout h=17 ~5271; GRU h=36
    ~5005; LSTM h=31 ~5116. Confirm the builders land in that ballpark."""
    mrn = build_ktr_mrn(D=8, hidden=[17], K=12, rate_schedule="geometric")
    assert 4800 < count_params(mrn) < 5800
    assert 4500 < count_params(build_gru(D=8, hidden=36)) < 5600
    assert 4600 < count_params(build_lstm(D=8, hidden=31)) < 5800
