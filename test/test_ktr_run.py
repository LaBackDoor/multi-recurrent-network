"""Integration smoke test for run_ktr (spec §2,§5): each model kind trains on a tiny
instance and returns a finite per-sequence eNMSE array. MR-KAN deferred to T3 wiring."""

import numpy as np
import pytest

from bench.data.synth_integrator import draw_instance, save_instance, load_instance
from bench.ktr_run import make_data, run_ktr

SHA = "ktr-test"


@pytest.fixture(scope="module")
def spec():
    return draw_instance(SHA, 0, estimate=True, mc_steps=150_000)


def _cfg(model, **over):
    c = dict(
        run_id=f"t_{model}", model=model, seed=0, device="cpu",
        train_len=3000, val_len=1500, n_test_seq=6, test_len=1500,
        burn_in=400, segment=128, n_streams=4, max_epochs=2, patience=2, lr=0.02,
        hidden=[4], K=4, mlp_hidden=6, reservoir=20, L=80, batch=64,
    )
    c.update(over)
    return c


def test_make_data_shapes(spec):
    (trX, trY), (vaX, vaY), (teX, teY) = make_data(spec, _cfg("mrn_geom"))
    assert trX.shape == (3000, spec.D) and teX.shape == (6, 1500, spec.D)
    assert teY.shape == (6, 1500)


@pytest.mark.parametrize("model,over", [
    ("mrn_geom", {}),          # hidden is a list of layer widths
    ("gru", {"hidden": 8}),    # RNN hidden is a scalar
    ("lstm", {"hidden": 8}),
    ("esn", {}),
    ("window_linear", {}),
    ("tcn", {}),
])
def test_run_ktr_each_kind_returns_finite_enmse(spec, model, over):
    res, per_seq = run_ktr(_cfg(model, **over), spec)
    assert per_seq.shape == (6,)
    assert np.isfinite(per_seq).all()
    assert res["model"] == model
    assert res["floor_window_optimal"] == spec.floor_window_optimal
    assert np.isfinite(res["mean_enmse"])


def test_instance_save_load_roundtrip(spec, tmp_path):
    p = str(tmp_path / "inst0.npz")
    save_instance(spec, p)
    s2 = load_instance(p)
    assert s2.taus == spec.taus and s2.sigma == spec.sigma
    assert s2.floor_window_optimal == spec.floor_window_optimal
    assert np.array_equal(s2.mix, spec.mix)
