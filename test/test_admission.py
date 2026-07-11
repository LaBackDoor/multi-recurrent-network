"""Tests for the spectral admission criterion (bench/data/admission.py, spec §9.2).

The scientific crux: the SAME rule must admit long-memory series (synthetic fGn/
FARIMA and the real RV panel) and reject a seasonal comb (a strong sinusoid and
the pre-registered ETTh1 negative control). Synthetic tests always run; real-data
tests SKIP when the sha-pinned panel / ETTh1 are unavailable.
"""
import json

import numpy as np
import pytest

from bench.data.admission import (
    COMB_MAX,
    admit,
    freeze_admission,
)


def _farima_0d0(n: int, d: float, seed: int, burn: int = 2000) -> np.ndarray:
    """FARIMA(0,d,0): long-memory white-noise-driven series, no periodicity.

    ``x_t = sum_k psi_k eps_{t-k}`` with ``psi_0 = 1``, ``psi_k = psi_{k-1}(k-1+d)/k``.
    GPH recovers ~``d``; the ACF is smooth/long-tailed with no seasonal comb.
    """
    rng = np.random.default_rng(seed)
    N = n + burn
    psi = np.empty(N)
    psi[0] = 1.0
    for k in range(1, N):
        psi[k] = psi[k - 1] * (k - 1 + d) / k
    eps = rng.standard_normal(N)
    return np.convolve(eps, psi)[:N][burn:]


def _sinusoid(n: int, period: float, amp: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    return amp * np.sin(2 * np.pi * t / period) + rng.standard_normal(n)


# ------------------------- synthetic (always run) -------------------------


def test_fgn_long_memory_admits():
    x = _farima_0d0(6000, d=0.4, seed=7)
    r = admit(x, periods=[5, 21])
    assert r.A1 and r.A2 and r.A3 and r.admit
    assert 0.2 <= r.d <= 0.8 and r.d_lower90 > 0.10
    assert r.tail_mass >= 0.50 and r.rebound <= 0.10
    assert r.max_comb < COMB_MAX


def test_strong_sinusoid_rejects_on_A3():
    s = _sinusoid(4000, period=5.0, amp=3.0, seed=1)
    r = admit(s, periods=[5, 21])
    assert not r.A3 and not r.admit  # seasonal comb
    assert r.max_comb > COMB_MAX * 5  # comb ratio is enormous (~hundreds)


def test_admit_operates_on_train_frac_only():
    # A late-onset seasonal spike outside the first 70% must NOT affect the verdict.
    x = _farima_0d0(5000, d=0.4, seed=3)
    x2 = x.copy()
    x2[4000:] += 50.0 * np.sin(2 * np.pi * np.arange(1000) / 5.0)  # only in test tail
    assert admit(x, [5, 21]).as_dict() == admit(x2, [5, 21]).as_dict()


# --------------------------- real data (skip) -----------------------------

# spec §9.2 targets: (d_hat, admit). d within +-0.03; RV comb < 6; ETTh1 comb >> 6.
SPEC_RV = {".SPX": 0.639, ".DJI": 0.621, ".FTSE": 0.663, ".GDAXI": 0.700}


def _panel_or_skip():
    try:
        from bench.data.rv_panel import load_asset, load_panel_frame

        df = load_panel_frame()
        return df, load_asset
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"RV panel unavailable: {exc}")


def _ett_or_skip():
    import os

    import pandas as pd

    path = "data/ett/ETTh1.csv"
    if not os.path.exists(path):
        pytest.skip("ETTh1 not available")
    return pd.read_csv(path)


@pytest.mark.parametrize("sym", list(SPEC_RV))
def test_real_rv_headline_admits_with_spec_dhat(sym):
    df, load_asset = _panel_or_skip()
    r = admit(load_asset(df, sym).z, periods=[5, 21])
    assert r.admit, f"{sym} should ADMIT"
    assert 0.60 <= r.d <= 0.71, f"{sym} d_hat {r.d:.3f} outside [0.60,0.71]"
    assert abs(r.d - SPEC_RV[sym]) <= 0.03, f"{sym} d_hat {r.d:.3f} vs spec {SPEC_RV[sym]}"
    assert r.max_comb < COMB_MAX


def test_full_panel_admits_24_of_24():
    df, load_asset = _panel_or_skip()
    from bench.data.rv_panel import panel_symbols

    verdicts = {s: admit(load_asset(df, s).z, periods=[5, 21]).admit for s in panel_symbols(df)}
    n_admit = sum(verdicts.values())
    assert len(verdicts) == 24 and n_admit == 24, f"{n_admit}/24 admitted: {verdicts}"


def test_etth1_ot_rejects_on_comb():
    ett = _ett_or_skip()
    r = admit(ett["OT"].values, periods=[24, 168])
    assert not r.admit and not r.A3
    assert abs(r.d - 0.760) <= 0.03  # A1 passes; A3 kills it
    assert r.max_comb > 6.0 and r.max_comb > 30.0  # >> 6 (spec: 50.8)


def test_etth1_hufl_rejects_on_acf_and_comb():
    ett = _ett_or_skip()
    r = admit(ett["HUFL"].values, periods=[24, 168])
    assert not r.admit and not r.A2 and not r.A3
    assert abs(r.d - 0.425) <= 0.03
    assert r.rebound > 0.5  # spec: 0.937 -- fails the smooth-ACF clause
    assert r.max_comb > 30.0  # spec: 209.8


# ------------------------- freeze_admission JSON --------------------------


def test_freeze_admission_writes_verdicts(tmp_path):
    panel = {
        "LM1": _farima_0d0(5000, d=0.4, seed=11),
        "LM2": _farima_0d0(5000, d=0.35, seed=12),
    }
    controls = {"SIN": (_sinusoid(4000, 5.0, 3.0, seed=2), [5, 21])}
    out = str(tmp_path / "rv" / "admission.json")
    rec = freeze_admission(out, panel, periods=[5, 21], controls=controls)

    with open(out) as f:
        disk = json.load(f)
    assert disk == rec  # returned record == written file
    assert set(disk["panel"]) == {"LM1", "LM2"}
    assert all(disk["panel"][k]["admit"] for k in disk["panel"])
    assert disk["n_admitted"] == 2 and disk["n_total"] == 2
    assert disk["controls"]["SIN"]["admit"] is False
    # per-criterion stats present
    for k in ("d", "tail_mass", "rebound", "max_comb", "A1", "A2", "A3"):
        assert k in disk["panel"]["LM1"]


def test_freeze_admission_accepts_asset_series_duck_type(tmp_path):
    class _FakeAsset:
        def __init__(self, z):
            self.z = z

    panel = {"A": _FakeAsset(_farima_0d0(5000, d=0.4, seed=13))}
    out = str(tmp_path / "admission.json")
    rec = freeze_admission(out, panel, periods=[5, 21])
    assert rec["panel"]["A"]["admit"] is True
