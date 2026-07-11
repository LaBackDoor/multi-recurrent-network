"""Tests for HAR baselines (bench/models/har.py, spec §9.4-§9.5, §9.8).

The hard acceptance test reproduces the frozen §9.8 H=1 QLIKE of HAR-log-roll1008
within +-0.005 and requires it to beat persistence on all four headline assets.
Pure-metric tests always run; data-backed tests SKIP without the sha-pinned panel.
"""
import numpy as np
import pytest

from bench.models.har import (
    ROLL_WINDOW,
    har_log,
    har_log_roll,
    har_ols_levels,
    har_wls,
    persistence,
    positivity_floor,
    qlike,
    qlike_loss,
)

# frozen §9.8 references (H=1 QLIKE) -- [verified 2026-07-10]
PERSIST = {".SPX": 0.2608, ".FTSE": 0.3726, ".GDAXI": 0.2342, ".DJI": 0.2559}
OLS_FIX = {".SPX": 0.2786, ".FTSE": 0.2527, ".GDAXI": 0.1820, ".DJI": 0.2656}
LOG_FIX = {".SPX": 0.2115, ".FTSE": 0.2254, ".GDAXI": 0.1437, ".DJI": 0.2058}
LOG_ROLL = {".SPX": 0.2039, ".FTSE": 0.2227, ".GDAXI": 0.1438, ".DJI": 0.1995}
HEADLINE = tuple(LOG_ROLL)


# ----------------------------- metric logic -------------------------------


def test_qlike_zero_when_exact():
    y = np.array([0.5, 1.0, 2.0])
    assert qlike(y, y) == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(qlike_loss(y, y), 0.0)


def test_qlike_hand_value():
    # y=2, yhat=1 -> 2 - log(2) - 1
    assert qlike_loss(np.array([2.0]), np.array([1.0]))[0] == pytest.approx(
        2.0 - np.log(2.0) - 1.0
    )


def test_qlike_positive_and_requires_positive_inputs():
    rng = np.random.default_rng(0)
    y = rng.random(50) + 0.1
    yhat = rng.random(50) + 0.1
    assert np.all(qlike_loss(y, yhat) >= 0.0)  # QLIKE >= 0
    with pytest.raises(ValueError):
        qlike_loss(np.array([1.0, -1.0]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        qlike_loss(np.array([1.0]), np.array([0.0]))


# ----------------------------- data-backed --------------------------------


def _asset_or_skip(sym):
    try:
        from bench.data.rv_panel import load_asset, load_panel_frame

        return load_asset(load_panel_frame(), sym)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"RV panel unavailable: {exc}")


@pytest.mark.parametrize("sym", HEADLINE)
def test_har_log_roll1008_reproduces_spec_9_8(sym):
    """HARD acceptance test: HAR-log-roll1008 H=1 QLIKE within +-0.005 of §9.8."""
    a = _asset_or_skip(sym)
    fc = har_log_roll(a, window=ROLL_WINDOW)
    q = fc.qlike()
    assert abs(q - LOG_ROLL[sym]) <= 0.005, (
        f"{sym} HAR-log-roll QLIKE {q:.4f} vs §9.8 {LOG_ROLL[sym]:.4f} "
        f"(diff {q - LOG_ROLL[sym]:+.4f})"
    )


@pytest.mark.parametrize("sym", HEADLINE)
def test_har_log_roll_beats_persistence(sym):
    a = _asset_or_skip(sym)
    roll = har_log_roll(a).qlike()
    pers = persistence(a).qlike()
    assert roll < pers, f"{sym}: roll {roll:.4f} !< persistence {pers:.4f}"


@pytest.mark.parametrize("sym", HEADLINE)
def test_persistence_matches_spec(sym):
    a = _asset_or_skip(sym)
    p = persistence(a).qlike()
    # DJI/SPX reproduce to <1e-3; FTSE/GDAXI within a hair (calendar test set).
    assert abs(p - PERSIST[sym]) <= 0.012


@pytest.mark.parametrize("sym", HEADLINE)
def test_har_ols_levels_reproduces_spec(sym):
    a = _asset_or_skip(sym)
    q = har_ols_levels(a).qlike()
    assert abs(q - OLS_FIX[sym]) <= 0.005, f"{sym} OLS-levels {q:.4f} vs {OLS_FIX[sym]:.4f}"


@pytest.mark.parametrize("sym", HEADLINE)
def test_har_log_fix_reproduces_spec(sym):
    a = _asset_or_skip(sym)
    q = har_log(a).qlike()
    assert abs(q - LOG_FIX[sym]) <= 0.01, f"{sym} HAR-log {q:.4f} vs {LOG_FIX[sym]:.4f}"


def test_models_are_deterministic():
    a = _asset_or_skip(".SPX")
    for fn in (har_ols_levels, har_wls, har_log, har_log_roll):
        f1, f2 = fn(a), fn(a)
        assert np.array_equal(f1.y_pred, f2.y_pred)
        assert f1.qlike() == f2.qlike()


def test_forecasts_are_positive_and_clipped():
    a = _asset_or_skip(".SPX")
    floor = positivity_floor(a)
    assert floor > 0
    for fn in (har_ols_levels, har_wls, har_log, har_log_roll, persistence):
        fc = fn(a)
        assert np.all(fc.y_pred >= floor - 1e-18)
        assert np.all(fc.y_pred > 0)
        assert len(fc.y_pred) == len(fc.test_idx) == int(a.test_mask.sum())


def test_log_backtransform_applies_smearing():
    a = _asset_or_skip(".SPX")
    fc = har_log(a)
    # level forecast exceeds exp(z_pred): the +s^2/2 smearing is present & positive.
    assert np.all(fc.y_pred >= np.exp(fc.z_pred) - 1e-12)
    assert np.any(fc.y_pred > np.exp(fc.z_pred) * (1 + 1e-6))


def test_wls_improves_on_ols_levels():
    # WLS handles RV heteroskedasticity; should not be worse than OLS-levels here.
    a = _asset_or_skip(".SPX")
    assert har_wls(a).qlike() <= har_ols_levels(a).qlike()


def test_rmse_log_is_finite_and_reported():
    a = _asset_or_skip(".SPX")
    r = har_log_roll(a).rmse_log()
    assert np.isfinite(r) and 0.4 < r < 0.9  # log-RV RMSE is ~0.6 on these assets
