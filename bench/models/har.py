"""HAR realized-variance baselines (Corsi 2009), deterministic closed-form OLS.

The incumbent family for the RV/HAR benchmark (spec §9.4-§9.5). Every model is a
closed-form least-squares fit on the fixed ``{1,5,22}`` trailing-MA HAR design
(:func:`bench.data.rv_panel.har_features`); no torch, no seeds -- bit-reproducible.

Variants:

* :func:`har_ols_levels` -- OLS on ``rv5`` **levels** (fragile out-of-sample).
* :func:`har_wls` -- two-stage WLS on levels, weights ``1/fit^2`` (heteroskedastic).
* :func:`har_log` -- OLS on ``z = log(rv5)``; level forecast via log-normal
  smearing ``exp(z_hat + s^2/2)`` with ``s^2`` = train-residual variance.
* :func:`har_log_roll` -- HAR-log with a **daily rolling refit** on a trailing
  ``window`` (default 1008 ≈ 4y); per-refit in-window smearing. The gate anchor.
* :func:`persistence` -- random walk ``y_hat_t = rv5_{t-1}`` (the R0 floor).

Fixed-fit variants train on the **calendar-train** slice only (<= 2014-12-31);
the rolling variant refits on the trailing window (crossing val/train freely).
All level forecasts are clipped at :func:`positivity_floor` (half the smallest
train ``rv5``). Primary metric QLIKE ``y/yhat - log(y/yhat) - 1`` (Patton 2011).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bench.data.rv_panel import HAR_LAGS, har_features

__all__ = [
    "HARForecast", "qlike_loss", "qlike", "positivity_floor",
    "har_ols_levels", "har_wls", "har_log", "har_log_roll", "persistence",
    "ROLL_WINDOW",
]

ROLL_WINDOW = 1008  # ~4 trading years (spec §9.4)


def qlike_loss(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Per-observation QLIKE ``y/yhat - log(y/yhat) - 1`` on variance levels.

    Proxy-robust (Patton 2011); ``>= 0`` with equality iff ``y == yhat``. Both
    inputs must be strictly positive.
    """
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    if np.any(y_true <= 0) or np.any(y_pred <= 0):
        raise ValueError("QLIKE requires strictly positive y_true and y_pred")
    r = y_true / y_pred
    return r - np.log(r) - 1.0


def qlike(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean QLIKE over the sample."""
    return float(np.mean(qlike_loss(y_true, y_pred)))


@dataclass
class HARForecast:
    """One model's frozen test-split forecast + per-day QLIKE loss.

    ``qlike_series`` is the per-origin loss (the Diebold-Mariano input for
    ``bench.stats``); ``z_true``/``z_pred`` are log-RV for the secondary RMSE.
    """

    name: str
    test_idx: np.ndarray  # series indices of the scored test days
    y_true: np.ndarray  # rv5 levels
    y_pred: np.ndarray  # positive, clipped level forecast
    z_true: np.ndarray  # log(rv5_true)
    z_pred: np.ndarray  # log-scale conditional-mean forecast (pre-smearing)

    @property
    def qlike_series(self) -> np.ndarray:
        return qlike_loss(self.y_true, self.y_pred)

    def qlike(self) -> float:
        return float(np.mean(self.qlike_series))

    def rmse_log(self) -> float:
        """RMSE of the log-RV point forecast (secondary metric, spec §9.5)."""
        return float(np.sqrt(np.mean((self.z_true - self.z_pred) ** 2)))


# --------------------------- internals ------------------------------------


def _design(series: np.ndarray, lags=HAR_LAGS) -> np.ndarray:
    """Intercept + ``{lags}`` trailing-MA columns: ``[n, 1+len(lags)]`` (NaN early)."""
    F = har_features(series, lags)
    return np.column_stack([np.ones(len(series)), F])


def _fit_rows(asset, lags=HAR_LAGS) -> np.ndarray:
    """Calendar-train rows with complete lag history (train_mask & t>=max(lags))."""
    valid = np.arange(len(asset.z)) >= max(lags)
    return asset.train_mask & valid


def positivity_floor(asset) -> float:
    """Half the smallest strictly-positive train ``rv5`` -- the clip for forecasts."""
    return 0.5 * float(asset.rv5[asset.train_mask].min())


def _ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


# --------------------------- models ---------------------------------------


def har_ols_levels(asset, lags=HAR_LAGS) -> HARForecast:
    """HAR-OLS on ``rv5`` levels; single train fit, positivity-clipped."""
    rv = asset.rv5
    X = _design(rv, lags)
    fit = _fit_rows(asset, lags)
    beta = _ols(X[fit], rv[fit])
    floor = positivity_floor(asset)
    ti = np.where(asset.test_mask)[0]
    y_pred = np.maximum(X[ti] @ beta, floor)
    return HARForecast(
        "HAR-OLS-levels", ti, rv[ti], y_pred, asset.z[ti], np.log(y_pred),
    )


def har_wls(asset, lags=HAR_LAGS) -> HARForecast:
    """Two-stage HAR-WLS on levels: OLS -> weights ``1/fit^2`` -> weighted refit."""
    rv = asset.rv5
    X = _design(rv, lags)
    fit = _fit_rows(asset, lags)
    beta0 = _ols(X[fit], rv[fit])
    fitted = np.maximum(X[fit] @ beta0, positivity_floor(asset))
    w = 1.0 / fitted**2
    sw = np.sqrt(w)
    beta = _ols(X[fit] * sw[:, None], rv[fit] * sw)
    floor = positivity_floor(asset)
    ti = np.where(asset.test_mask)[0]
    y_pred = np.maximum(X[ti] @ beta, floor)
    return HARForecast(
        "HAR-WLS", ti, rv[ti], y_pred, asset.z[ti], np.log(y_pred),
    )


def har_log(asset, lags=HAR_LAGS) -> HARForecast:
    """HAR-log: OLS on ``log(rv5)``, single train fit; smeared level forecast."""
    z, rv = asset.z, asset.rv5
    X = _design(z, lags)
    fit = _fit_rows(asset, lags)
    beta = _ols(X[fit], z[fit])
    resid = z[fit] - X[fit] @ beta
    s2 = float(resid.var(ddof=0))  # train-residual smearing (spec §9.5)
    floor = positivity_floor(asset)
    ti = np.where(asset.test_mask)[0]
    z_pred = X[ti] @ beta
    y_pred = np.maximum(np.exp(z_pred + s2 / 2.0), floor)
    return HARForecast("HAR-log", ti, rv[ti], y_pred, z[ti], z_pred)


def har_log_roll(asset, window: int = ROLL_WINDOW, lags=HAR_LAGS) -> HARForecast:
    """HAR-log with a daily rolling refit on the trailing ``window`` (spec §9.4).

    For each test day at series index ``i``, refit OLS on the design rows in
    ``[i-window, i)`` (clipped to complete-history rows) and forecast day ``i``
    with per-refit in-window smearing. The pre-registered gate anchor
    (HAR-log-roll1008).
    """
    z, rv = asset.z, asset.rv5
    X = _design(z, lags)
    lo_bound = max(lags)
    floor = positivity_floor(asset)
    ti = np.where(asset.test_mask)[0]
    z_pred = np.empty(len(ti))
    y_pred = np.empty(len(ti))
    for m, i in enumerate(ti):
        j0 = max(i - window, lo_bound)
        beta = _ols(X[j0:i], z[j0:i])
        resid = z[j0:i] - X[j0:i] @ beta
        s2 = float(resid.var(ddof=0))
        zh = float(X[i] @ beta)
        z_pred[m] = zh
        y_pred[m] = max(np.exp(zh + s2 / 2.0), floor)
    return HARForecast("HAR-log-roll", ti, rv[ti], y_pred, z[ti], z_pred)


def persistence(asset) -> HARForecast:
    """Random-walk floor ``y_hat_t = rv5_{t-1}`` (spec §9.4 R0 anchor)."""
    rv = asset.rv5
    ti = np.where(asset.test_mask)[0]
    y_pred = rv[ti - 1]
    return HARForecast("persistence", ti, rv[ti], y_pred, asset.z[ti], np.log(y_pred))
