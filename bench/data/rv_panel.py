"""Oxford-Man realized-variance panel: parse, per-asset series, calendar splits,
train-only standardization, and HAR design matrices (spec §9.1-§9.3).

The raw ``MAN_data.csv`` is loaded via :func:`bench.data.download.ensure_rv_panel`
(sha-pinned). The target measure is ``rv5`` (OMI 5-min realized variance); the
working series is ``z = log(rv5)``. Non-finite / non-positive ``rv5`` rows are
dropped per asset. The stray ``2020-02-01`` row is dropped (coverage ends
``2020-01-31`` by construction -- pre-COVID; scope the claim).

**Two distinct "train" notions, on purpose:**

* Modeling splits (this module) are **calendar**: train <= 2014-12-31,
  val 2015-01-01..2016-12-31, test 2017-01-01..2020-01-31 -- literature-comparable
  and used for HAR/NN fitting + evaluation. Standardization uses **calendar-train
  stats only** (no leakage).
* The admission screen (``bench.data.admission``) uses the pre-registration's
  **first-70%** train slice (the frozen §9.2 definition); it is a one-time
  spectral character test, not part of the modeling pipeline.

The panel = symbols with >= 4000 finite-positive ``rv5`` observations (24 symbols),
headline four ``.SPX, .DJI, .FTSE, .GDAXI``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from bench.data.download import ensure_rv_panel

__all__ = [
    "TRAIN_END", "VAL_START", "VAL_END", "TEST_START", "TEST_END",
    "MIN_OBS", "HEADLINE", "HAR_LAGS",
    "AssetSeries", "load_panel_frame", "panel_symbols", "calendar_split",
    "load_asset", "load_panel", "har_features", "har_design",
]

# Calendar split borders (spec §9.3). Inclusive bounds at daily resolution.
TRAIN_END = np.datetime64("2014-12-31")
VAL_START = np.datetime64("2015-01-01")
VAL_END = np.datetime64("2016-12-31")
TEST_START = np.datetime64("2017-01-01")
TEST_END = np.datetime64("2020-01-31")  # the stray 2020-02-01 row is dropped

MIN_OBS = 4000
HEADLINE = (".SPX", ".DJI", ".FTSE", ".GDAXI")
HAR_LAGS = (1, 5, 22)  # daily / weekly / monthly (Corsi 2009)


def load_panel_frame(path: str | None = None) -> pd.DataFrame:
    """Load ``MAN_data.csv`` as a tidy ``[date, Symbol, rv5]`` frame.

    Dates are parsed as tz-naive (UTC wall time), the stray post-``2020-01-31``
    row is dropped, and rows are sorted by ``(Symbol, date)``. ``rv5`` is kept
    raw (finite/positive filtering happens per asset in :func:`load_asset`).

    Args:
        path: CSV path; defaults to the sha-verified cache via ``ensure_rv_panel``.
    """
    if path is None:
        path = ensure_rv_panel()
    df = pd.read_csv(path, usecols=["date", "Symbol", "rv5"])
    # parse_dates yields object dtype for these tz-offset stamps; force it.
    df["date"] = pd.to_datetime(df["date"], utc=True).dt.tz_localize(None)
    df = df[df["date"] <= pd.Timestamp(TEST_END)]
    df = df.sort_values(["Symbol", "date"], kind="stable").reset_index(drop=True)
    return df


def panel_symbols(df: pd.DataFrame, min_obs: int = MIN_OBS) -> list[str]:
    """Symbols with >= ``min_obs`` finite, positive ``rv5`` observations, sorted.

    Expected: 24 symbols at ``min_obs=4000`` (spec §9.1).
    """
    rv = df["rv5"].to_numpy(dtype=float)
    ok = np.isfinite(rv) & (rv > 0)
    counts = df.loc[ok, "Symbol"].value_counts()
    return sorted(counts.index[counts >= min_obs].tolist())


def calendar_split(dates: np.ndarray) -> np.ndarray:
    """Per-row split label in {"train","val","test",""} from the calendar borders."""
    dates = np.asarray(dates, dtype="datetime64[ns]")
    out = np.full(dates.shape, "", dtype=object)
    out[dates <= TRAIN_END] = "train"
    out[(dates >= VAL_START) & (dates <= VAL_END)] = "val"
    out[(dates >= TEST_START) & (dates <= TEST_END)] = "test"
    return out.astype("<U5")


@dataclass
class AssetSeries:
    """One asset's finite-positive ``rv5`` series with calendar splits.

    ``z = log(rv5)`` is the working series. ``z_mean``/``z_std`` are computed on
    the **calendar-train** rows only; :meth:`standardized` applies them to the
    whole series (val/test transformed with train stats -- no leakage).
    """

    symbol: str
    dates: np.ndarray  # datetime64[ns], sorted
    rv5: np.ndarray  # raw levels (> 0)
    z: np.ndarray  # log(rv5)
    split: np.ndarray  # <U5 labels aligned to rows
    z_mean: float  # train-only
    z_std: float  # train-only

    def mask(self, which: str) -> np.ndarray:
        return self.split == which

    @property
    def train_mask(self) -> np.ndarray:
        return self.split == "train"

    @property
    def val_mask(self) -> np.ndarray:
        return self.split == "val"

    @property
    def test_mask(self) -> np.ndarray:
        return self.split == "test"

    def standardized(self) -> np.ndarray:
        """``(z - z_mean) / z_std`` -- train stats applied to the full series."""
        return (self.z - self.z_mean) / self.z_std

    def __len__(self) -> int:
        return len(self.z)


def load_asset(df: pd.DataFrame, symbol: str) -> AssetSeries:
    """Build an :class:`AssetSeries` for ``symbol`` from a panel frame.

    Rows with non-finite or non-positive ``rv5`` are dropped; the remainder is
    sorted by date. ``z_mean``/``z_std`` come from the calendar-train rows only.
    """
    sub = df[df["Symbol"] == symbol].sort_values("date", kind="stable")
    rv = sub["rv5"].to_numpy(dtype=float)
    dates = sub["date"].to_numpy(dtype="datetime64[ns]")
    ok = np.isfinite(rv) & (rv > 0)
    rv = rv[ok]
    dates = dates[ok]
    if rv.size == 0:
        raise ValueError(f"no finite positive rv5 rows for {symbol!r}")
    z = np.log(rv)
    split = calendar_split(dates)
    train = split == "train"
    if not train.any():
        raise ValueError(f"{symbol!r} has no calendar-train rows")
    z_mean = float(z[train].mean())
    z_std = float(z[train].std(ddof=0))
    return AssetSeries(
        symbol=symbol, dates=dates, rv5=rv, z=z, split=split,
        z_mean=z_mean, z_std=z_std,
    )


def load_panel(
    df: pd.DataFrame | None = None, symbols: list[str] | None = None
) -> dict[str, AssetSeries]:
    """Load every admitted-by-length symbol (or a given subset) as AssetSeries."""
    if df is None:
        df = load_panel_frame()
    if symbols is None:
        symbols = panel_symbols(df)
    return {s: load_asset(df, s) for s in symbols}


def har_features(series: np.ndarray, lags: tuple[int, ...] = HAR_LAGS) -> np.ndarray:
    """Trailing moving-average HAR regressors of a *past* series (spec §9.3).

    Returns ``F`` of shape ``[n, len(lags)]`` where
    ``F[t, k] = mean(series[t - lags[k] : t])`` -- the average of the ``lags[k]``
    values immediately *before* ``t`` (so row ``t`` are the regressors for
    predicting index ``t``, using no information at or after ``t``). Rows with
    ``t < max(lags)`` are ``NaN`` (insufficient history).

    Applied to ``z = log(rv5)`` this is the HAR-log design; applied to ``rv5`` it
    is the HAR-levels design.
    """
    series = np.asarray(series, dtype=float)
    n = series.size
    F = np.full((n, len(lags)), np.nan, dtype=float)
    cs = np.concatenate([[0.0], np.cumsum(series)])  # cs[i] = sum(series[:i])
    for k, lag in enumerate(lags):
        if lag < 1:
            raise ValueError(f"HAR lag must be >= 1, got {lag}")
        idx = np.arange(lag, n)
        F[idx, k] = (cs[idx] - cs[idx - lag]) / lag
    return F


def har_design(
    series: np.ndarray, lags: tuple[int, ...] = HAR_LAGS
) -> tuple[np.ndarray, np.ndarray]:
    """HAR design matrix + validity mask for regressing ``series[t]`` on its lags.

    Returns ``(F, valid)`` where ``F`` is the trailing-MA feature matrix from
    :func:`har_features` and ``valid`` is the boolean row mask
    ``t >= max(lags)`` (rows with complete history). The intercept is added by
    the model, not here.
    """
    F = har_features(series, lags)
    valid = np.arange(series.shape[0]) >= max(lags)
    return F, valid
