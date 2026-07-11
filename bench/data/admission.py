"""Pre-registered spectral admission criterion A1 ∧ A2 ∧ A3 (spec §9.2).

Frozen before any model run: a series is *admitted* into the RV/HAR benchmark iff
it has the mechanism's honest-home character -- long memory, a smooth long-tailed
ACF, and **no seasonal comb**. The same rule admits the RV panel (24/24) and
rejects ETTh1 (the pre-registered negative control) at ~20x threshold separation.

* **A1 long memory (GPH).** Log-periodogram regression with ``m = floor(T^0.6)``
  Fourier frequencies. Admit iff ``d_hat in [0.2, 0.8]`` and
  ``d_hat - 1.645*SE > 0.10`` (``SE = max(OLS, asymptotic)``).
* **A2 smooth long-tailed ACF.** Tail mass ``sum_{11..250}|rho| / sum_{1..250}|rho|
  >= 0.50`` and max ACF rebound over ``k in [2,100] <= 0.10`` (the anti-seasonal-
  recall clause ETTh1 violates).
* **A3 no seasonal comb.** Daniell-smoothed (width 9) periodogram; for each
  calendar period ``P`` and harmonic ``h in {1,2,3}``, comb ratio =
  ``S(f) / median(local band)``. Admit iff ``max ratio < 6``.

The computation is a faithful port of the science supervisor's reference
(``scratchpad/admission_check.py``) and reproduces its frozen §9.2 verdicts
bit-for-bit. Per the reference, the working series is truncated to its **first
``train_frac`` (0.7)** -- the pre-registration's train definition (a one-time
spectral screen, distinct from the calendar modeling splits in ``rv_panel``).
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field

import numpy as np

__all__ = [
    "RHO_MAX", "DANIELL_WIDTH", "TRAIN_FRAC",
    "D_LO", "D_HI", "D_LOWER90_MIN", "TAIL_MASS_MIN", "REBOUND_MAX", "COMB_MAX",
    "DAILY_PERIODS", "HOURLY_PERIODS",
    "Admission", "acf", "gph", "daniell", "comb_ratios", "admit", "freeze_admission",
]

# --- frozen thresholds (spec §9.2) ---
RHO_MAX = 250
DANIELL_WIDTH = 9
TRAIN_FRAC = 0.7  # reference's train slice = first 70% of the series
D_LO, D_HI = 0.2, 0.8
D_LOWER90_MIN = 0.10
TAIL_MASS_MIN = 0.50
REBOUND_MAX = 0.10
COMB_MAX = 6.0

DAILY_PERIODS = (5, 21)  # RV panel (trading-day weekly/monthly)
HOURLY_PERIODS = (24, 168)  # ETTh1 negative control (daily/weekly)


def acf(z: np.ndarray, kmax: int) -> np.ndarray:
    """Sample autocorrelation ``rho[0..kmax]`` via FFT (``rho[0] = 1``)."""
    z = np.asarray(z, float)
    z = z - z.mean()
    n = len(z)
    f = np.fft.rfft(z, n=2 * n)
    ac = np.fft.irfft(f * np.conj(f))[: kmax + 1]
    return ac / ac[0]


def gph(z: np.ndarray, power: float = 0.6) -> tuple[float, float, float, int]:
    """GPH long-memory estimate. Returns ``(d_hat, se_ols, se_asymptotic, m)``.

    Log-periodogram regression of ``log I(lambda_j)`` on ``-log(4 sin^2(lambda_j/2))``
    over ``j = 1..m`` with ``m = floor(len(z)^power)``.
    """
    z = np.asarray(z, float)
    n = len(z)
    m = int(np.floor(n ** power))
    z = z - z.mean()
    per = np.abs(np.fft.rfft(z)) ** 2 / (2 * np.pi * n)
    lam = 2 * np.pi * np.arange(1, m + 1) / n
    intensity = per[1 : m + 1]
    X = -np.log(4 * np.sin(lam / 2) ** 2)
    Y = np.log(intensity)
    Xc = X - X.mean()
    d = float((Xc @ (Y - Y.mean())) / (Xc @ Xc))
    resid = (Y - Y.mean()) - d * Xc
    se_ols = float(np.sqrt(resid @ resid / (m - 2) / (Xc @ Xc)))
    se_asy = float(np.sqrt(np.pi ** 2 / 24.0 / (Xc @ Xc)))
    return d, se_ols, se_asy, m


def daniell(per: np.ndarray, w: int = DANIELL_WIDTH) -> np.ndarray:
    """Daniell (moving-average) periodogram smoother of width ``w``."""
    return np.convolve(per, np.ones(w) / w, mode="same")


def comb_ratios(z: np.ndarray, periods, w: int = DANIELL_WIDTH) -> dict[str, float]:
    """Comb ratios ``S(f)/median(local band)`` at ``h*f0`` for each period/harmonic.

    For each period ``P`` and harmonic ``h in {1,2,3}``, the local background band
    is ``[0.7f, 1.4f]`` excluding the peak +-``2w`` bins. Keys are ``"P=<P> h=<h>"``.
    """
    z = np.asarray(z, float)
    n = len(z)
    z = z - z.mean()
    per = np.abs(np.fft.rfft(z)) ** 2 / n
    Ssm = daniell(per[1:], w=w)  # drop DC
    out: dict[str, float] = {}
    for P in periods:
        for h in (1, 2, 3):
            fidx = h * n / P  # rfft-grid index of frequency h/P
            j = int(round(fidx)) - 1  # Ssm starts at freq index 1
            if j < 3 or j >= len(Ssm) - 3:
                continue
            lo, hi = int(0.7 * (j + 1)) - 1, int(1.4 * (j + 1)) - 1
            lo, hi = max(lo, 0), min(hi, len(Ssm))
            band = list(range(lo, max(lo, j - 2 * w))) + list(range(min(hi, j + 2 * w), hi))
            if len(band) < 8:
                continue
            out[f"P={P} h={h}"] = float(Ssm[j] / np.median(Ssm[band]))
    return out


@dataclass
class Admission:
    """Per-series admission verdict + the frozen A1/A2/A3 statistics (spec §9.2)."""

    d: float
    se: float
    d_lower90: float
    tail_mass: float
    rebound: float
    max_comb: float
    m: int
    n_train: int
    A1: bool
    A2: bool
    A3: bool
    comb: dict[str, float] = field(default_factory=dict)

    @property
    def admit(self) -> bool:
        return bool(self.A1 and self.A2 and self.A3)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["admit"] = self.admit
        return d


def admit(series, periods, *, train_frac: float = TRAIN_FRAC) -> Admission:
    """Evaluate A1 ∧ A2 ∧ A3 on the **first ``train_frac``** of ``series``.

    Args:
        series: The working series ``z`` (for RV data, ``log(rv5)``).
        periods: Calendar periods to probe for a seasonal comb (e.g. ``(5, 21)``
            for daily RV, ``(24, 168)`` for hourly ETTh1).
        train_frac: Leading fraction used as the admission-train slice; ``0.7``
            reproduces the frozen §9.2 verdicts.

    Returns:
        An :class:`Admission` with per-criterion statistics and the verdict.
    """
    z = np.asarray(series, float)
    z = z[: int(train_frac * len(z))]  # TRAIN SPLIT ONLY (reference: first 70%)
    T = len(z)

    d, se_ols, se_asy, m = gph(z)
    se = max(se_ols, se_asy)
    d_lower90 = d - 1.645 * se
    A1 = (D_LO <= d <= D_HI) and (d_lower90 > D_LOWER90_MIN)

    rho = acf(z, RHO_MAX)
    a = np.abs(rho[1:])
    tail_mass = float(a[10:].sum() / a.sum())
    r = rho[1 : 101]
    runmin = np.minimum.accumulate(r)
    rebound = float(np.max(r - np.concatenate(([r[0]], runmin[:-1]))))
    A2 = (tail_mass >= TAIL_MASS_MIN) and (rebound <= REBOUND_MAX)

    comb = comb_ratios(z, periods)
    max_comb = max(comb.values()) if comb else float("nan")
    A3 = max_comb < COMB_MAX

    return Admission(
        d=d, se=se, d_lower90=d_lower90, tail_mass=tail_mass, rebound=rebound,
        max_comb=max_comb, m=m, n_train=T, A1=bool(A1), A2=bool(A2), A3=bool(A3),
        comb=comb,
    )


def freeze_admission(
    out_json: str,
    panel,
    *,
    periods=DAILY_PERIODS,
    controls: dict | None = None,
    train_frac: float = TRAIN_FRAC,
) -> dict:
    """Compute admission for every panel series and write ``out_json`` (spec §9.2).

    Args:
        out_json: Destination path (e.g. ``experiments/rv/admission.json``).
        panel: Mapping ``symbol -> working series``. Values may be raw arrays or
            objects exposing a ``.z`` attribute (e.g. ``rv_panel.AssetSeries``).
        periods: Seasonal periods for the panel series (daily RV -> ``(5, 21)``).
        controls: Optional negative controls ``name -> (series, periods)`` (e.g.
            the ETTh1 OT/HUFL rejections), recorded alongside the panel verdicts.
        train_frac: Admission-train fraction (``0.7`` reproduces §9.2).

    Returns:
        The written record (also serialized to ``out_json``).
    """
    panel_out = {}
    for name, series in panel.items():
        z = getattr(series, "z", series)  # AssetSeries -> its log-rv5 series
        panel_out[name] = admit(z, periods, train_frac=train_frac).as_dict()

    controls_out = {}
    for name, (series, cper) in (controls or {}).items():
        controls_out[name] = admit(series, cper, train_frac=train_frac).as_dict()

    record = {
        "criterion": "A1 (GPH long memory) AND A2 (smooth long-tailed ACF) AND A3 (no seasonal comb)",
        "thresholds": {
            "d_range": [D_LO, D_HI],
            "d_lower90_min": D_LOWER90_MIN,
            "tail_mass_min": TAIL_MASS_MIN,
            "rebound_max": REBOUND_MAX,
            "comb_max": COMB_MAX,
            "rho_max": RHO_MAX,
            "daniell_width": DANIELL_WIDTH,
            "train_frac": train_frac,
        },
        "panel": panel_out,
        "controls": controls_out,
        "n_admitted": sum(v["admit"] for v in panel_out.values()),
        "n_total": len(panel_out),
    }
    os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(record, f, indent=2, sort_keys=True)
    return record
