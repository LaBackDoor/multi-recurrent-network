"""RV/HAR run: one (model, asset, seed) config -> per-observation QLIKE (spec §9).

``run_rv(cfg, asset)`` is the deterministic unit of work for the realized-variance
benchmark. It builds the model for ``cfg["model"]`` -- a closed-form HAR variant
(``bench.models.har``) or a recurrent model (``bench.models.baselines`` builder +
the KT-R stateful TBPTT trainer) -- fits it on the asset's calendar-train split,
predicts H=1 next-day RV on val (for champion selection) and test, and returns the
test QLIKE plus the per-observation QLIKE loss (the Diebold-Mariano input). The
orchestrator composes it across the model x asset x seed matrix (``done_key="qlike"``).

**Autoregressive, per-asset, H=1 only** (spec §9.3): input at day ``t`` is the
standardized ``log(rv5)_t`` (``D=1``, matched information set with HAR), target is
``log(rv5)_{t+1}``; state carries across the whole series (stateful, ``n_streams=1``).
The single fit is frozen through test (state keeps updating; no refits). HAR uses
its native daily rolling refit (``har_log_roll``).

**QLIKE is on variance LEVELS** (spec §9.5): recurrent/HAR-log forecasts are log-RV
conditional means, back-transformed with train-residual smearing ``exp(z_hat+s^2/2)``,
positivity-clipped (``positivity_floor``), then scored by :func:`bench.models.har.qlike`
against the true ``rv5`` levels. Secondary (reported, non-gated): RMSE of log-RV.

The H=1-only structure is deliberately factored so H=5/22 (mean over the next 5/22
days, HAR convention) could be added as a target transform without touching the model
path -- they are **not** implemented here (spec §9.3 scopes this deliverable to H=1).
"""

from __future__ import annotations

import dataclasses
import time
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from bench.models import count_params
from bench.models.baselines import (
    build_esn, build_gru, build_ktr_mrkan, build_ktr_mrn, build_ktr_mrn_mlp_mem,
    build_lstm, fit_esn,
)
from bench.models.har import (
    ROLL_WINDOW, har_log, har_log_roll, har_ols_levels, har_wls, persistence,
    positivity_floor, qlike, qlike_loss,
)
from bench.models.recurrent import memory_ratios
from bench.train.seed import seed_everything, set_determinism_env
from bench.train.stateful import fit_stateful

H = 1  # this deliverable implements next-day forecasting ONLY (spec §9.3)

# HAR baselines (closed-form, deterministic, CPU). Each maps (asset, cfg) -> HARForecast.
HAR_BUILDERS = {
    "persistence": lambda a, c: persistence(a),
    "har_ols": lambda a, c: har_ols_levels(a),
    "har_wls": lambda a, c: har_wls(a),
    "har_log": lambda a, c: har_log(a),
    "har_log_roll": lambda a, c: har_log_roll(a, window=int(c.get("roll_window", ROLL_WINDOW))),
}

# Recurrent models: builder(D, cfg, device) -> stateful model, and the training kind.
RECURRENT_BUILDERS = {
    "mrn_geom": (lambda D, c, dev: build_ktr_mrn(
        D, c["hidden"], c["K"], rate_schedule="geometric",
        memory_init=c.get("memory_init", "uniform"), device=dev), "stateful"),
    "mrkan_geom": (lambda D, c, dev: build_ktr_mrkan(
        D, c["hidden"], c["K"], grid_size=c.get("grid_size", 3),
        rate_schedule="geometric", device=dev), "stateful"),
    "mrn_mlp_geom": (lambda D, c, dev: build_ktr_mrn_mlp_mem(
        D, c["hidden"], c["K"], mlp_hidden=c["mlp_hidden"],
        grid_size=c.get("grid_size", 3), rate_schedule="geometric", device=dev), "stateful"),
    "gru": (lambda D, c, dev: build_gru(
        D, c["hidden"], chrono=c.get("chrono", True),
        chrono_tmax=c.get("chrono_tmax", 2048.0), device=dev), "stateful"),
    "lstm": (lambda D, c, dev: build_lstm(
        D, c["hidden"], chrono=c.get("chrono", True),
        chrono_tmax=c.get("chrono_tmax", 2048.0), device=dev), "stateful"),
    "esn": (lambda D, c, dev: build_esn(
        D, c["reservoir"], spectral_radius=c.get("spectral_radius", 0.9),
        leak=c.get("leak", 0.3), seed=int(c.get("seed", 0)), device=dev), "esn"),
}

MECHANISM_MODELS = ("mrn_geom", "mrkan_geom", "mrn_mlp_geom")


# --------------------------------------------------------------------------- #
# Autoregressive framing: (X[t]=z_std[t], y[t]=z_std[t+1]); split by TARGET day #
# --------------------------------------------------------------------------- #
def _asset_pairs(asset):
    """Standardized one-step-ahead pairs + per-target split indices.

    Returns ``(X[N-1,1], Y[N-1], train_i, val_i, test_i)`` where pair ``i`` inputs
    day ``i`` and targets day ``i+1``; the split arrays index pairs by the calendar
    split of the *predicted* day (contiguous blocks, val first-index == #train pairs).
    """
    z_std = asset.standardized().astype(np.float32)
    X = z_std[:-1, None]              # input at day t
    Y = z_std[1:].astype(np.float32)  # target = next day's standardized log-rv5
    target_split = asset.split[1:]    # split label of the predicted day
    train_i = np.where(target_split == "train")[0]
    val_i = np.where(target_split == "val")[0]
    test_i = np.where(target_split == "test")[0]
    if train_i.size == 0 or val_i.size == 0 or test_i.size == 0:
        raise ValueError(f"{asset.symbol!r}: empty split (train/val/test pairs required)")
    return X, Y, train_i, val_i, test_i


@torch.no_grad()
def _predict_all(model, X: np.ndarray, *, segment: int, device) -> np.ndarray:
    """Carry state across the FULL series once; return per-step predictions [N-1].

    Warms every model's state through the whole train+val history before the first
    test step (spec §9.3: 'burn-in is a non-issue'). Works for any stateful model
    (MRN/MR-KAN/GRU/LSTM/ESN) via the init_state/forward_seq/detach_state interface.
    """
    if isinstance(model, nn.Module):
        model.eval()
    Xt = torch.as_tensor(X, dtype=torch.float32)
    if Xt.dim() == 2:
        Xt = Xt.unsqueeze(0)          # [1, N, 1]
    N = Xt.shape[1]
    state = model.init_state(1)
    out, idx = [], 0
    while idx < N:
        j = min(idx + segment, N)
        pred, state = model.forward_seq(Xt[:, idx:j].to(device), state)  # [1, seg]
        out.append(pred.squeeze(0).float().cpu().numpy())
        state = model.detach_state(state)
        idx = j
    return np.concatenate(out)


def _timescale_mass(model, K: int) -> Optional[list]:
    """Per-memory-item readout weight mass (interpretability figure, spec §9.3).

    For the MRN family the memory readout is ``memory_weights.<tgt>.<item>`` (one
    weight per geometric ladder item); the L1 mass on item ``i`` measures how much
    the readout leans on timescale ``tau_i``. Compared in the report against HAR's
    fixed {1,5,22}. Best-effort: returns ``None`` for readouts we can't attribute
    (e.g. MR-KAN spline banks) so the report degrades gracefully.
    """
    core = getattr(model, "core", None)
    cell = getattr(core, "cell", None)
    banks = getattr(cell, "memory_banks", None)
    if banks is None:
        return None
    mass = np.zeros(K, dtype=float)
    found = False
    for bank in banks.values():
        for name, p in bank.named_parameters():
            parts = name.split(".")
            if parts[0] != "memory_weights" or len(parts) < 3:
                return None  # non-linear (KAN/MLP) readout -> not cleanly attributable
            try:
                item = int(parts[-1])
            except ValueError:
                return None
            if 0 <= item < K:
                mass[item] += float(p.detach().abs().sum().cpu())
                found = True
    return mass.tolist() if found else None


# --------------------------------------------------------------------------- #
# Log-RV -> variance-level QLIKE with train-residual smearing (spec §9.5)      #
# --------------------------------------------------------------------------- #
def _level_forecast(z_pred_cm: np.ndarray, s2: float, floor: float) -> np.ndarray:
    """exp(conditional-mean log-RV + s^2/2), positivity-clipped."""
    return np.maximum(np.exp(z_pred_cm + s2 / 2.0), floor)


def _run_har(cfg: dict, asset) -> dict:
    """Closed-form HAR variant: test QLIKE + per-obs loss + val QLIKE (champion sel)."""
    fn = HAR_BUILDERS[cfg["model"]]
    fc = fn(asset, cfg)                      # HARForecast on the real test split
    val_fc = fn(_valmode_asset(asset), cfg)  # same model scored on the VAL calendar
    tti = fc.test_idx
    return {
        "qlike": fc.qlike(),
        "val_qlike": val_fc.qlike(),
        "rmse_log": fc.rmse_log(),
        "best_val_mse": float("nan"),
        "per_obs": fc.qlike_series.astype(np.float64),
        "test_dates": _to_epoch_days(asset.dates[tti]),
        "n_params": 4,                       # intercept + {1,5,22}
        "timescale_mass": None,
    }


def _valmode_asset(asset):
    """Asset copy whose ``test`` split covers the VAL calendar (train stats intact).

    HAR variants score ``asset.test_mask`` days and fit on ``asset.train_mask``;
    relabeling val->test (and the real test->'post') yields their val-set forecast
    for champion selection / the R1 margin, without refitting logic and without
    disturbing ``z_mean``/``z_std``/``positivity_floor`` (all train-derived)."""
    new_split = asset.split.copy()
    new_split[asset.split == "test"] = "post"
    new_split[asset.split == "val"] = "test"
    return dataclasses.replace(asset, split=new_split)


def _to_epoch_days(dates: np.ndarray) -> list:
    """datetime64 -> int days since epoch (compact, hashable panel-alignment keys)."""
    return np.asarray(dates, dtype="datetime64[D]").astype(np.int64).tolist()


def _run_recurrent(cfg: dict, asset) -> dict:
    """Stateful recurrent (or ESN) model: fit on train, score val + test H=1 QLIKE."""
    device = torch.device(cfg.get("device", "cpu"))
    segment = int(cfg.get("segment", 256))
    build, kind = RECURRENT_BUILDERS[cfg["model"]]

    X, Y, train_i, val_i, test_i = _asset_pairs(asset)
    first_val, last_val = int(val_i[0]), int(val_i[-1])
    train_X, train_y = X[:first_val], Y[:first_val]           # pairs targeting train days
    val_X, val_y = X[:last_val + 1], Y[:last_val + 1]         # warm through train, score val

    seed_everything(int(cfg["seed"]))
    model = build(1, cfg, device)
    n_params = count_params(model) if isinstance(model, nn.Module) else 0

    if kind == "stateful":
        fit = fit_stateful(
            model, train_X, train_y, val_X, val_y, lr=float(cfg["lr"]),
            max_epochs=int(cfg.get("max_epochs", 100)), patience=int(cfg.get("patience", 15)),
            segment=segment, n_streams=1, burn_in=int(cfg.get("burn_in", 250)),
            val_burn_in=first_val, device=device,
        )
        best_val_mse = float(fit.get("best_val_mse", float("nan")))
    elif kind == "esn":
        esn_burn = int(cfg.get("esn_burn", 250))
        lo = max(0, first_val - esn_burn)
        fit = fit_esn(model, train_X, train_y, X[lo:last_val + 1], Y[lo:last_val + 1],
                      burn_in=esn_burn, device=device)
        best_val_mse = float(fit.get("best_val_mse", float("nan")))
    else:
        raise ValueError(f"unknown recurrent kind {kind!r}")

    pred_all = _predict_all(model, X, segment=segment, device=device)  # standardized scale
    z_pred_all = pred_all * asset.z_std + asset.z_mean                 # log-RV conditional mean

    # train-residual smearing (log-RV): matches HAR-log's exp(z_hat + s^2/2)
    z_true_train = asset.z[train_i + 1]
    s2 = float(np.var(z_true_train - z_pred_all[train_i], ddof=0))
    floor = positivity_floor(asset)

    tti, vti = test_i + 1, val_i + 1
    y_true_test, z_true_test = asset.rv5[tti], asset.z[tti]
    z_pred_test = z_pred_all[test_i]
    y_pred_test = _level_forecast(z_pred_test, s2, floor)
    y_pred_val = _level_forecast(z_pred_all[val_i], s2, floor)

    per_obs = qlike_loss(y_true_test, y_pred_test).astype(np.float64)
    return {
        "qlike": float(np.mean(per_obs)),
        "val_qlike": qlike(asset.rv5[vti], y_pred_val),
        "rmse_log": float(np.sqrt(np.mean((z_true_test - z_pred_test) ** 2))),
        "best_val_mse": best_val_mse,
        "val_mse_curve": fit.get("val_mse_history"),   # per-epoch val MSE (update-efficiency curve)
        "epochs_to_best": fit.get("epochs_to_best"),
        "epochs_run": fit.get("epochs_run"),
        "per_obs": per_obs,
        "test_dates": _to_epoch_days(asset.dates[tti]),
        "n_params": int(n_params),
        "timescale_mass": _timescale_mass(model, int(cfg.get("K", 12)))
        if cfg["model"] in MECHANISM_MODELS else None,
    }


# --------------------------------------------------------------------------- #
def run_rv(cfg: dict, asset) -> Tuple[dict, np.ndarray]:
    """Train + evaluate one model on one asset. Returns ``(result, per_obs_qlike)``.

    ``result`` carries the primary test QLIKE (``done_key="qlike"``), the val QLIKE
    (champion selection + R1 margin), RMSE-log, test dates (panel alignment), param
    count, and -- for mechanism models -- the per-timescale readout mass. The second
    return is the per-observation QLIKE loss series (the Diebold-Mariano unit)."""
    set_determinism_env()
    t0 = time.time()
    if cfg["model"] in HAR_BUILDERS:
        core = _run_har(cfg, asset)
        kind = "har"
    elif cfg["model"] in RECURRENT_BUILDERS:
        core = _run_recurrent(cfg, asset)
        kind = RECURRENT_BUILDERS[cfg["model"]][1]
    else:
        raise ValueError(f"unknown model {cfg['model']!r}")
    wall = time.time() - t0

    per_obs = np.asarray(core.pop("per_obs"), dtype=np.float64)
    result = {
        "run_id": cfg["run_id"], "model": cfg["model"], "kind": kind,
        "asset": asset.symbol, "seed": int(cfg.get("seed", 0)),
        "H": H, "n_test": int(per_obs.size),
        "wall_clock_s": float(wall),
        "config": {k: v for k, v in cfg.items() if k != "device"},
        **core,
    }
    return result, per_obs


def main() -> None:
    """CLI: run one RV config; write ``<run_id>.json`` + ``<run_id>.per_obs.npy``
    atomically. Mirrors ``bench.ktr_run.main`` so ``bench.orchestrate.run_matrix``
    drives it (``done_key="qlike"``)."""
    import argparse
    import json
    import os

    from bench.data.rv_panel import load_asset, load_panel_frame

    ap = argparse.ArgumentParser(description="Run one RV/HAR config.")
    ap.add_argument("--config", required=True, help="JSON config incl. 'asset'")
    ap.add_argument("--results-dir", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)

    df = load_panel_frame(cfg.get("panel_path"))
    asset = load_asset(df, cfg["asset"])
    result, per_obs = run_rv(cfg, asset)

    os.makedirs(args.results_dir, exist_ok=True)
    rid = cfg["run_id"]
    np.save(os.path.join(args.results_dir, f"{rid}.per_obs.npy"), per_obs)
    tmp = os.path.join(args.results_dir, f"{rid}.json.tmp")
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, os.path.join(args.results_dir, f"{rid}.json"))


if __name__ == "__main__":
    main()
