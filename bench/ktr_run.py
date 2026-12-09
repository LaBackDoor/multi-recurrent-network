"""KT-R run: one (model, instance, seed) config -> per-sequence eNMSE (spec §2,§5,§7).

``run_ktr(cfg, spec)`` is the deterministic unit of work: it generates the instance's
train/val sequences and >=256 independent test sequences (data is instance-determined,
identical for every model; only the model init uses ``cfg['seed']``), trains via the
path for the model's kind (stateful TBPTT / ESN ridge / windowed), evaluates each test
sequence statefully after burn-in, and returns per-sequence eNMSE against the frozen
Bayes constants. The orchestrator composes it across the model x instance x seed matrix.
"""

from __future__ import annotations

import hashlib
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from bench.data.synth_integrator import InstanceSpec, eNMSE, generate_sequence
from bench.models import count_params
from bench.models.baselines import (
    build_esn, build_gru, build_ktr_mrkan, build_ktr_mrn, build_ktr_mrn_mlp_mem,
    build_lru, build_lstm, build_tcn, build_window_linear, fit_esn,
)
from bench.train.seed import seed_everything, set_determinism_env
from bench.train.stateful import fit_stateful, per_sequence_se


# name -> (builder(D, cfg, device) -> model, kind)
def _b(fn):
    return fn


KTR_BUILDERS = {
    "mrn_geom": (lambda D, c, dev: build_ktr_mrn(D, c["hidden"], c["K"], rate_schedule="geometric",
                                                 memory_init=c.get("memory_init", "uniform"), device=dev), "stateful"),
    # Within-mechanism ablation (review round 2): the SAME architecture with the LINEAR
    # rate ladder r_i=(i+1)/K instead of the geometric 2^-i. The linear ladder reaches
    # only ~K steps, so it cannot span to the slow truth timescale beyond the window --
    # isolates whether the geometric multi-timescale REACH is load-bearing, not merely
    # "a large fixed-state bank + nonlinear recurrence".
    "mrn_linear": (lambda D, c, dev: build_ktr_mrn(D, c["hidden"], c["K"], rate_schedule="linear",
                                                   memory_init=c.get("memory_init", "uniform"), device=dev), "stateful"),
    # Equal-reach control (review round 3): the SAME architecture with a ladder that
    # REACHES the same slowest timescale as the geometric one (tau_max ~ 2048) but spaces
    # its items LINEARLY in tau instead of logarithmically. It therefore cannot resolve
    # the fast truth timescales tau1/tau2 that the geometric log-spacing packs into its
    # early items -- isolating geometric SPACING from mere reach (mrn_linear loses both).
    "mrn_eqreach": (lambda D, c, dev: build_ktr_mrn(D, c["hidden"], c["K"], rate_schedule="equal_reach",
                                                    memory_init=c.get("memory_init", "uniform"), device=dev), "stateful"),
    "mrn_mlp_geom": (lambda D, c, dev: build_ktr_mrn_mlp_mem(D, c["hidden"], c["K"], mlp_hidden=c["mlp_hidden"],
                                                             grid_size=c.get("grid_size", 3), rate_schedule="geometric", device=dev), "stateful"),
    "mrkan_geom": (lambda D, c, dev: build_ktr_mrkan(D, c["hidden"], c["K"], grid_size=c.get("grid_size", 3),
                                                     rate_schedule="geometric", device=dev), "stateful"),
    "gru": (lambda D, c, dev: build_gru(D, c["hidden"], chrono=c.get("chrono", True),
                                        chrono_tmax=c.get("chrono_tmax", 2048.0), device=dev), "stateful"),
    "lstm": (lambda D, c, dev: build_lstm(D, c["hidden"], chrono=c.get("chrono", True),
                                          chrono_tmax=c.get("chrono_tmax", 2048.0), device=dev), "stateful"),
    "lru": (lambda D, c, dev: build_lru(D, c["hidden"], mlp_hidden=c.get("mlp_hidden"),
                                        chrono=c.get("chrono", True),
                                        chrono_tmax=c.get("chrono_tmax", 2048.0), device=dev), "stateful"),
    # Frozen-lambda LRU: same architecture as "lru" but the decays are held on the
    # chrono ladder (only B + readout train). The one-flag isolation of fixed-vs-learned
    # timescales within the identical recurrence family (addresses the review's
    # confounded-comparator concern for the "fixing does the work" claim).
    "lru_frozen": (lambda D, c, dev: build_lru(D, c["hidden"], mlp_hidden=c.get("mlp_hidden"),
                                               chrono=c.get("chrono", True), freeze_decay=True,
                                               chrono_tmax=c.get("chrono_tmax", 2048.0), device=dev), "stateful"),
    # Frozen-lambda REAL LRU: theta=0 so the channels are pure real EMAs at the fixed
    # ladder timescales (a fixed multi-timescale EMA bank of the input + learned nonlinear
    # readout). The CLEAN isolation of fixing the timescales (no fixed complex phases), and
    # the input-bank-only test (fixed input EMAs, no nonlinear hidden feedback bank).
    "lru_frozen_real": (lambda D, c, dev: build_lru(D, c["hidden"], mlp_hidden=c.get("mlp_hidden"),
                                                    chrono=c.get("chrono", True), freeze_decay=True,
                                                    real_decay=True, chrono_tmax=c.get("chrono_tmax", 2048.0),
                                                    device=dev), "stateful"),
    "esn": (lambda D, c, dev: build_esn(D, c["reservoir"], spectral_radius=c.get("spectral_radius", 0.9),
                                        leak=c.get("leak", 0.3), tau_max=c.get("tau_max", 2048.0),
                                        seed=c.get("seed", 0), device=dev), "esn"),
    # ESN-500 context/red-flag run (spec §6, non-gating): a larger multi-leak random-features
    # bank -- if it matches the champion, "random features suffice" is reported prominently.
    "esn_500": (lambda D, c, dev: build_esn(D, c.get("reservoir", 500), spectral_radius=c.get("spectral_radius", 0.9),
                                            leak=c.get("leak", "multi"), tau_max=c.get("tau_max", 2048.0),
                                            seed=c.get("seed", 0), device=dev), "esn"),
    "tcn": (lambda D, c, dev: build_tcn(D, channels=c.get("channels", 16), layers=c.get("layers", 4),
                                        kernel=c.get("kernel", 3), device=dev), "window"),
    "window_linear": (lambda D, c, dev: build_window_linear(c["L"], D, device=dev), "window"),
}


def _data_seed(idx: int, tag: str, i: int = 0) -> int:
    return int(hashlib.sha256(f"{idx}:{tag}:{i}".encode()).hexdigest(), 16) % (2**32)


def _gen_batch(spec: InstanceSpec, n: int, L: int, tag: str):
    """n independent instance-determined sequences, shaped [n, L, D] / [n, L]."""
    X = np.empty((n, L, spec.D), dtype=np.float32)
    Y = np.empty((n, L), dtype=np.float32)
    for i in range(n):
        x, y = generate_sequence(spec, L, _data_seed(spec.instance_idx, tag, i))
        X[i], Y[i] = x, y
    return X, Y


def make_data(spec: InstanceSpec, cfg: dict):
    """Instance-determined data (same for every model); returns train/val/test arrays.

    Train is one long sequence (split into TBPTT streams by ``fit_stateful``). Val and
    test are batches of independent sequences so stateful eval runs batched in a single
    forward pass (batch is free under the launch-bound Python-timestep loop; a single
    long val sequence would force batch-1 eval every epoch -- the dominant cost)."""
    trX, trY = generate_sequence(spec, cfg["train_len"], _data_seed(spec.instance_idx, "train"))
    vaX, vaY = _gen_batch(spec, int(cfg.get("n_val_seq", 8)), cfg["val_len"], "val")
    teX, teY = _gen_batch(spec, cfg["n_test_seq"], cfg["test_len"], "test")
    return (trX.astype(np.float32), trY.astype(np.float32)), (vaX, vaY), (teX, teY)


# --------------------------------------------------------------------------- #
# Windowed training/eval for the structural-check models (TCN, window-linear) #
# --------------------------------------------------------------------------- #
def _windows(X: np.ndarray, y: np.ndarray, L: int, t_start: int):
    """Windows x_{t-L+1:t} -> y_t for t in [t_start, N). Returns (Xw[M,L,D], yt[M])."""
    N = len(X)
    ts = np.arange(max(t_start, L - 1), N)
    Xw = np.stack([X[t - L + 1: t + 1] for t in ts])
    return Xw.astype(np.float32), y[ts].astype(np.float32)


def _windows_any(X, y, L, t_start):
    """Windows from a single [N,D] sequence or a batch [B,N,D] (concatenated)."""
    if X.ndim == 3:
        parts = [_windows(X[b], y[b], L, t_start) for b in range(X.shape[0])]
        return (np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts]))
    return _windows(X, y, L, t_start)


#: Cap on materialized windows (host RAM + the deep TCN's conv activations). 700k windows
#: x [625,8] is ~14 GB host and OOMs a batched forward; the window models are non-gating
#: structural checks and 150k windows vastly over-covers their <=10k params.
MAX_WINDOWS = 150_000


def _subsample(Xw, yw, cap, seed):
    if len(Xw) <= cap:
        return Xw, yw
    idx = np.random.default_rng(seed).choice(len(Xw), size=cap, replace=False)
    return Xw[idx], yw[idx]


@torch.no_grad()
def _batched_window_mse(model, Xw, yw, batch, device) -> float:
    """MSE of model over windows [M,L,D], evaluated in chunks (Xw/yw stay on host)."""
    se, n = 0.0, 0
    for k in range(0, len(Xw), batch):
        xb = torch.as_tensor(Xw[k:k + batch], dtype=torch.float32, device=device)
        yb = torch.as_tensor(yw[k:k + batch], dtype=torch.float32, device=device)
        se += float(((model(xb) - yb) ** 2).sum()); n += len(xb)
    return se / max(1, n)


def _fit_window(model, trX, trY, vaX, vaY, L, *, lr, max_epochs, patience, batch, device):
    Xw, yw = _windows_any(trX, trY, L, t_start=L - 1)
    Xw, yw = _subsample(Xw, yw, MAX_WINDOWS, seed=0)
    ds = TensorDataset(torch.from_numpy(Xw), torch.from_numpy(yw))
    loader = DataLoader(ds, batch_size=batch, shuffle=True, drop_last=True)
    vXw, vyw = _windows_any(vaX, vaY, L, t_start=L - 1)
    vXw, vyw = _subsample(vXw, vyw, MAX_WINDOWS, seed=1)  # bound the batched val forward
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, patience // 2))
    best, best_state, bad = float("inf"), None, 0
    import copy
    for _ in range(max_epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = ((model(xb.to(device)) - yb.to(device)) ** 2).mean()
            loss.backward(); opt.step()
        model.eval()
        v = _batched_window_mse(model, vXw, vyw, batch, device)  # chunked -> no OOM
        sched.step(v)
        if v < best - 1e-6:
            best, best_state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        model.load_state_dict(best_state)
    return {"best_val_mse": best}


@torch.no_grad()
def _window_per_sequence_se(model, teX, teY, L, burn_in, device) -> np.ndarray:
    """Per-sequence mean SE over steps [burn_in:], predicting y_t from its L-window."""
    model.eval()
    n = teX.shape[0]
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        Xw, yw = _windows(teX[i], teY[i], L, t_start=burn_in)
        out[i] = _batched_window_mse(model, Xw, yw, 512, device)  # chunked -> no OOM
    return out


# --------------------------------------------------------------------------- #
def run_ktr(cfg: dict, spec: InstanceSpec) -> Tuple[dict, np.ndarray]:
    """Train + evaluate one model on one instance/seed. Returns (result, per_seq_enmse)."""
    set_determinism_env()
    device = torch.device(cfg.get("device", "cpu"))
    burn_in, segment = cfg["burn_in"], cfg.get("segment", 256)
    build, kind = KTR_BUILDERS[cfg["model"]]
    (trX, trY), (vaX, vaY), (teX, teY) = make_data(spec, cfg)

    seed_everything(int(cfg["seed"]))
    model = build(spec.D, cfg, device)
    n_params = count_params(model) if isinstance(model, nn.Module) else 0

    t0 = time.time()
    if kind == "stateful":
        fit_res = fit_stateful(
            model, trX, trY, vaX, vaY, lr=float(cfg["lr"]),
            max_epochs=int(cfg.get("max_epochs", 60)), patience=int(cfg.get("patience", 12)),
            segment=segment, n_streams=int(cfg.get("n_streams", 8)), burn_in=burn_in,
            val_burn_in=cfg.get("val_burn_in"), device=device,
        )
        se = per_sequence_se(model, teX, teY, burn_in=burn_in, segment=segment, device=device)
    elif kind == "esn":
        fit_res = fit_esn(model, trX, trY, vaX, vaY, burn_in=burn_in,
                          val_burn_in=cfg.get("val_burn_in"), device=device)
        se = per_sequence_se(model, teX, teY, burn_in=burn_in, segment=segment, device=device)
    elif kind == "window":
        fit_res = _fit_window(model, trX, trY, vaX, vaY, cfg["L"], lr=float(cfg["lr"]),
                              max_epochs=int(cfg.get("max_epochs", 60)), patience=int(cfg.get("patience", 12)),
                              batch=int(cfg.get("batch", 256)), device=device)
        se = _window_per_sequence_se(model, teX, teY, cfg["L"], burn_in, device)
    else:
        raise ValueError(f"unknown kind {kind}")
    wall = time.time() - t0

    per_seq_enmse = eNMSE(se, spec)  # [n_test_seq]
    result = {
        "run_id": cfg["run_id"], "model": cfg["model"], "kind": kind,
        "instance_idx": spec.instance_idx, "seed": int(cfg["seed"]), "n_params": int(n_params),
        "mean_enmse": float(per_seq_enmse.mean()), "std_enmse": float(per_seq_enmse.std()),
        "best_val_mse": float(fit_res.get("best_val_mse", float("nan"))),
        "epochs_to_best": fit_res.get("epochs_to_best"),  # None for esn/window; diagnoses undertraining
        "epochs_run": fit_res.get("epochs_run"),
        "lambda_selected": fit_res.get("lambda_selected"),
        "floor_window_optimal": spec.floor_window_optimal,
        "floor_window_linear": spec.floor_window_linear,
        "competence_bar": spec.floor_window_optimal - cfg.get("comp_margin", 0.04),
        "wall_clock_s": float(wall), "config": {k: v for k, v in cfg.items() if k != "device"},
    }
    # Per-epoch learning curve (stateful models only): convert the val-MSE history to a
    # val-eNMSE curve with the frozen spec constants, so convergence speed / epochs-to-target
    # is directly comparable across models. lr_history audits the schedule anneal (Fable confound).
    vmh = fit_res.get("val_mse_history")
    if vmh:
        denom = spec.var_y - spec.sigma ** 2
        result["val_enmse_curve"] = [float((m - spec.sigma ** 2) / denom) for m in vmh]
        result["lr_history"] = fit_res.get("lr_history")
    return result, per_seq_enmse.astype(np.float64)


def main() -> None:
    """CLI: run one KT-R config (with an embedded frozen-spec path); write results
    atomically. Mirrors bench.runner so bench.orchestrate can drive it."""
    import argparse
    import json
    import os

    from bench.data.synth_integrator import load_instance

    ap = argparse.ArgumentParser(description="Run one KT-R config.")
    ap.add_argument("--config", required=True, help="JSON config incl. 'spec_path'")
    ap.add_argument("--results-dir", required=True)
    args = ap.parse_args()
    with open(args.config) as f:
        cfg = json.load(f)
    spec = load_instance(cfg["spec_path"])
    result, per_seq = run_ktr(cfg, spec)

    os.makedirs(args.results_dir, exist_ok=True)
    rid = cfg["run_id"]
    np.save(os.path.join(args.results_dir, f"{rid}.per_seq.npy"), per_seq)
    tmp = os.path.join(args.results_dir, f"{rid}.json.tmp")
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, os.path.join(args.results_dir, f"{rid}.json"))


if __name__ == "__main__":
    main()
