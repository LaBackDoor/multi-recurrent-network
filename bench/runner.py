"""Single benchmark run: config dict -> trained model -> result + per-origin SE.

``run_one(cfg)`` is the deterministic unit of work the whole harness composes
(HPO, seeds, orchestration). The CLI (``python -m bench.runner``) writes the
result atomically: ``<run_id>.json.tmp`` then ``os.replace`` to ``<run_id>.json``
plus ``<run_id>.se.npy`` (per-origin squared errors for the Diebold-Mariano
test), so a crashed worker never leaves a partial file a resume would trust.

cfg schema: {run_id, model, L, H, hidden?, K?, mlp_hidden?, grid_size?, kernel?,
lr, batch, seed, dataset="etth1", device="cpu"|"cuda:i", max_epochs?, patience?,
sched_patience?, rate_schedule?, memory_init?, compile?}. ``rate_schedule``
("linear"|"geometric") and ``memory_init`` ("uniform"|"xavier") tune the
recurrent memory; ``compile`` (bool) torch.compiles the per-timestep cell.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from bench.data.download import ensure_etth1
from bench.data.ltsf import LTSFWindowDataset, fit_scaler, load_ett_frame
from bench.data.splits import informer_ett_borders
from bench.models.gridfix import out_of_grid_fraction
from bench.models.registry import build, count_params
from bench.train.loop import fit
from bench.train.metrics import per_origin_se
from bench.train.seed import seed_everything, set_determinism_env


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


@torch.no_grad()
def _evaluate(model, loader, device) -> Tuple[float, float]:
    """Standardized-space MSE and MAE over a loader."""
    model.eval()
    tot_se, tot_ae, n = 0.0, 0.0, 0
    for X, y in loader:
        X = X.to(device)
        y = y.to(device).squeeze(-1)
        pred = model(X)
        tot_se += ((pred - y) ** 2).sum().item()
        tot_ae += (pred - y).abs().sum().item()
        n += y.numel()
    return tot_se / n, tot_ae / n


def _make_datasets(L, H):
    raw = load_ett_frame(ensure_etth1())
    (tr_s, tr_e, _), (va_s, va_e, _), (te_s, te_e, _) = informer_ett_borders(
        len(raw), L, H, "h"
    )
    scaler = fit_scaler(raw, tr_s, tr_e)
    s = scaler.transform(raw).astype("float32")
    return (
        LTSFWindowDataset(s, tr_s, tr_e, L, H),
        LTSFWindowDataset(s, va_s, va_e, L, H),
        LTSFWindowDataset(s, te_s, te_e, L, H),
    )


def run_one(cfg: dict) -> Tuple[dict, np.ndarray]:
    """Train + evaluate one model config. Returns (result_dict, per_origin_se)."""
    set_determinism_env()
    seed_everything(int(cfg["seed"]))
    device = torch.device(cfg.get("device", "cpu"))
    L, H = int(cfg["L"]), int(cfg["H"])
    assert cfg.get("dataset", "etth1") == "etth1", "KT-1 runner is ETTh1-only"

    train_ds, val_ds, test_ds = _make_datasets(L, H)
    bs = int(cfg["batch"])
    train_loader = DataLoader(
        train_ds, batch_size=bs, shuffle=True, num_workers=0, drop_last=True
    )
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=0)

    model = build(
        cfg["model"],
        L,
        H,
        hidden=cfg.get("hidden"),
        K=cfg.get("K"),
        mlp_hidden=cfg.get("mlp_hidden"),
        grid_size=cfg.get("grid_size", 3),
        kernel=cfg.get("kernel", 25),
        rate_schedule=cfg.get("rate_schedule", "linear"),
        memory_init=cfg.get("memory_init", "uniform"),
        device=device,
    ).to(device)
    n_params = count_params(model)

    # Optional torch.compile of the recurrent CELL (opt-in via cfg["compile"]).
    # We compile the per-timestep cell, NOT the whole unrolled sequence: the cell
    # is a small fixed graph reused L times so it compiles fast, whereas whole-
    # sequence compile unrolls L=336 steps into one graph that is compile-time-
    # prohibitive. mode="reduce-overhead" (CUDA graphs) cannot wrap the cell -- the
    # sequence loop retains every step's output -- so we use the default backend.
    # Validated equivalent to eager in test_{mrn,mrkan}_fused.py::
    # test_compiled_*; ~2.5x for MR-KAN's b-spline context, ~1.15x for plain MRN,
    # on top of the ~3x hand-fusion. Linear baselines have no .core.cell -> skipped.
    if cfg.get("compile") and hasattr(model, "core") and hasattr(model.core, "cell"):
        # Each config runs in its own subprocess (no cross-run dynamo cache to
        # reset). torch.compile lazily compiles on the first cell call.
        model.core.cell.forward = torch.compile(model.core.cell.forward, dynamic=False)

    t0 = time.time()
    fit_res = fit(
        model,
        train_loader,
        val_loader,
        lr=float(cfg["lr"]),
        max_epochs=int(cfg.get("max_epochs", 200)),
        patience=int(cfg.get("patience", 20)),
        sched_patience=int(cfg.get("sched_patience", 10)),
        device=device,
    )
    wall = time.time() - t0

    test_mse, test_mae = _evaluate(model, test_loader, device)
    se = per_origin_se(model, test_ds, device)

    # Out-of-grid diagnostic (only on MR-KAN finals, to avoid HPO overhead):
    # fraction of real evolved memory states falling outside the spline knots.
    oog = None
    if cfg.get("diagnostics") and cfg["model"] == "mrkan_v1":
        oog = float(out_of_grid_fraction(model, train_loader, n_batches=4))

    result = {
        "run_id": cfg["run_id"],
        "model": cfg["model"],
        "config": cfg,
        "seed": int(cfg["seed"]),
        "n_params": int(n_params),
        "best_val": float(fit_res["best_val"]),
        "epochs_to_best": int(fit_res["epochs_to_best"]),
        "epochs_run": int(fit_res["epochs_run"]),
        "test_mse": float(test_mse),
        "test_mae": float(test_mae),
        "wall_clock_s": float(wall),
        "out_of_grid_frac": oog,
        "git_sha": _git_sha(),
        "torch": torch.__version__,
        "device": str(device),
    }
    return result, se


def main() -> None:
    ap = argparse.ArgumentParser(description="Run one bench config.")
    ap.add_argument("--config", required=True, help="path to a JSON config")
    ap.add_argument("--results-dir", required=True)
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)

    result, se = run_one(cfg)

    os.makedirs(args.results_dir, exist_ok=True)
    rid = cfg["run_id"]
    np.save(os.path.join(args.results_dir, f"{rid}.se.npy"), se)
    tmp = os.path.join(args.results_dir, f"{rid}.json.tmp")
    final = os.path.join(args.results_dir, f"{rid}.json")
    with open(tmp, "w") as f:
        json.dump(result, f, indent=2)
    os.replace(tmp, final)  # atomic


if __name__ == "__main__":
    main()
