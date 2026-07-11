"""Parallel orchestrator: run a matrix of bench configs across GPUs + CPU.

Each config runs as an isolated subprocess (``python -m bench.runner``) with a
device pinned via ``CUDA_VISIBLE_DEVICES`` and ``OMP_NUM_THREADS=1``. A per-device
semaphore caps concurrency: the recurrent runs are GPU launch-bound (each leaves
the GPU mostly idle), so several PACK onto one GPU to fill idle time
(see [[mrkan-recurrent-throughput]] / spec §10). Resume is validated — a config
is skipped only if its result JSON exists, parses, and matches the run_id.

Device tags in ``cfg["device"]`` are ``"cpu"``, ``"cuda:0"``, ``"cuda:1"``; the
launcher maps ``cuda:i`` to ``CUDA_VISIBLE_DEVICES=i`` and rewrites the child's
device to ``"cuda:0"`` (only that GPU is visible to the child).
"""

import concurrent.futures
import json
import os
import subprocess
import sys
import threading
import time
from typing import Optional


def _child_env_and_device(device_tag: str):
    if device_tag == "cpu":
        return "", "cpu"
    if device_tag.startswith("cuda:"):
        return device_tag.split(":", 1)[1], "cuda:0"
    raise ValueError(f"unknown device tag {device_tag!r}")


def _result_path(results_dir: str, run_id: str) -> str:
    return os.path.join(results_dir, f"{run_id}.json")


def _is_done(results_dir: str, cfg: dict, done_key: str = "test_mse") -> bool:
    """True only if a valid, matching result JSON already exists."""
    path = _result_path(results_dir, cfg["run_id"])
    if not os.path.exists(path):
        return False
    try:
        with open(path) as f:
            r = json.load(f)
        return r.get("run_id") == cfg["run_id"] and done_key in r
    except Exception:
        return False


def _launch(cfg: dict, results_dir: str, log_lock, log_path: str,
            runner_module: str = "bench.runner", done_key: str = "test_mse") -> bool:
    cvd, child_device = _child_env_and_device(cfg["device"])
    child_cfg = dict(cfg)
    child_cfg["device"] = child_device
    cfg_path = os.path.join(results_dir, f"_cfg_{cfg['run_id']}.json")
    with open(cfg_path, "w") as f:
        json.dump(child_cfg, f)

    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = cvd
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    repo = os.getcwd()
    env["PYTHONPATH"] = repo + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    t0 = time.time()
    proc = subprocess.run(
        [sys.executable, "-m", runner_module, "--config", cfg_path,
         "--results-dir", results_dir],
        env=env, capture_output=True, text=True,
    )
    dt = time.time() - t0
    ok = proc.returncode == 0 and _is_done(results_dir, cfg, done_key)
    with log_lock:
        with open(log_path, "a") as f:
            f.write(
                f"[{'OK' if ok else 'FAIL'}] {cfg['run_id']} {cfg['model']} "
                f"dev={cfg['device']} {dt:.0f}s\n"
            )
            if not ok:
                f.write(f"    rc={proc.returncode} stderr: {proc.stderr[-1200:]}\n")
    try:
        os.remove(cfg_path)
    except OSError:
        pass
    return ok


def run_matrix(
    configs: list,
    results_dir: str,
    device_slots: dict,
    log_path: Optional[str] = None,
    runner_module: str = "bench.runner",
    done_key: str = "test_mse",
) -> dict:
    """Run ``configs`` across devices with per-device concurrency caps.

    Args:
        configs: list of run configs; each must have ``run_id``, ``model``, and
            ``device`` (a key of ``device_slots``).
        results_dir: where ``<run_id>.json`` / ``.se.npy`` land.
        device_slots: ``{"cuda:0": 8, "cuda:1": 8, "cpu": 16}`` — max concurrent
            runs per device.
        log_path: progress/failure log (default ``<results_dir>/../orchestrate.log``).

    Returns:
        ``{"total", "ran", "ok", "results": {run_id: bool}}``.
    """
    os.makedirs(results_dir, exist_ok=True)
    if log_path is None:
        log_path = os.path.join(os.path.dirname(results_dir.rstrip("/")) or ".", "orchestrate.log")
    log_lock = threading.Lock()
    sems = {dev: threading.Semaphore(n) for dev, n in device_slots.items()}
    pending = [c for c in configs if not _is_done(results_dir, c, done_key)]

    def worker(cfg):
        if cfg["device"] not in sems:
            raise ValueError(f"config {cfg['run_id']} device {cfg['device']!r} not in device_slots")
        with sems[cfg["device"]]:
            return _launch(cfg, results_dir, log_lock, log_path, runner_module, done_key)

    total_slots = max(1, sum(device_slots.values()))
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=total_slots) as ex:
        futs = {ex.submit(worker, c): c for c in pending}
        for fut in concurrent.futures.as_completed(futs):
            cfg = futs[fut]
            results[cfg["run_id"]] = fut.result()

    return {
        "total": len(configs),
        "ran": len(pending),
        "ok": sum(1 for v in results.values() if v),
        "results": results,
    }


def load_results(results_dir: str) -> list:
    """Load all completed result dicts (with their per-origin SE path) from a dir."""
    out = []
    for name in sorted(os.listdir(results_dir)):
        if name.endswith(".json") and not name.startswith("_cfg_"):
            try:
                with open(os.path.join(results_dir, name)) as f:
                    r = json.load(f)
            except Exception:
                continue
            if "test_mse" in r:
                r["_se_path"] = os.path.join(results_dir, name[:-5] + ".se.npy")
                out.append(r)
    return out
