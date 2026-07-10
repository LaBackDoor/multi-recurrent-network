"""Pytest session bootstrap.

Imported before any test module (hence before ``import torch``), which is the
only point where CUDA-init-time and inductor-cache environment can still be set.

1. Set the cuBLAS determinism workspace config BEFORE torch initialises CUDA.
   ``torch.use_deterministic_algorithms(True)`` (enabled by
   ``bench.train.seed.seed_everything``) needs ``CUBLAS_WORKSPACE_CONFIG`` at
   CUDA-context init time; setting it mid-session is too late and warns on later
   GPU matmuls. The real harness runner sets the same variable per subprocess.
2. On Windows, pin inductor/triton cache dirs and fall back to the dynamic CUDA
   launcher so the torch.compile / fused-kernel tests don't trip MAX_PATH (long
   fused-kernel names under an 8.3-expanded %TEMP%) or the LLP64 32-bit-``long``
   pointer overflow in inductor's static launcher.
3. Guarantee the (gitignored) ETTh1.csv exists before the data tests read it, so
   CI (which starts with an empty data/ dir) fetches it once.
"""

import os
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

if sys.platform == "win32":
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "C:/ti")
    os.environ.setdefault("TRITON_CACHE_DIR", "C:/tc")
    # Inductor's static CUDA launcher passes 64-bit device pointers through a
    # C `long`, which is 32-bit on Windows (LLP64); allocations above 2 GiB then
    # raise "Python int too large to convert to C long". Fall back to dynamic.
    os.environ.setdefault("TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER", "0")

import pytest


@pytest.fixture(scope="session", autouse=True)
def _ensure_etth1():
    from bench.data.download import ensure_etth1

    ensure_etth1()
