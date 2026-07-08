"""Pytest session bootstrap.

1. Set the cuBLAS determinism workspace config BEFORE torch initialises CUDA.
   ``torch.use_deterministic_algorithms(True)`` (enabled by
   ``bench.train.seed.seed_everything``) needs ``CUBLAS_WORKSPACE_CONFIG`` at
   CUDA-context init time; setting it mid-session is too late and warns on later
   GPU matmuls. conftest.py is imported before any test module (hence before
   ``import torch``), so this is the correct place to pin it. The real harness
   runner sets the same variable in each subprocess environment.
2. Guarantee the (gitignored) ETTh1.csv exists before the data tests read it,
   so CI (which starts with an empty data/ dir) fetches it once.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import pytest


@pytest.fixture(scope="session", autouse=True)
def _ensure_etth1():
    from bench.data.download import ensure_etth1

    ensure_etth1()
