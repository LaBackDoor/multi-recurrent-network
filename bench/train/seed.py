"""Reproducible seeding and determinism environment for the bench harness.

``set_determinism_env`` must run before the first CUDA op (and ideally before
``import torch``); ``bench.runner`` calls it at the very top of every run.
"""

import os
import random


def set_determinism_env() -> None:
    """Set env vars that must exist before the first CUDA op. Idempotent.

    ``CUBLAS_WORKSPACE_CONFIG`` is required for deterministic cuBLAS GEMMs under
    ``torch.use_deterministic_algorithms(True)``.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def seed_everything(seed: int) -> None:
    """Seed python/numpy/torch (+CUDA) and request deterministic algorithms.

    ``warn_only=True`` keeps ops without a deterministic kernel from hard-failing
    (they are logged instead); GPU bit-identity is therefore not guaranteed, so
    determinism unit tests run on CPU.
    """
    set_determinism_env()
    random.seed(seed)

    import numpy as np

    np.random.seed(seed)

    import torch

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        # Older torch or unsupported combo: determinism flag is best-effort.
        pass
