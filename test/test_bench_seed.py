import torch

from bench.train.seed import seed_everything, set_determinism_env


def test_seed_reproducible_cpu():
    seed_everything(123)
    a = torch.rand(5)
    seed_everything(123)
    b = torch.rand(5)
    assert torch.equal(a, b)


def test_determinism_env_idempotent():
    set_determinism_env()
    import os

    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    set_determinism_env()  # second call must not raise
