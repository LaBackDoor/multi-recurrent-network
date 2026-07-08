"""Random-search HPO (spec §7).

24 trials per model, deterministic per trial-seed sampling. Search space is
model-aware: log-uniform ``lr∈[1e-4,1e-2]`` for all; batch is throughput-viable
``{512,1024}`` for the recurrent models and ``{16,32,64}`` for the linear
baselines (see the spec's batch policy); MR-KAN also samples ``grid_size∈{3,5}``.
``dropout`` is fixed at 0 (none of the KT-1 architectures expose it). Trials use
a held-out selection init seed; the winner is retrained on the finals seeds.
"""

import numpy as np

RECURRENT_MODELS = {"mrn", "mrn_mlp_mem", "mrkan_v1"}
LINEAR_MODELS = {"dlinear", "nlinear", "rlinear"}

# Fixed per-model batch (not searched), from the throughput/memory sweep
# (scratchpad/bench_batch.py). The recurrent forward is a per-timestep
# Python->CUDA loop, so per-update wall-time is ~batch-independent (launch-bound)
# and per-GPU throughput is set by how many runs fit in memory.
#   - mrn is memory-light (0.65 GB/1024-sample) and a NON-gate baseline: a large
#     batch is probe-validated (better val, fewer updates) and fills memory, so 8192.
#   - MR-KAN's spline activations are ~9x heavier, so it is MEMORY-BOUND: a large
#     batch just trades packing for batch (net-neutral throughput) while cutting
#     gradient updates/epoch. Keeping batch 1024 and PACKING more runs fills the
#     GPU, keeps 56 updates/epoch, and stays on the validated recipe.
#   - The same-locus MRN+MLP control is MATCHED to MR-KAN's 1024 so C2 isolates
#     only the readout (spline vs MLP), not the batch.
RECURRENT_BATCH = {"mrn": 8192, "mrn_mlp_mem": 1024, "mrkan_v1": 1024}


def sample_space(model: str, trial_seed: int) -> dict:
    """Sample one hyperparameter draw for ``model`` deterministically."""
    rng = np.random.default_rng(trial_seed)
    if model in RECURRENT_MODELS:
        batch = RECURRENT_BATCH[model]
        if batch >= 4096:
            # Large batch needs a higher lr (~sqrt-batch scaling).
            lr = float(10.0 ** rng.uniform(-3.0, -1.5))  # [1e-3, ~3.2e-2]
        else:
            # Batch 1024 = the validated recipe; keep the original lr range so
            # the gate models (MR-KAN + control) carry no batch-extrapolation risk.
            lr = float(10.0 ** rng.uniform(-4.0, -2.0))  # [1e-4, 1e-2]
    else:
        lr = float(10.0 ** rng.uniform(-4.0, -2.0))  # linear: unchanged
        batch = int(rng.choice([16, 32, 64]))
    hp = {"lr": lr, "batch": batch}
    if model == "mrkan_v1":
        hp["grid_size"] = int(rng.choice([3, 5]))
    return hp


def hpo_configs(
    model: str,
    base_cfg: dict,
    n_trials: int = 24,
    selection_seed: int = 7,
    tag: str = "kt1",
) -> list:
    """Build ``n_trials`` HPO run configs for ``model``.

    ``base_cfg`` carries the fixed, non-searched fields (L, H, hidden, K,
    mlp_hidden, device, max_epochs, patience, dataset). Every trial uses
    ``selection_seed`` so selection is not confounded by init-seed variance.
    """
    cfgs = []
    for trial in range(n_trials):
        cfg = dict(base_cfg)
        cfg.update(sample_space(model, trial))
        cfg["model"] = model
        cfg["seed"] = selection_seed
        cfg["run_id"] = f"{tag}_{model}_hpo{trial:02d}"
        cfgs.append(cfg)
    return cfgs


def select_best(results: list) -> dict:
    """Return the result dict with the lowest validation loss (``best_val``)."""
    valid = [r for r in results if r.get("best_val") is not None]
    if not valid:
        raise ValueError("no valid HPO results to select from")
    return min(valid, key=lambda r: r["best_val"])
