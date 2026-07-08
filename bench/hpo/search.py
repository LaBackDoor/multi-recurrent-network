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


def sample_space(model: str, trial_seed: int) -> dict:
    """Sample one hyperparameter draw for ``model`` deterministically."""
    rng = np.random.default_rng(trial_seed)
    lr = float(10.0 ** rng.uniform(-4.0, -2.0))  # log-uniform [1e-4, 1e-2]
    if model in RECURRENT_MODELS:
        batch = int(rng.choice([512, 1024]))
    else:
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
