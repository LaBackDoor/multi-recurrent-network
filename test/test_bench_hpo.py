from bench.hpo.search import hpo_configs, sample_space, select_best


def test_hpo_configs_count_seed_and_space():
    base = {"L": 336, "H": 96, "hidden": [12], "K": 4, "device": "cuda:0"}
    cfgs = hpo_configs("mrkan_v1", base, n_trials=24, selection_seed=7)
    assert len(cfgs) == 24
    assert all(c["seed"] == 7 for c in cfgs)
    assert all(c["model"] == "mrkan_v1" for c in cfgs)
    assert {c["batch"] for c in cfgs} <= {512, 1024}  # recurrent batch set
    assert all("grid_size" in c and c["grid_size"] in (3, 5) for c in cfgs)
    assert all(1e-4 <= c["lr"] <= 1e-2 for c in cfgs)
    # run_ids unique, and draws are varied (not all identical)
    assert len({c["run_id"] for c in cfgs}) == 24
    assert len({(round(c["lr"], 6), c["batch"], c["grid_size"]) for c in cfgs}) > 10


def test_sample_space_linear_uses_small_batch():
    hp = sample_space("dlinear", 3)
    assert hp["batch"] in {16, 32, 64}
    assert "grid_size" not in hp


def test_select_best_picks_min_val():
    rs = [
        {"best_val": 0.5, "run_id": "a"},
        {"best_val": 0.3, "run_id": "b"},
        {"best_val": 0.4, "run_id": "c"},
    ]
    assert select_best(rs)["run_id"] == "b"
