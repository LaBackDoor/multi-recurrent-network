from bench.hpo.search import hpo_configs, sample_space, select_best


def test_hpo_configs_count_seed_and_space():
    base = {"L": 336, "H": 96, "hidden": [12], "K": 4, "device": "cuda:0"}
    cfgs = hpo_configs("mrkan_v1", base, n_trials=24, selection_seed=7)
    assert len(cfgs) == 24
    assert all(c["seed"] == 7 for c in cfgs)
    assert all(c["model"] == "mrkan_v1" for c in cfgs)
    assert {c["batch"] for c in cfgs} == {1024}  # MR-KAN batch is fixed (gate recipe)
    assert all("grid_size" in c and c["grid_size"] in (3, 5) for c in cfgs)
    assert all(1e-4 <= c["lr"] <= 1e-2 for c in cfgs)  # batch-1024 validated lr range
    # run_ids unique, and draws are varied (not all identical)
    assert len({c["run_id"] for c in cfgs}) == 24
    assert len({(round(c["lr"], 6), c["batch"], c["grid_size"]) for c in cfgs}) > 10


def test_sample_space_linear_uses_small_batch():
    hp = sample_space("dlinear", 3)
    assert hp["batch"] in {16, 32, 64}
    assert "grid_size" not in hp


def test_recurrent_batch_fixed_and_control_matches_champion():
    # Batch is fixed per recurrent model (not searched) and constant across seeds.
    for model, want in {"mrn": 8192, "mrn_mlp_mem": 1024, "mrkan_v1": 1024}.items():
        assert {sample_space(model, s)["batch"] for s in range(20)} == {want}
    # C2 fairness: the same-locus control shares MR-KAN's batch so the test
    # isolates the readout (spline vs MLP), not the batch size.
    assert sample_space("mrn_mlp_mem", 0)["batch"] == sample_space("mrkan_v1", 0)["batch"]


def test_select_best_picks_min_val():
    rs = [
        {"best_val": 0.5, "run_id": "a"},
        {"best_val": 0.3, "run_id": "b"},
        {"best_val": 0.4, "run_id": "c"},
    ]
    assert select_best(rs)["run_id"] == "b"
