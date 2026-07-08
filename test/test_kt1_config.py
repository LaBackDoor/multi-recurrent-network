from experiments.kt1 import config as C


def test_resolve_structures_tier_s_and_matched():
    s = C.resolve_structures()
    pk = s["mrkan_v1"]["params"]
    assert 5000 <= pk <= 6000
    assert s["mrkan_v1"]["K"] == 4 and len(s["mrkan_v1"]["hidden"]) == 1
    # V0 and V0b matched into [MR-KAN params, +20%] (never param-starved)
    assert pk <= s["mrn"]["params"] <= round(pk * 1.2) + 1
    assert pk <= s["mrn_mlp_mem"]["params"] <= round(pk * 1.2) + 1
    assert "mlp_hidden" in s["mrn_mlp_mem"]
    # V0b keeps the SAME memory structure as V1 (same hidden, K) — same-locus
    assert s["mrn_mlp_mem"]["hidden"] == s["mrkan_v1"]["hidden"]
    assert s["dlinear"]["params"] == 64704


def test_build_hpo_matrix_counts_and_devices():
    s = C.resolve_structures()
    cfgs = C.build_hpo_matrix(s, models=["dlinear", "mrn", "mrn_mlp_mem", "mrkan_v1"])
    assert len(cfgs) == 24 * 4
    by_model = {}
    for c in cfgs:
        by_model.setdefault(c["model"], []).append(c)
    assert all(c["device"] == "cpu" for c in by_model["dlinear"])
    # recurrent trials spread across both GPUs
    assert {c["device"] for c in by_model["mrkan_v1"]} == {"cuda:0", "cuda:1"}
    assert all(c["seed"] == C.SELECTION_SEED for c in cfgs)
    assert all(c["K"] == 4 for c in by_model["mrkan_v1"])


def test_finalize_produces_five_seeds():
    finals = C.finalize("mrkan_v1", {"model": "mrkan_v1", "L": 336, "H": 96, "hidden": [12], "K": 4, "lr": 1e-3, "batch": 1024})
    assert [c["seed"] for c in finals] == list(C.FINALS_SEEDS)
    assert all(c["device"].startswith("cuda") for c in finals)
    assert len({c["run_id"] for c in finals}) == 5
    assert all("sched_patience" in c for c in finals)


def test_recipe_patience_scales_with_batch():
    # Gate models (batch 1024) keep the validated recipe (scale factor 1).
    for m in ("mrkan_v1", "mrn_mlp_mem"):
        assert C._batch_scale(m) == 1
        assert C._recipe(m, "finals") == {"max_epochs": C.MAX_EPOCHS,
                                          "patience": C.PATIENCE, "sched_patience": 10}
    # C2 fairness: champion and control share an identical training recipe.
    assert C._recipe("mrkan_v1", "hpo") == C._recipe("mrn_mlp_mem", "hpo")
    assert C._recipe("mrkan_v1", "finals") == C._recipe("mrn_mlp_mem", "finals")
    # mrn (batch 8192, 7 updates/epoch) scales patience ~8x so it isn't undertrained.
    assert C._batch_scale("mrn") == 8
    r = C._recipe("mrn", "finals")
    assert r["patience"] == C.PATIENCE * 8 and r["sched_patience"] == 80


def test_device_slots_per_model():
    assert C.device_slots_for("dlinear") == {"cpu": C.CPU_SLOTS}
    assert C.device_slots_for("mrkan_v1") == {"cuda:0": 7, "cuda:1": 7}
    assert C.device_slots_for("mrn") == {"cuda:0": 6, "cuda:1": 6}
