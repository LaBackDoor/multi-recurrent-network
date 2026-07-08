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
