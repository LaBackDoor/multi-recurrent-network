"""Tests for the RV experiment config (experiments/rv/config.py, spec §9.4).

The tier-S widths must be param-matched at D=1 with a HARD cap never exceeded, the
ESN must be state-matched to the mechanism, and the run matrix must be a clean
model x asset x seed product with unique run ids.
"""
from experiments.rv import config as C


def test_tier_s_widths_respect_the_hard_cap():
    widths = C.tier_S_widths()
    params = C.param_report(widths)
    cap = int(C.TIER_S * (1 + C.CAP_FRAC))
    # mechanism + gate baselines are param-matched near tier-S, never over the cap
    for m in C.MECHANISMS + C.GATE_BASELINES:
        assert params[m] <= cap, f"{m} {params[m]} exceeds cap {cap}"
        assert params[m] >= 0.6 * C.TIER_S, f"{m} {params[m]} is param-starved"


def test_esn_is_state_matched_to_the_mrn_mechanism():
    widths = C.tier_S_widths()
    mrn_state = C._mechanism_state_dim(widths["mrn_geom"]["hidden"])
    assert widths["esn"]["reservoir"] == mrn_state


def test_har_three_subset_of_baselines():
    assert set(C.HAR_THREE) <= set(C.HAR_BASELINES)
    assert C.GATE_ANCHOR in C.HAR_BASELINES


def test_gen_configs_is_model_x_asset_x_seed():
    assets = [".SPX", ".DJI"]
    seeds = [42, 0, 1]
    widths = C.tier_S_widths()
    cfgs = C.gen_configs(assets, widths, {"lr": 0.01}, C.MECHANISMS, seeds, "S")
    assert len(cfgs) == len(C.MECHANISMS) * len(assets) * len(seeds)
    rids = {c["run_id"] for c in cfgs}
    assert len(rids) == len(cfgs)  # unique
    c0 = cfgs[0]
    assert c0["asset"] in assets and c0["model"] in C.MECHANISMS
    assert c0["lr"] == 0.01 and "hidden" in c0 and c0["tier"] == "S"
    # run ids are filesystem-safe (no leading dot from the symbol)
    assert all(not r.split("_")[2].startswith(".") for r in rids)


def test_headline_assets_are_the_four():
    assert C.headline_assets() == [".SPX", ".DJI", ".FTSE", ".GDAXI"]
