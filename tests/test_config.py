from pathlib import Path

import pytest

from region_engine.config import ConfigError, from_dict, load_config

ROOT = Path(__file__).resolve().parent.parent
BASE = {
    "regions": {"a": {"type": "circle", "center": [0, 0], "radius": 1},
                "b": {"type": "circle", "center": [5, 0], "radius": 1}},
}


@pytest.mark.parametrize("name", ["default.toml", "polygons.toml"])
def test_example_configs_load(name):
    assert load_config(ROOT / "configs" / name).shapes()


def test_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        load_config("nope.toml")


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigError, match="unknown key"):
        from_dict({**BASE, "motion": {"mean_spede": 2}})


def test_overlapping_regions_rejected():
    bad = {"regions": {"a": BASE["regions"]["a"],
                       "b": {"type": "circle", "center": [1, 0], "radius": 1}}}
    with pytest.raises(ConfigError, match="disjoint"):
        from_dict(bad)


def test_speed_limits_validated():
    with pytest.raises(ConfigError, match="min_speed"):
        from_dict({**BASE, "motion": {"min_speed": 5, "mean_speed": 1}})


def test_auto_start_needs_self_correct():
    with pytest.raises(ConfigError, match="self_correct"):
        from_dict({**BASE, "classifier": {"initial_region": "auto", "self_correct": False}})
