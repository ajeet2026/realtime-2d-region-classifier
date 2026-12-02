import statistics
from pathlib import Path

import pytest

from region_engine.config import ConfigError, load_config, with_overrides
from region_engine.models import Region
from region_engine.simulation import Simulation, summarize

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def run(name, **kw):
    cfg = with_overrides(load_config(CONFIGS / name), **kw)
    ticks = list(Simulation(cfg).ticks())
    return cfg, ticks, summarize(ticks, cfg.simulation.dt)


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("name", ["default.toml", "polygons.toml"])
def test_every_crossing_found_and_answer_is_late_by_few_ticks(name, seed):
    _, _, s = run(name, seed=seed)
    assert s["detected_transitions"] == s["true_transitions"] > 5
    assert s["accuracy"] > 0.98
    assert s["longest_wrong_run_s"] <= 0.25


@pytest.mark.parametrize("seed", range(5))
def test_works_with_sensor_noise(seed):
    _, _, s = run("default.toml", seed=seed, noise=0.02)
    assert s["detected_transitions"] == s["true_transitions"]
    assert s["accuracy"] > 0.97


def test_both_regions_are_visited():
    _, ticks, _ = run("default.toml")
    assert {t.truth for t in ticks} == set(Region) - {Region.UNKNOWN}


def test_speed_is_not_constant_but_has_requested_average():
    cfg, ticks, s = run("default.toml", duration=300)
    speeds = [t.speed for t in ticks]
    assert statistics.pstdev(speeds) > 0.2
    assert s["mean_speed"] == pytest.approx(cfg.motion.mean_speed, rel=0.15)


def test_same_seed_same_run():
    _, t1, _ = run("default.toml", seed=11)
    _, t2, _ = run("default.toml", seed=11)
    assert [(t.x, t.y) for t in t1] == [(t.x, t.y) for t in t2]


def test_start_must_match_initial_region():
    cfg = load_config(CONFIGS / "default.toml")
    cfg.classifier.initial_region = "a"
    with pytest.raises(ConfigError, match="starts in"):
        Simulation(cfg)


@pytest.mark.parametrize("seed", range(15))
def test_noisy_runs_recover_from_mistakes(seed):
    # Without the size check, one wrong flip could leave a run at ~15% accuracy.
    _, _, s = run("default.toml", seed=seed, noise=0.02)
    assert s["accuracy"] > 0.85


def test_auto_start_finds_region_without_config():
    cfg, ticks, s = run("polygons.toml")
    assert cfg.classifier.initial_region == "auto"
    assert s["unknown_ticks"] <= 2 and ticks[-1].estimate is not Region.UNKNOWN
