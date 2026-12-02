"""Configuration: everything is read from a TOML file (no values hard-coded in the engine)."""
from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

from .geometry import Shape, build_shape, shapes_overlap
from .models import Region


class ConfigError(ValueError):
    """Raised when the config file is wrong. The message says what to fix."""


@dataclass
class SimulationConfig:
    dt: float = 0.05            # seconds between two sensor readings
    duration: float = 120.0     # seconds of simulated time
    seed: int | None = 7        # same seed -> same run
    time_scale: float = 1.0     # 1.0 = real time, 2.0 = twice as fast (live modes only)

    def __post_init__(self) -> None:
        if self.dt <= 0 or self.duration <= 0 or self.time_scale <= 0:
            raise ConfigError("[simulation] dt, duration and time_scale must be > 0")


@dataclass
class MotionConfig:
    path: str = "lissajous"
    center: list[float] = field(default_factory=lambda: [0.0, 0.0])
    amplitude: list[float] = field(default_factory=lambda: [7.0, 4.0])
    frequency: list[float] = field(default_factory=lambda: [1.0, 1.0])
    phase_deg: float = 90.0
    start_param: float = 0.0
    mean_speed: float = 1.5      # units per second, on average
    speed_sigma: float = 1.0     # how strongly speed shakes around the mean
    reversion_rate: float = 1.0  # how quickly speed is pulled back to the mean (1/s)
    min_speed: float = 0.2
    max_speed: float = 3.5

    def __post_init__(self) -> None:
        if not (0 < self.min_speed <= self.mean_speed <= self.max_speed):
            raise ConfigError("[motion] need 0 < min_speed <= mean_speed <= max_speed")
        if self.speed_sigma < 0 or self.reversion_rate <= 0:
            raise ConfigError("[motion] speed_sigma must be >= 0 and reversion_rate > 0")
        for name in ("center", "amplitude", "frequency"):
            if len(getattr(self, name)) != 2:
                raise ConfigError(f"[motion] {name} must have exactly 2 numbers")


@dataclass
class SensorConfig:
    noise_std: float = 0.0       # standard deviation of Gaussian noise added to each distance

    def __post_init__(self) -> None:
        if self.noise_std < 0:
            raise ConfigError("[sensor] noise_std must be >= 0")


@dataclass
class ClassifierConfig:
    max_speed: float | None = None        # speed limit of the sensor; defaults to motion.max_speed
    noise_tolerance: float | None = None  # defaults to 3 x sensor.noise_std
    margin: float = 1.25                  # safety factor on the crossing threshold
    initial_region: str = "auto"          # 'auto', 'outside', 'a' or 'b'
    self_correct: bool = True             # fix wrong answers using the size of each region

    def __post_init__(self) -> None:
        if self.initial_region not in ("auto", "outside", "a", "b"):
            raise ConfigError("[classifier] initial_region must be 'auto', 'outside', 'a' or 'b'")
        if self.initial_region == "auto" and not self.self_correct:
            raise ConfigError("[classifier] initial_region = 'auto' needs self_correct = true")
        if self.margin < 1.0:
            raise ConfigError("[classifier] margin must be >= 1.0")

    @property
    def initial(self) -> Region:
        return {"auto": Region.UNKNOWN, "outside": Region.OUTSIDE,
                "a": Region.IN_A, "b": Region.IN_B}[self.initial_region]


@dataclass
class AppConfig:
    simulation: SimulationConfig
    regions: dict[str, dict]
    motion: MotionConfig
    sensor: SensorConfig
    classifier: ClassifierConfig

    def shapes(self) -> tuple[Shape, Shape]:
        return build_shapes(self.regions)

    @property
    def classifier_max_speed(self) -> float:
        return self.classifier.max_speed or self.motion.max_speed

    @property
    def classifier_noise_tolerance(self) -> float:
        tol = self.classifier.noise_tolerance
        return 3.0 * self.sensor.noise_std if tol is None else tol


def build_shapes(regions: Mapping[str, dict]) -> tuple[Shape, Shape]:
    for key in ("a", "b"):
        if key not in regions:
            raise ConfigError(f"missing [regions.{key}] table")
    extra = set(regions) - {"a", "b"}
    if extra:
        raise ConfigError(f"unknown region(s) {sorted(extra)}; only 'a' and 'b' are supported")
    try:
        a, b = build_shape("a", regions["a"]), build_shape("b", regions["b"])
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    if shapes_overlap(a, b):
        raise ConfigError("regions a and b must be disjoint (no crossing, no nesting)")
    return a, b


def _build(cls, data: Mapping[str, Any], section: str):
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"[{section}] unknown key(s) {sorted(unknown)}; allowed: {sorted(known)}")
    return cls(**data)


def from_dict(raw: Mapping[str, Any]) -> AppConfig:
    unknown = set(raw) - {"simulation", "regions", "motion", "sensor", "classifier"}
    if unknown:
        raise ConfigError(f"unknown top-level section(s) {sorted(unknown)}")
    cfg = AppConfig(
        simulation=_build(SimulationConfig, raw.get("simulation", {}), "simulation"),
        regions=dict(raw.get("regions", {})),
        motion=_build(MotionConfig, raw.get("motion", {}), "motion"),
        sensor=_build(SensorConfig, raw.get("sensor", {}), "sensor"),
        classifier=_build(ClassifierConfig, raw.get("classifier", {}), "classifier"),
    )
    build_shapes(cfg.regions)  # fail early on bad regions
    return cfg


def load_config(path: str | Path) -> AppConfig:
    try:
        with open(path, "rb") as fh:
            raw = tomllib.load(fh)
    except FileNotFoundError:
        raise ConfigError(f"config file not found: {path}") from None
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"{path}: not valid TOML ({exc})") from None
    return from_dict(raw)


def with_overrides(cfg: AppConfig, *, seed=None, duration=None, noise=None, time_scale=None,
                   dt=None) -> AppConfig:
    sim, sen = cfg.simulation, cfg.sensor
    changes = dict(seed=seed, duration=duration, dt=dt, time_scale=time_scale)
    sim = replace(sim, **{k: v for k, v in changes.items() if v is not None})
    if noise is not None:
        sen = replace(sen, noise_std=noise)
    return replace(cfg, simulation=sim, sensor=sen)
