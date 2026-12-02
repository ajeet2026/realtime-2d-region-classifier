"""A simulated GPS sensor: moves along a parametric path with a varying speed."""
from __future__ import annotations

import math
import random
from typing import Protocol

from .config import AppConfig, MotionConfig
from .geometry import Point, Shape
from .models import Region


class Path(Protocol):
    def position(self, u: float) -> Point: ...
    def speed_per_param(self, u: float) -> float: ...


class LissajousPath:
    """x = cx + ax*sin(fx*u + phase),  y = cy + ay*sin(fy*u).
    With fx = fy and phase = 90 degrees this is a plain ellipse."""

    def __init__(self, m: MotionConfig) -> None:
        self.cx, self.cy = m.center
        self.ax, self.ay = m.amplitude
        self.fx, self.fy = m.frequency
        self.phase = math.radians(m.phase_deg)

    def position(self, u: float) -> Point:
        return (self.cx + self.ax * math.sin(self.fx * u + self.phase),
                self.cy + self.ay * math.sin(self.fy * u))

    def speed_per_param(self, u: float) -> float:
        """Length of the path derivative: how many units we travel per unit of u."""
        dx = self.ax * self.fx * math.cos(self.fx * u + self.phase)
        dy = self.ay * self.fy * math.cos(self.fy * u)
        return max(math.hypot(dx, dy), 1e-3)


PATHS = {"lissajous": LissajousPath}


def build_path(m: MotionConfig) -> Path:
    try:
        return PATHS[m.path](m)
    except KeyError:
        raise ValueError(f"unknown path {m.path!r}; available: {sorted(PATHS)}") from None


class SpeedProcess:
    """Speed that wanders around a mean (an Ornstein-Uhlenbeck process, clipped to limits).
    Real devices do not move at constant speed, so neither does this one."""

    def __init__(self, m: MotionConfig, rng: random.Random) -> None:
        self.m, self.rng, self.speed = m, rng, m.mean_speed

    def step(self, dt: float) -> float:
        m = self.m
        self.speed += (m.reversion_rate * (m.mean_speed - self.speed) * dt
                       + m.speed_sigma * math.sqrt(dt) * self.rng.gauss(0.0, 1.0))
        self.speed = min(max(self.speed, m.min_speed), m.max_speed)
        return self.speed


class SimulatedSensor:
    """Exposes get_dist_a() and get_dist_b() with NO inputs, like the real device would."""

    def __init__(self, cfg: AppConfig) -> None:
        self._a, self._b = cfg.shapes()
        self._dt = cfg.simulation.dt
        self._noise = cfg.sensor.noise_std
        self._rng = random.Random(cfg.simulation.seed)
        self._path = build_path(cfg.motion)
        self._speed = SpeedProcess(cfg.motion, self._rng)
        self._u = cfg.motion.start_param
        self.position: Point = self._path.position(self._u)
        self.speed = self._speed.speed

    def advance(self) -> None:
        """Move the sensor forward by one time step."""
        self.speed = self._speed.step(self._dt)
        self._u += self.speed * self._dt / self._path.speed_per_param(self._u)
        self.position = self._path.position(self._u)

    def get_dist_a(self) -> float:
        return self._read(self._a)

    def get_dist_b(self) -> float:
        return self._read(self._b)

    def _read(self, shape: Shape) -> float:
        d = shape.distance_to_boundary(self.position)
        if self._noise:
            d = max(0.0, d + self._rng.gauss(0.0, self._noise))
        return d

    # ---- for evaluation only: the classifier never calls this ----
    def true_region(self) -> Region:
        if self._a.contains(self.position):
            return Region.IN_A
        if self._b.contains(self.position):
            return Region.IN_B
        return Region.OUTSIDE
