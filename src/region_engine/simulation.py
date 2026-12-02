"""Glue: sensor + classifier + ground truth, one tick at a time."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

from .classifier import RegionClassifier
from .config import AppConfig, ConfigError
from .models import Region
from .sensor import SimulatedSensor


@dataclass(frozen=True)
class Tick:
    index: int
    t: float
    x: float
    y: float
    speed: float
    dist_a: float
    dist_b: float
    estimate: Region   # what the classifier says (uses distances only)
    truth: Region      # what is really true (for checking only)


class Simulation:
    def __init__(self, cfg: AppConfig) -> None:
        self.cfg = cfg
        self.sensor = SimulatedSensor(cfg)
        initial = cfg.classifier.initial
        if initial is not Region.UNKNOWN and self.sensor.true_region() is not initial:
            raise ConfigError(
                f"the path starts in '{self.sensor.true_region().value}' but "
                f"[classifier] initial_region says '{cfg.classifier.initial.value}'. "
                "Change motion.start_param or initial_region.")
        shape_a, shape_b = cfg.shapes()
        limits = ((shape_a.max_inside_distance(), shape_b.max_inside_distance())
                  if cfg.classifier.self_correct else (None, None))
        self.classifier = RegionClassifier(
            self.sensor.get_dist_a, self.sensor.get_dist_b,
            max_step=cfg.classifier_max_speed * cfg.simulation.dt,
            noise_tolerance=cfg.classifier_noise_tolerance,
            margin=cfg.classifier.margin,
            initial=cfg.classifier.initial,
            max_inside_a=limits[0],
            max_inside_b=limits[1],
        )

    def ticks(self) -> Iterator[Tick]:
        dt = self.cfg.simulation.dt
        steps = int(round(self.cfg.simulation.duration / dt))
        for i in range(steps + 1):
            if i:
                self.sensor.advance()
            estimate = self.classifier.update()
            da, db = self.classifier.last_distances
            x, y = self.sensor.position
            yield Tick(i, i * dt, x, y, self.sensor.speed, da, db, estimate,
                       self.sensor.true_region())


def summarize(ticks: list[Tick], dt: float) -> dict:
    """Simple quality numbers for a finished run."""
    wrong = longest = run = 0
    true_changes = est_changes = 0
    for prev, cur in zip(ticks, ticks[1:], strict=False):
        # A crossing in the very last reading cannot be confirmed yet (answer is ~1 tick
        # late), so it is not counted as a missed change.
        true_changes += cur.truth is not prev.truth and cur is not ticks[-1]
        est_changes += cur.estimate is not prev.estimate and prev.estimate is not Region.UNKNOWN
    for tk in ticks:
        run = run + 1 if tk.estimate is not tk.truth else 0
        wrong += tk.estimate is not tk.truth
        longest = max(longest, run)
    return {
        "ticks": len(ticks),
        "unknown_ticks": sum(tk.estimate is Region.UNKNOWN for tk in ticks),
        "accuracy": 1 - wrong / len(ticks),
        "true_transitions": true_changes,
        "detected_transitions": est_changes,
        "longest_wrong_run_s": longest * dt,
        "mean_speed": sum(tk.speed for tk in ticks) / len(ticks),
    }
