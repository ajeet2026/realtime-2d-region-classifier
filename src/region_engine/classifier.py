"""Run-time region classifier.

The problem
-----------
The sensor only gives the *unsigned* distance to each boundary. A point 1 m inside
region A and a point 1 m outside it give the same number, so one reading alone
cannot tell inside from outside.

The idea
--------
A boundary is crossed exactly when the distance falls to a low point and then grows again
(a "V" shape in the distance signal). So for each region we:

1. watch the distance signal and find local minima (the bottom of each V),
2. if the bottom is close enough to zero that the sensor could really have crossed
   the boundary between two readings, flip that region's inside/outside flag.

How close is "close enough"? If the sensor crossed a boundary between reading k-1 and k,
then d[k-1] + d[k] <= step length <= max_speed * dt. So the smaller of the two readings is
at most half a step. That gives the threshold: 0.5 * max_speed * dt * margin (+ noise slack).

Only past and current readings are used, so this works in real time. The V is confirmed one
reading after the crossing, so the answer arrives about one tick late.
"""
from __future__ import annotations

from collections.abc import Callable

from .models import Region


class CrossingDetector:
    """Finds boundary crossings in one stream of unsigned distances (a zigzag filter)."""

    def __init__(self, threshold: float, tolerance: float = 0.0) -> None:
        self.threshold = threshold
        self.tolerance = tolerance      # changes smaller than this are treated as noise
        self.last_min = float("inf")    # depth of the most recent confirmed V
        self._direction = 0             # -1 falling, +1 rising, 0 not known yet
        self._extreme: float | None = None

    def update(self, d: float) -> bool:
        """Feed one reading. Returns True if a boundary crossing was just confirmed."""
        tol = self.tolerance
        if self._extreme is None:
            self._extreme = d
            return False

        if self._direction == 0:
            if d < self._extreme - tol:
                self._direction, self._extreme = -1, d
            elif d > self._extreme + tol:
                self._direction, self._extreme = +1, d
            return False

        if self._direction == -1:               # getting closer to the boundary
            if d < self._extreme:
                self._extreme = d
                return False
            if d - self._extreme > tol:         # started to move away: the V is complete
                bottom = self._extreme
                self._direction, self._extreme = +1, d
                if bottom <= self.threshold:
                    self.last_min = bottom
                    return True
            return False

        if d > self._extreme:                   # moving away from the boundary
            self._extreme = d
        elif self._extreme - d > tol:           # started to come closer again
            self._direction, self._extreme = -1, d
        return False


class RegionClassifier:
    """Calls the two sensor functions and reports In A / In B / Outside."""

    def __init__(
        self,
        get_dist_a: Callable[[], float],
        get_dist_b: Callable[[], float],
        *,
        max_step: float,
        noise_tolerance: float = 0.0,
        margin: float = 1.25,
        initial: Region = Region.OUTSIDE,
    ) -> None:
        threshold = 0.5 * max_step * margin + noise_tolerance
        self._get_a, self._get_b = get_dist_a, get_dist_b
        self._det_a = CrossingDetector(threshold, noise_tolerance)
        self._det_b = CrossingDetector(threshold, noise_tolerance)
        self._in_a = initial is Region.IN_A
        self._in_b = initial is Region.IN_B
        self.last_distances: tuple[float, float] = (float("nan"), float("nan"))
        self.conflicts = 0   # times we had to undo an impossible "inside both" state

    @property
    def current_region(self) -> Region:
        if self._in_a:
            return Region.IN_A
        if self._in_b:
            return Region.IN_B
        return Region.OUTSIDE

    def update(self) -> Region:
        """Read both distances once and return the current region."""
        da, db = self._get_a(), self._get_b()
        self.last_distances = (da, db)

        crossed_a = self._det_a.update(da)
        crossed_b = self._det_b.update(db)
        was_a, was_b = self._in_a, self._in_b
        if crossed_a:
            self._in_a = not self._in_a
        if crossed_b:
            self._in_b = not self._in_b

        if self._in_a and self._in_b:
            # Regions are disjoint, so this cannot be true. Undo the less certain entry.
            self.conflicts += 1
            entered_a = crossed_a and not was_a
            entered_b = crossed_b and not was_b
            if entered_a and (not entered_b or self._det_a.last_min >= self._det_b.last_min):
                self._in_a = False
            else:
                self._in_b = False
        return self.current_region
