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


class _RegionTracker:
    """Keeps the inside/outside belief for ONE region.

    inside = base XOR parity. `parity` flips on every confirmed crossing. `base` is the
    start state (None = not known yet). Because of this split, a crossing seen while the
    start state is still unknown is not lost.
    """

    def __init__(self, threshold: float, tolerance: float, max_inside: float | None,
                 initial_inside: bool | None) -> None:
        self.detector = CrossingDetector(threshold, tolerance)
        self.max_inside = max_inside
        self.tolerance = tolerance
        self.corrections = 0
        self.crossed_now = False
        self._parity = False
        self._base = initial_inside

    @property
    def inside(self) -> bool | None:
        return None if self._base is None else self._base != self._parity

    def update(self, d: float) -> None:
        self.crossed_now = self.detector.update(d)
        if self.crossed_now:
            self._parity = not self._parity
        # Size check: a point inside can never be farther from the boundary than
        # max_inside. If d is larger, the sensor MUST be outside.
        if self.max_inside is not None and d > self.max_inside + self.tolerance:
            if self.inside:
                self.corrections += 1
            self._base = self._parity      # makes inside == False

    def undo_last_crossing(self) -> None:
        self._parity = not self._parity


class RegionClassifier:
    """Calls the two sensor functions and reports In A / In B / Outside.

    Besides the crossing detector, two safety rules make it recover from mistakes:

    * size check (needs max_inside_a / max_inside_b): if d is bigger than any point inside
      the region can have, the answer is forced to "outside" for that region. This fixes a
      wrong flip as soon as the sensor moves far enough away.
    * start-up (initial=Region.UNKNOWN): the answer is "Unknown" until the size check
      proves where the sensor is. No start region has to be configured.
    """

    def __init__(
        self,
        get_dist_a: Callable[[], float],
        get_dist_b: Callable[[], float],
        *,
        max_step: float,
        noise_tolerance: float = 0.0,
        margin: float = 1.25,
        initial: Region = Region.OUTSIDE,
        max_inside_a: float | None = None,
        max_inside_b: float | None = None,
    ) -> None:
        if initial is Region.UNKNOWN and (max_inside_a is None or max_inside_b is None):
            raise ValueError("an unknown start needs max_inside_a and max_inside_b")
        threshold = 0.5 * max_step * margin + noise_tolerance
        known = initial is not Region.UNKNOWN
        self._get_a, self._get_b = get_dist_a, get_dist_b
        self._a = _RegionTracker(threshold, noise_tolerance, max_inside_a,
                                 (initial is Region.IN_A) if known else None)
        self._b = _RegionTracker(threshold, noise_tolerance, max_inside_b,
                                 (initial is Region.IN_B) if known else None)
        self.last_distances: tuple[float, float] = (float("nan"), float("nan"))
        self.conflicts = 0   # times we undid an impossible "inside both" state

    @property
    def corrections(self) -> int:
        """How many times the size check fixed a wrong 'inside' answer."""
        return self._a.corrections + self._b.corrections

    @property
    def current_region(self) -> Region:
        a, b = self._a.inside, self._b.inside
        if a:
            return Region.IN_A
        if b:
            return Region.IN_B
        if a is False and b is False:
            return Region.OUTSIDE
        return Region.UNKNOWN

    def update(self) -> Region:
        """Read both distances once and return the current region."""
        da, db = self._get_a(), self._get_b()
        self.last_distances = (da, db)
        self._a.update(da)
        self._b.update(db)

        if self._a.inside and self._b.inside:
            # Regions are disjoint, so this cannot be true. Undo the less certain entry.
            self.conflicts += 1
            entered = [t for t in (self._a, self._b) if t.crossed_now]
            victim = max(entered, key=lambda t: t.detector.last_min) if entered else self._a
            victim.undo_last_crossing()
        return self.current_region
