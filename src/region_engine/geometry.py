"""Shapes that can answer two questions about a point:

* how far is the point from my boundary? (always >= 0, inside or outside)
* is the point inside me? (used only for ground truth, never by the classifier)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

Point = tuple[float, float]


class Shape(Protocol):
    def distance_to_boundary(self, p: Point) -> float: ...
    def contains(self, p: Point) -> bool: ...
    def outline(self) -> list[Point]: ...
    def max_inside_distance(self) -> float: ...


def _point_segment_distance(p: Point, a: Point, b: Point) -> float:
    (px, py), (ax, ay), (bx, by) = p, a, b
    dx, dy = bx - ax, by - ay
    length_sq = dx * dx + dy * dy
    if length_sq == 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / length_sq
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


@dataclass(frozen=True)
class Circle:
    center: Point
    radius: float

    def __post_init__(self) -> None:
        if self.radius <= 0:
            raise ValueError("circle radius must be > 0")

    def distance_to_boundary(self, p: Point) -> float:
        return abs(math.hypot(p[0] - self.center[0], p[1] - self.center[1]) - self.radius)

    def contains(self, p: Point) -> bool:
        return math.hypot(p[0] - self.center[0], p[1] - self.center[1]) < self.radius

    def max_inside_distance(self) -> float:
        """Largest distance to the boundary that any point inside can have."""
        return self.radius

    def outline(self, n: int = 128) -> list[Point]:
        cx, cy = self.center
        return [
            (cx + self.radius * math.cos(2 * math.pi * i / n),
             cy + self.radius * math.sin(2 * math.pi * i / n))
            for i in range(n)
        ]


@dataclass(frozen=True)
class Polygon:
    vertices: tuple[Point, ...]

    def __post_init__(self) -> None:
        if len(self.vertices) < 3:
            raise ValueError("polygon needs at least 3 vertices")

    def _edges(self):
        v = self.vertices
        return zip(v, v[1:] + v[:1])

    def distance_to_boundary(self, p: Point) -> float:
        return min(_point_segment_distance(p, a, b) for a, b in self._edges())

    def contains(self, p: Point) -> bool:
        """Ray casting: count how many edges a ray going right from p crosses."""
        x, y = p
        inside = False
        for (x1, y1), (x2, y2) in self._edges():
            if (y1 > y) != (y2 > y):
                x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
                if x < x_cross:
                    inside = not inside
        return inside

    def outline(self) -> list[Point]:
        return list(self.vertices)

    def max_inside_distance(self, n: int = 80) -> float:
        """An upper bound (never too small) for the largest distance to the boundary
        inside the polygon. We test a grid of points and add half a grid cell, because
        distance changes by at most 1 per unit of movement."""
        xs, ys = zip(*self.vertices)
        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
        best = 0.0
        for i in range(n + 1):
            for j in range(n + 1):
                p = (x0 + (x1 - x0) * i / n, y0 + (y1 - y0) * j / n)
                if self.contains(p):
                    best = max(best, self.distance_to_boundary(p))
        return best + 0.5 * math.hypot((x1 - x0) / n, (y1 - y0) / n)


def rectangle(center: Point, width: float, height: float, rotation_deg: float = 0.0) -> Polygon:
    if width <= 0 or height <= 0:
        raise ValueError("rectangle width and height must be > 0")
    c, s = math.cos(math.radians(rotation_deg)), math.sin(math.radians(rotation_deg))
    corners = [(-width / 2, -height / 2), (width / 2, -height / 2),
               (width / 2, height / 2), (-width / 2, height / 2)]
    return Polygon(tuple((center[0] + x * c - y * s, center[1] + x * s + y * c)
                         for x, y in corners))


def _orient(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segments_intersect(p1: Point, p2: Point, p3: Point, p4: Point) -> bool:
    d1, d2 = _orient(p3, p4, p1), _orient(p3, p4, p2)
    d3, d4 = _orient(p1, p2, p3), _orient(p1, p2, p4)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def shapes_overlap(a: Shape, b: Shape) -> bool:
    """True if the two shapes cross, or one sits inside the other."""
    oa, ob = a.outline(), b.outline()
    edges_a = list(zip(oa, oa[1:] + oa[:1]))
    edges_b = list(zip(ob, ob[1:] + ob[:1]))
    for p1, p2 in edges_a:
        for p3, p4 in edges_b:
            if _segments_intersect(p1, p2, p3, p4):
                return True
    return a.contains(ob[0]) or b.contains(oa[0])


def build_shape(name: str, spec: dict) -> Shape:
    """Create a shape from a config table such as {type='circle', center=[0,0], radius=2}."""
    kind = spec.get("type")
    try:
        if kind == "circle":
            return Circle(_pt(spec["center"]), float(spec["radius"]))
        if kind == "rectangle":
            return rectangle(_pt(spec["center"]), float(spec["width"]), float(spec["height"]),
                             float(spec.get("rotation_deg", 0.0)))
        if kind == "polygon":
            return Polygon(tuple(_pt(v) for v in spec["vertices"]))
    except KeyError as exc:
        raise ValueError(f"region '{name}' is missing the field {exc}") from None
    raise ValueError(f"region '{name}': unknown type {kind!r} (use circle, rectangle or polygon)")


def _pt(v) -> Point:
    if len(v) != 2:
        raise ValueError(f"a point must have 2 numbers, got {v!r}")
    return (float(v[0]), float(v[1]))
