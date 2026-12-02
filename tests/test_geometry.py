import math

import pytest

from region_engine.geometry import Circle, Polygon, build_shape, rectangle, shapes_overlap


def test_circle_distance_is_unsigned():
    c = Circle((0, 0), 2)
    assert c.distance_to_boundary((3, 0)) == pytest.approx(1)   # outside
    assert c.distance_to_boundary((1, 0)) == pytest.approx(1)   # inside, same distance
    assert c.contains((1, 0)) and not c.contains((3, 0))


def test_rectangle_distance_and_contains():
    r = rectangle((0, 0), 4, 2)
    assert r.distance_to_boundary((0, 0)) == pytest.approx(1)
    assert r.distance_to_boundary((3, 0)) == pytest.approx(1)
    assert r.distance_to_boundary((3, 2)) == pytest.approx(math.sqrt(2))  # near a corner
    assert r.contains((1.9, 0.9)) and not r.contains((2.1, 0))


def test_rotated_rectangle():
    r = rectangle((0, 0), 4, 2, rotation_deg=90)   # becomes 2 wide, 4 tall
    assert r.contains((0, 1.9)) and not r.contains((1.9, 0))


def test_concave_polygon_contains():
    l_shape = Polygon(((0, 0), (4, 0), (4, 1), (1, 1), (1, 4), (0, 4)))
    assert l_shape.contains((0.5, 3)) and l_shape.contains((3, 0.5))
    assert not l_shape.contains((3, 3))


def test_overlap_detection():
    a, b = Circle((0, 0), 2), Circle((3, 0), 2)
    assert shapes_overlap(a, b)
    assert not shapes_overlap(a, Circle((10, 0), 2))
    assert shapes_overlap(Circle((0, 0), 5), Circle((0, 0), 1))  # one inside the other


def test_build_shape_errors():
    with pytest.raises(ValueError, match="unknown type"):
        build_shape("a", {"type": "star"})
    with pytest.raises(ValueError, match="missing"):
        build_shape("a", {"type": "circle", "center": [0, 0]})
    with pytest.raises(ValueError):
        Circle((0, 0), -1)


def test_max_inside_distance_is_a_safe_upper_bound():
    assert Circle((0, 0), 2).max_inside_distance() == 2
    r = rectangle((0, 0), 4, 2)             # true answer is 1.0
    assert 1.0 <= r.max_inside_distance() < 1.1
    tri = Polygon(((0, 0), (6, 0), (0, 6)))
    area, s_half = 18.0, (6 + 6 + 6 * 2 ** 0.5) / 2     # inradius = area / half-perimeter
    assert tri.max_inside_distance() >= area / s_half - 1e-9
