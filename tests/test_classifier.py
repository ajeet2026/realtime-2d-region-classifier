import pytest

from region_engine.classifier import CrossingDetector, RegionClassifier
from region_engine.models import Region


def feed(det, values):
    return [det.update(v) for v in values]


def test_crossing_is_found_at_the_bottom_of_a_v():
    det = CrossingDetector(threshold=0.2)
    out = feed(det, [3, 2, 1, 0.1, 0.9, 1.9])
    assert out == [False, False, False, False, True, False]


def test_turning_back_far_from_boundary_is_not_a_crossing():
    det = CrossingDetector(threshold=0.2)
    assert not any(feed(det, [3, 2, 1, 0.8, 1.5, 2.5]))


def test_starting_near_boundary_and_moving_away_is_not_a_crossing():
    det = CrossingDetector(threshold=0.2)
    assert not any(feed(det, [0.1, 0.5, 1.0, 2.0]))


def test_exact_zero_reading():
    det = CrossingDetector(threshold=0.2)
    assert feed(det, [1.0, 0.5, 0.0, 0.5])[-1] is True


def test_noise_tolerance_ignores_jitter():
    det = CrossingDetector(threshold=0.3, tolerance=0.05)
    jittery = [3.0, 2.02, 2.01, 1.0, 1.03, 0.98, 0.1, 0.12, 0.09, 0.6]
    assert sum(feed(det, jittery)) == 1


class Script:
    """A fake sensor that replays fixed readings."""
    def __init__(self, values):
        self.it = iter(values)
        self.last = None

    def __call__(self):
        self.last = next(self.it)
        return self.last


def test_classifier_enter_and_leave_region_a():
    a = Script([5, 3, 1, 0.1, 1, 3, 3, 1, 0.1, 1, 3])   # enter A, then leave A
    b = Script([9] * 11)
    clf = RegionClassifier(a, b, max_step=0.4)
    states = [clf.update() for _ in range(11)]
    assert states[:3] == [Region.OUTSIDE] * 3
    assert states[4] is Region.IN_A
    assert states[-1] is Region.OUTSIDE


def test_classifier_undoes_impossible_inside_both():
    a = Script([5, 3, 1, 0.1, 1, 2, 3])     # A claims a crossing ...
    b = Script([9] * 7)                      # ... while we are already inside B
    clf = RegionClassifier(a, b, max_step=0.4, initial=Region.IN_B)
    states = [clf.update() for _ in range(7)]
    assert clf.conflicts == 1
    assert set(states) == {Region.IN_B}      # the impossible entry into A was undone


def test_initial_region_is_respected():
    clf = RegionClassifier(lambda: 5.0, lambda: 5.0, max_step=0.2, initial=Region.IN_B)
    assert clf.update() is Region.IN_B


def test_size_check_fixes_a_wrong_flip():
    # d dips to 0.1 (a graze, not a real crossing) -> wrongly "In A" ...
    a = Script([5, 3, 1, 0.1, 1, 1.5, 6, 7])
    b = Script([9] * 8)
    clf = RegionClassifier(a, b, max_step=0.4, max_inside_a=2.0, max_inside_b=2.0)
    states = [clf.update() for _ in range(8)]
    assert states[4] is Region.IN_A
    # ... but d = 6 is more than any point inside A can have, so it must be Outside
    assert states[6] is Region.OUTSIDE and clf.corrections == 1


def test_unknown_start_is_resolved_by_size_check():
    clf = RegionClassifier(Script([0.5, 1.0, 5.0, 5.0]), Script([9, 9, 9, 9]),
                           max_step=0.4, initial=Region.UNKNOWN,
                           max_inside_a=2.0, max_inside_b=2.0)
    states = [clf.update() for _ in range(4)]
    assert states[0] is Region.UNKNOWN     # near A, and B is far: cannot tell yet
    assert states[2] is Region.OUTSIDE


def test_unknown_start_needs_limits():
    with pytest.raises(ValueError):
        RegionClassifier(lambda: 1.0, lambda: 1.0, max_step=0.2, initial=Region.UNKNOWN)
