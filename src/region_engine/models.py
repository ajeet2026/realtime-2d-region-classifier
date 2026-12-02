"""Small shared types."""
from __future__ import annotations

from enum import StrEnum


class Region(StrEnum):
    """Where the sensor is, as reported to the user."""

    OUTSIDE = "Outside"
    IN_A = "In A"
    IN_B = "In B"
    UNKNOWN = "Unknown"   # only at start-up, until the engine can be sure
