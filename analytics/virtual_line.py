"""
Virtual line geometry for the highway monitoring pipeline.

VirtualLine represents a finite, directed measurement segment in original
image coordinates. It detects crossings between consecutive vehicle
observations and interpolates their timestamps and positions.

The class is independent of video acquisition, detection, tracking and
metric distance estimation. It uses source timestamps in seconds.
"""

import math
from dataclasses import dataclass, field
from numbers import Integral
from typing import Optional, Sequence, Tuple


Point = Tuple[float, float]
Crossing = Tuple[float, Point]


def _validate_point(point: Sequence[float]) -> Point:
    """
    Convert an image point into a finite two-dimensional coordinate.

    Args:
        point (Sequence[float]): Image coordinates in (x, y) order.

    Returns:
        Point: Validated coordinates as a tuple of floats.
    """

    try:
        x, y = point
        x, y = float(x), float(y)
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected a two-dimensional image point.") from exc

    if not math.isfinite(x) or not math.isfinite(y):
        raise ValueError("Image coordinates must be finite.")

    return x, y


@dataclass(frozen=True)
class VirtualLine:
    """
    Finite directed measurement segment in original image coordinates.

    Attributes:
        start (Point): Left endpoint of the measurement line.
        end (Point): Right endpoint of the measurement line.
        direction (int): Expected travel direction in image coordinates:
            -1 for decreasing y, +1 for increasing y.
    """

    start: Point
    end: Point
    direction: int

    _dx: float = field(init=False, repr=False, compare=False)
    _dy: float = field(init=False, repr=False, compare=False)
    _length: float = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        """
        Validate the line geometry and cache its constant vector components.

        Args:
            None. Uses the endpoints and direction supplied at construction.

        Returns:
            None. Raises ValueError for invalid line geometry or direction.
        """

        start = _validate_point(self.start)
        end = _validate_point(self.end)

        if end[0] <= start[0]:
            raise ValueError("Line endpoints must be ordered left to right.")

        if (
            not isinstance(self.direction, Integral)
            or isinstance(self.direction, bool)
            or self.direction not in (-1, 1)
        ):
            raise ValueError("direction must be -1 or +1.")

        dx = end[0] - start[0]
        dy = end[1] - start[1]
        length = math.hypot(dx, dy)

        if not math.isfinite(length) or length <= 0:
            raise ValueError("Line length must be positive and finite.")

        object.__setattr__(self, "start", start)
        object.__setattr__(self, "end", end)
        object.__setattr__(self, "direction", int(self.direction))
        object.__setattr__(self, "_dx", dx)
        object.__setattr__(self, "_dy", dy)
        object.__setattr__(self, "_length", length)

    def signed_distance(self, point: Sequence[float]) -> float:
        """
        Compute the travel-oriented perpendicular distance to the line.

        Args:
            point (Sequence[float]): Position in original image coordinates.

        Returns:
            float: Signed distance in pixels. Negative indicates the
                upstream side, positive the downstream side, and zero
                a point on the supporting line.
        """

        x, y = _validate_point(point)

        cross = (
            self._dx * (y - self.start[1])
            - self._dy * (x - self.start[0])
        )

        return self.direction * cross / self._length

    def crossing(
        self,
        p0: Sequence[float],
        t0: float,
        p1: Sequence[float],
        t1: float,
        max_gap_s: float
    ) -> Optional[Crossing]:
        """
        Detect and interpolate a crossing in the expected travel direction.

        Args:
            p0 (Sequence[float]): Previous observed vehicle position.
            t0 (float): Previous observation timestamp in seconds.
            p1 (Sequence[float]): Current observed vehicle position.
            t1 (float): Current observation timestamp in seconds.
            max_gap_s (float): Maximum allowed gap between observations.

        Returns:
            Optional[Crossing]: Tuple containing the interpolated crossing
                timestamp and image position, or None when no valid
                crossing occurs.
        """

        t0, t1 = float(t0), float(t1)
        max_gap_s = float(max_gap_s)

        if not math.isfinite(t0) or not math.isfinite(t1):
            raise ValueError("Observation timestamps must be finite.")

        if not math.isfinite(max_gap_s) or max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive and finite.")

        # Reject non-chronological observations and excessively long gaps.
        dt = t1 - t0

        if not (0 < dt <= max_gap_s + 1e-9):
            return None

        p0 = _validate_point(p0)
        p1 = _validate_point(p1)

        s0 = self.signed_distance(p0)
        s1 = self.signed_distance(p1)

        # A crossing is accepted only from upstream to downstream.
        if not (s0 < 0 <= s1):
            return None

        # Interpolate position and time along the observed motion segment.
        alpha = -s0 / (s1 - s0)

        point = (
            p0[0] + alpha * (p1[0] - p0[0]),
            p0[1] + alpha * (p1[1] - p0[1])
        )

        # Test the finite line segment, not its infinite extension.
        u = (
            (point[0] - self.start[0]) * (self._dx / self._length)
            + (point[1] - self.start[1]) * (self._dy / self._length)
        ) / self._length

        if not (-1e-9 <= u <= 1.0 + 1e-9):
            return None

        crossing_timestamp = t0 + alpha * dt

        return crossing_timestamp, point
