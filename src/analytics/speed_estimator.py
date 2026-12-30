"""
Timestamp-based vehicle speed estimation for the highway monitoring pipeline.

SpeedEstimator computes the average speed between two virtual line crossings
using their interpolated source timestamps and the configured metric distance.

Measurements with missing entry crossings, non-positive travel times or
implausible speeds are retained with an explicit status. This allows vehicle
counting to remain independent of successful speed estimation.
"""

import math
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class SpeedMeasurement:
    """
    Result of a vehicle speed estimation.

    Attributes:
        entry_time_s (Optional[float]): Upstream crossing timestamp.
        exit_time_s (float): Downstream crossing timestamp.
        travel_time_s (Optional[float]): Time between crossings.
        distance_m (float): Configured distance between measurement lines.
        distance_verified (bool): Whether the metric distance was verified.
        speed_kmh (Optional[float]): Estimated average speed in km/h.
        measurement_status (str): Validity or reason speed is unavailable.
    """

    entry_time_s: Optional[float]
    exit_time_s: float
    travel_time_s: Optional[float]
    distance_m: float
    distance_verified: bool
    speed_kmh: Optional[float]
    measurement_status: str

    @property
    def is_valid(self) -> bool:
        """
        Determine whether the measurement passed the plausibility checks.

        Args:
            None.

        Returns:
            bool: True if a usable speed estimate is available. This does
                not establish quantitative accuracy or legal validity.
        """

        return (
            self.measurement_status == "valid"
            and self.speed_kmh is not None
        )

    def exceeds_limit(
        self,
        speed_limit_kmh: Optional[float]
    ) -> Optional[bool]:
        """
        Compare the estimated speed with a configured threshold.

        Args:
            speed_limit_kmh (Optional[float]): Speed threshold in km/h,
                or None if no threshold is configured.

        Returns:
            Optional[bool]: True if the estimate exceeds the threshold,
                False otherwise, or None when no comparison is possible.
        """

        if speed_limit_kmh is None:
            return None

        speed_limit_kmh = float(speed_limit_kmh)

        if not math.isfinite(speed_limit_kmh) or speed_limit_kmh <= 0:
            raise ValueError("speed_limit_kmh must be positive and finite.")

        if not self.is_valid:
            return None

        return self.speed_kmh > speed_limit_kmh


class SpeedEstimator:
    """
    Stateless average speed estimator with configurable plausibility bounds.
    """

    def __init__(
        self,
        min_speed_kmh: float = 1.0,
        max_speed_kmh: float = 250.0
    ) -> None:
        """
        Initialize the speed plausibility bounds.

        Args:
            min_speed_kmh (float): Minimum accepted estimated speed.
            max_speed_kmh (float): Maximum accepted estimated speed.

        Returns:
            None.
        """

        min_speed_kmh = float(min_speed_kmh)
        max_speed_kmh = float(max_speed_kmh)

        if (
            not math.isfinite(min_speed_kmh)
            or not math.isfinite(max_speed_kmh)
            or not 0 <= min_speed_kmh < max_speed_kmh
        ):
            raise ValueError("Invalid speed plausibility bounds.")

        self.min_speed_kmh = min_speed_kmh
        self.max_speed_kmh = max_speed_kmh

    def estimate(
        self,
        entry_time_s: Optional[float],
        exit_time_s: float,
        distance_m: float,
        distance_verified: bool = False
    ) -> SpeedMeasurement:
        """
        Estimate average vehicle speed between two measurement lines.

        Args:
            entry_time_s (Optional[float]): Interpolated L1 crossing time
                in source seconds, or None if L1 was not observed.
            exit_time_s (float): Interpolated L2 crossing time in the same
                source timebase.
            distance_m (float): Metric distance between L1 and L2.
            distance_verified (bool): Whether the distance was independently
                confirmed. This flag does not validate the speed accuracy.

        Returns:
            SpeedMeasurement: Result containing the estimated speed and
                measurement status. Invalid estimates have speed_kmh=None.
        """

        exit_time_s = float(exit_time_s)
        distance_m = float(distance_m)

        if not math.isfinite(exit_time_s):
            raise ValueError("exit_time_s must be finite.")

        if not math.isfinite(distance_m) or distance_m <= 0:
            raise ValueError("distance_m must be positive and finite.")

        if not isinstance(distance_verified, bool):
            raise ValueError("distance_verified must be a boolean.")

        travel_time_s = None
        speed_kmh = None
        status = "missing_entry"

        if entry_time_s is not None:

            entry_time_s = float(entry_time_s)

            if not math.isfinite(entry_time_s):
                raise ValueError("entry_time_s must be finite.")

            travel_time_s = exit_time_s - entry_time_s

            if not math.isfinite(travel_time_s) or travel_time_s <= 0:

                # Zero or negative duration does not define a usable speed.
                status = "invalid_travel_time"

            else:

                # Convert average speed from m/s to km/h.
                candidate_speed = 3.6 * (distance_m / travel_time_s)

                if (
                    math.isfinite(candidate_speed)
                    and self.min_speed_kmh <= candidate_speed
                    <= self.max_speed_kmh
                ):
                    speed_kmh = candidate_speed
                    status = "valid"

                else:
                    status = "implausible_speed"

        return SpeedMeasurement(
            entry_time_s=entry_time_s,
            exit_time_s=exit_time_s,
            travel_time_s=travel_time_s,
            distance_m=distance_m,
            distance_verified=distance_verified,
            speed_kmh=speed_kmh,
            measurement_status=status
        )
