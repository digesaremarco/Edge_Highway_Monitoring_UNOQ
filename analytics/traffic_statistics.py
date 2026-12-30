"""
Incremental traffic statistics for the highway monitoring pipeline.

TrafficStatistics aggregates confirmed downstream passages by vehicle class,
carriageway and time window. It computes vehicle counts, estimated speeds,
configured threshold exceedances, equivalent traffic flow and headway.

A short event-time buffer accommodates interpolated crossing timestamps
that may arrive out of chronological order. Completed windows are returned
to the caller for storage; complete trajectories or passage histories
are not retained. Median and P85 speeds use a fixed-resolution histogram.
"""

import heapq
import math
from collections import Counter
from numbers import Integral
from typing import Dict, List, Mapping, Optional, Sequence

from .speed_estimator import SpeedMeasurement


class _GroupAccumulator:
    """
    Incremental statistics for one traffic group.
    """

    def __init__(self, speed_bin_width_kmh: float) -> None:
        """
        Initialize the aggregate counters and speed histogram.

        Args:
            speed_bin_width_kmh (float): Speed quantization resolution.

        """

        self.bin_width = speed_bin_width_kmh
        self.vehicles = 0
        self.valid_speeds = 0
        self.verified_distances = 0
        self.speed_sum = 0.0
        self.speed_histogram = Counter()
        self.threshold_assessed = 0
        self.threshold_exceedances = 0
        self.headway_count = 0
        self.headway_sum = 0.0

    def add(
        self,
        speed_kmh: Optional[float],
        exceeds_limit: Optional[bool],
        distance_verified: bool,
        headway_s: Optional[float] = None
    ) -> None:
        """
        Accumulate one counted vehicle passage.

        Args:
            speed_kmh (Optional[float]): Valid speed estimate, if available.
            exceeds_limit (Optional[bool]): Configured threshold comparison.
            distance_verified (bool): Whether the metric distance was verified.
            headway_s (Optional[float]): Gap to the preceding passage on
                the same carriageway.

        """

        self.vehicles += 1

        if speed_kmh is not None:

            self.valid_speeds += 1
            self.speed_sum += speed_kmh
            self.verified_distances += int(distance_verified)

            # Quantize only the histogram; the mean uses unrounded speeds.
            bin_index = int(math.floor(speed_kmh / self.bin_width + 0.5))
            self.speed_histogram[bin_index] += 1

        if exceeds_limit is not None:

            self.threshold_assessed += 1
            self.threshold_exceedances += int(exceeds_limit)

        if headway_s is not None:

            self.headway_count += 1
            self.headway_sum += headway_s

    def _value_at_rank(self, rank: int) -> float:
        """
        Retrieve an approximate ordered speed from the histogram.

        Args:
            rank (int): Zero-based rank in the observed speed distribution.

        Returns:
            float: Speed represented by the corresponding histogram bin.
        """

        cumulative = 0

        for bin_index, count in sorted(self.speed_histogram.items()):

            cumulative += count

            if rank < cumulative:
                return bin_index * self.bin_width

        raise IndexError("Speed rank exceeds the histogram size.")

    def quantile(self, q: float) -> Optional[float]:
        """
        Estimate a speed quantile using histogram order statistics.

        Args:
            q (float): Quantile between zero and one.

        Returns:
            Optional[float]: Approximate speed quantile, or None when
                there are no valid estimates.
        """

        if self.valid_speeds == 0:
            return None

        rank = q * (self.valid_speeds - 1)
        lower = math.floor(rank)
        upper = math.ceil(rank)

        low_speed = self._value_at_rank(lower)
        high_speed = self._value_at_rank(upper)

        return low_speed + (rank - lower) * (high_speed - low_speed)

    def summary(self, duration_s: float) -> Dict[str, object]:
        """
        Calculate the current statistics for the accumulated group.

        Args:
            duration_s (float): Observed duration in source seconds.

        Returns:
            dict: Counts, speed metrics, threshold metrics and flow.
                Undefined values are represented by None.
        """

        return {
            "vehicles": self.vehicles,
            "valid_speed_estimates": self.valid_speeds,
            "verified_distance_estimates": self.verified_distances,
            "speed_coverage_pct": (
                100.0 * self.valid_speeds / self.vehicles
                if self.vehicles else None
            ),
            "mean_speed_kmh": (
                self.speed_sum / self.valid_speeds
                if self.valid_speeds else None
            ),
            "median_speed_kmh": self.quantile(0.5),
            "p85_speed_kmh": self.quantile(0.85),
            "threshold_assessed": self.threshold_assessed,
            "threshold_exceedances": self.threshold_exceedances,
            "exceedance_pct": (
                100.0 * self.threshold_exceedances / self.threshold_assessed
                if self.threshold_assessed else None
            ),
            "equivalent_flow_veh_h": (
                3600.0 * self.vehicles / duration_s
                if duration_s > 0 else None
            ),
            "mean_headway_s": (
                self.headway_sum / self.headway_count
                if self.headway_count else None
            )
        }


class _TrafficAccumulator:
    """
    Aggregate a collection of traffic groups for one observation period.
    """

    def __init__(self, class_names, carriageways, bin_width) -> None:
        """
        Initialize overall, class and carriageway accumulators.

        Args:
            class_names (Sequence[str]): Vehicle class names.
            carriageways (Sequence[str]): Configured carriageway names.
            bin_width (float): Speed histogram quantization resolution.

        """

        self.overall = _GroupAccumulator(bin_width)

        self.by_class = {
            name: _GroupAccumulator(bin_width)
            for name in class_names
        }

        self.by_carriageway = {
            name: _GroupAccumulator(bin_width)
            for name in carriageways
        }

        self.by_carriageway_and_class = {
            carriageway: {
                name: _GroupAccumulator(bin_width)
                for name in class_names
            }
            for carriageway in carriageways
        }

    def add(self, carriageway, class_name, speed, exceeds, verified, headway):
        """
        Register one passage in all relevant aggregate groups.

        Args:
            carriageway (str): Carriageway of the counted vehicle.
            class_name (str): Vehicle class name.
            speed (Optional[float]): Valid speed estimate in km/h.
            exceeds (Optional[bool]): Configured threshold exceedance.
            verified (bool): Metric distance verification flag.
            headway (Optional[float]): Same-carriageway passage gap in seconds.

        """

        self.overall.add(speed, exceeds, verified, headway)
        self.by_class[class_name].add(speed, exceeds, verified)
        self.by_carriageway[carriageway].add(speed, exceeds, verified, headway)

        self.by_carriageway_and_class[carriageway][class_name].add(
            speed, exceeds, verified
        )

    def snapshot(self, start_s, end_s) -> Dict[str, object]:
        """
        Create a serializable summary for an observation period.

        Args:
            start_s (float): Period start timestamp.
            end_s (float): Period end timestamp.

        Returns:
            dict: Overall and grouped traffic statistics.
        """

        duration = end_s - start_s
        by_class = {
            name: group.summary(duration)
            for name, group in self.by_class.items()
        }

        for data in by_class.values():

            data["vehicle_share_pct"] = (
                100.0 * data["vehicles"] / self.overall.vehicles
                if self.overall.vehicles else None
            )

        return {
            "start_time_s": start_s,
            "end_time_s": end_s,
            "duration_s": duration,
            "overall": self.overall.summary(duration),
            "by_class": by_class,
            "by_carriageway": {
                name: group.summary(duration)
                for name, group in self.by_carriageway.items()
            },
            "by_carriageway_and_class": {
                name: {
                    class_name: group.summary(duration)
                    for class_name, group in groups.items()
                }
                for name, groups in self.by_carriageway_and_class.items()
            }
        }


class TrafficStatistics:
    """
    Streaming traffic statistics with time-window aggregation.
    """

    def __init__(
        self,
        class_names: Mapping[int, str],
        carriageways: Sequence[str],
        window_seconds: float = 10.0,
        allowed_lateness_s: float = 0.6,
        speed_bin_width_kmh: float = 1.0,
        max_speed_kmh: float = 250.0
    ) -> None:
        """
        Initialize the traffic statistics configuration.

        Args:
            class_names (Mapping[int, str]): Class ID to vehicle name mapping.
            carriageways (Sequence[str]): Configured carriageway names.
            window_seconds (float): Duration of each non-overlapping window.
            allowed_lateness_s (float): Maximum crossing-event lateness.
                Set at least as large as the maximum crossing observation gap.
            speed_bin_width_kmh (float): Histogram resolution for quantiles.
            max_speed_kmh (float): Maximum speed accepted by the histogram;
                should match the speed estimator's upper plausibility bound.

        """

        self.class_names = dict(class_names)
        self.carriageways = tuple(carriageways)

        if (
            not self.class_names
            or any(
                not isinstance(k, Integral) or isinstance(k, bool)
                or k < 0 or not isinstance(v, str) or not v.strip()
                for k, v in self.class_names.items()
            )
            or len(set(self.class_names.values())) != len(self.class_names)
        ):
            raise ValueError("Provide unique, valid vehicle class names and IDs.")

        if (
            isinstance(carriageways, str)
            or not self.carriageways
            or any(not isinstance(n, str) or not n.strip() for n in self.carriageways)
            or len(set(self.carriageways)) != len(self.carriageways)
        ):
            raise ValueError("Provide unique carriageway names.")

        self.window_seconds = float(window_seconds)
        self.allowed_lateness_s = float(allowed_lateness_s)
        self.speed_bin_width_kmh = float(speed_bin_width_kmh)
        self.max_speed_kmh = float(max_speed_kmh)

        if (
            not math.isfinite(self.window_seconds) or self.window_seconds <= 0
            or not math.isfinite(self.allowed_lateness_s) or self.allowed_lateness_s < 0
            or not math.isfinite(self.speed_bin_width_kmh) or self.speed_bin_width_kmh <= 0
            or not math.isfinite(self.max_speed_kmh) or self.max_speed_kmh <= 0
            or not math.isfinite(self.max_speed_kmh / self.speed_bin_width_kmh)
        ):
            raise ValueError("Invalid statistics configuration.")

        self._start_s = None
        self._last_frame_s = None
        self._watermark_s = None
        self._window_index = 0
        self._last_exit_by_carriageway = {}
        self._pending = []
        self._sequence = 0
        self._closed = False

        self._cumulative = self._new_accumulator()
        self._window = self._new_accumulator()

    def _new_accumulator(self) -> _TrafficAccumulator:
        """
        Create an empty accumulator with the configured traffic groups.

        Returns:
            _TrafficAccumulator: New empty accumulator.
        """

        return _TrafficAccumulator(
            tuple(self.class_names.values()),
            self.carriageways,
            self.speed_bin_width_kmh
        )

    def record_passage(
        self,
        carriageway: str,
        class_id: int,
        measurement: SpeedMeasurement,
        speed_limit_kmh: Optional[float] = None
    ) -> None:
        """
        Queue one newly counted downstream passage for ordered aggregation.

        Args:
            carriageway (str): Carriageway assigned by the tracker.
            class_id (int): Vehicle class selected by the traffic analyzer.
            measurement (SpeedMeasurement): Speed result, including exit
                timestamp and measurement status.
            speed_limit_kmh (Optional[float]): Configured speed threshold.

        Note:
            Call only for a passage accepted by VehicleCounter. Invalid or
            missing speed estimates still contribute to vehicle counts.
            Call advance() for every processed frame to bound the buffer.
        """

        if self._closed or self._start_s is None:
            raise RuntimeError("Start an active statistics session with advance().")

        if carriageway not in self.carriageways:
            raise ValueError(f"Unknown carriageway: {carriageway}")

        if (
            not isinstance(class_id, Integral)
            or isinstance(class_id, bool)
            or class_id not in self.class_names
        ):
            raise ValueError(f"Unknown vehicle class ID: {class_id}")

        timestamp = float(measurement.exit_time_s)

        if not math.isfinite(timestamp):
            raise ValueError("Exit timestamp must be finite.")

        if timestamp < self._watermark_s - 1e-9:
            raise ValueError("Passage arrived after its statistics window was finalized.")

        # Avoid numerical roundoff moving an event behind the watermark.
        timestamp = max(timestamp, self._watermark_s)

        speed = float(measurement.speed_kmh) if measurement.is_valid else None

        if speed is not None and (
            not math.isfinite(speed) or not 0 <= speed <= self.max_speed_kmh
        ):
            raise ValueError("Speed estimate exceeds the statistics bounds.")

        exceeds = measurement.exceeds_limit(speed_limit_kmh)

        heapq.heappush(self._pending, (
            timestamp, self._sequence, carriageway,
            self.class_names[int(class_id)], speed, exceeds,
            measurement.distance_verified
        ))

        self._sequence += 1

    def _window_start(self) -> float:
        """
        Compute the start of the active window.

        Returns:
            float: Window start in source seconds.
        """

        return self._start_s + self._window_index * self.window_seconds

    def _window_end(self) -> float:
        """
        Compute the exclusive end of the active window.

        Returns:
            float: Window end in source seconds.
        """

        return self._start_s + (self._window_index + 1) * self.window_seconds

    def _close_windows(self, timestamp: float) -> List[dict]:
        """
        Finalize complete windows up to the supplied timestamp.

        Args:
            timestamp (float): Event-time boundary in source seconds.

        Returns:
            list: Finalized window snapshots, including empty windows.
        """

        completed = []

        while self._window_end() <= timestamp:

            start = self._window_start()
            end = self._window_end()

            if end <= start:
                raise RuntimeError("Statistics window exceeds timestamp precision.")

            snapshot = self._window.snapshot(start, end)
            snapshot["is_partial"] = False
            completed.append(snapshot)

            self._window_index += 1
            self._window = self._new_accumulator()

        return completed

    def _process_until(self, timestamp: float) -> List[dict]:
        """
        Aggregate pending events in source timestamp order.

        Args:
            timestamp (float): Watermark up to which events are processed.

        Returns:
            list: Complete window snapshots in chronological order.
        """

        completed = []

        while self._pending and self._pending[0][0] <= timestamp:

            event = heapq.heappop(self._pending)
            event_time, _, carriageway, name, speed, exceeds, verified = event

            # Windows are half-open: events on a boundary belong to the
            # following window.
            completed.extend(self._close_windows(event_time))

            previous_exit = self._last_exit_by_carriageway.get(carriageway)

            headway = (
                event_time - previous_exit
                if previous_exit is not None else None
            )

            self._last_exit_by_carriageway[carriageway] = event_time

            self._cumulative.add(carriageway, name, speed, exceeds, verified, headway)
            self._window.add(carriageway, name, speed, exceeds, verified, headway)

        completed.extend(self._close_windows(timestamp))

        self._watermark_s = timestamp

        return completed

    def advance(self, timestamp_s: float) -> List[dict]:
        """
        Advance the observation clock after each processed frame.

        Args:
            timestamp_s (float): Frame acquisition or video timestamp.
                On the first call, establishes the session time origin.

        Returns:
            list: Newly finalized time windows ready for persistent storage.

        Note:
            The watermark trails the latest frame by allowed_lateness_s
            to accommodate interpolated crossings from missed observations.
        """

        timestamp_s = float(timestamp_s)

        if self._closed:
            raise RuntimeError("Statistics session has already been closed.")

        if not math.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite.")

        if self._last_frame_s is not None and timestamp_s < self._last_frame_s:
            raise ValueError("Frame timestamps must be non-decreasing.")

        if self._start_s is None:

            if timestamp_s + self.window_seconds <= timestamp_s:
                raise ValueError("Window duration is too small for the timestamp precision.")

            self._start_s = timestamp_s
            self._last_frame_s = timestamp_s
            self._watermark_s = timestamp_s

            return []

        self._last_frame_s = timestamp_s

        watermark = max(
            self._start_s,
            timestamp_s - self.allowed_lateness_s
        )

        return self._process_until(watermark)

    def get_snapshot(self) -> Dict[str, object]:
        """
        Return cumulative statistics through the current event-time watermark.

        Returns:
            dict: Overall and grouped statistics, including the number
                of passages still pending in the lateness buffer.
        """

        if self._start_s is None:
            raise RuntimeError("Start the statistics session with advance().")

        snapshot = self._cumulative.snapshot(
            self._start_s,
            self._watermark_s
        )

        snapshot["pending_passages"] = len(self._pending)
        snapshot["speed_bin_width_kmh"] = self.speed_bin_width_kmh

        return snapshot

    def flush(self, timestamp_s: float) -> List[dict]:
        """
        Finalize all pending passages and close the statistics session.

        Args:
            timestamp_s (float): Final observed source timestamp.

        Returns:
            list: Remaining completed windows and the final partial window,
                if any. Subsequent get_snapshot() calls include all events.
        """

        timestamp_s = float(timestamp_s)

        if self._closed:
            raise RuntimeError("Statistics session has already been closed.")

        if (
            self._start_s is None
            or not math.isfinite(timestamp_s)
            or timestamp_s < self._last_frame_s
        ):
            raise ValueError("Invalid final observation timestamp.")

        if any(event[0] > timestamp_s for event in self._pending):
            raise ValueError("Pending passages extend beyond the final timestamp.")

        self._last_frame_s = timestamp_s

        completed = self._process_until(timestamp_s)

        if timestamp_s > self._window_start() or self._window.overall.vehicles:

            snapshot = self._window.snapshot(
                self._window_start(),
                timestamp_s
            )

            snapshot["is_partial"] = True
            completed.append(snapshot)

        self._closed = True

        return completed
