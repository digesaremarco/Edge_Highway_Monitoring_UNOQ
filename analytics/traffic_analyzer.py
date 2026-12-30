"""
Traffic analysis coordinator for the highway monitoring pipeline.

TrafficAnalyzer combines virtual line crossing detection, timestamp-based
speed estimation, duplicate-safe vehicle counting and incremental traffic
statistics. It consumes confirmed tracked detections in original frame
coordinates and emits crossing events, completed vehicle passages and
finalized statistics windows.

Only the latest observation, entry timestamp and class vote are needed
for each tracked vehicle. Complete trajectories are not required.
"""

import math
from dataclasses import asdict, dataclass, field
from numbers import Integral
from typing import Callable, Dict, Iterable, Mapping, Optional, Tuple

import numpy as np

from ..data_types import Detections
from .speed_estimator import SpeedEstimator, SpeedMeasurement
from .traffic_statistics import TrafficStatistics
from .vehicle_counter import VehicleCounter
from .virtual_line import Point, VirtualLine


@dataclass(frozen=True)
class MeasurementZone:
    """
    Two directed measurement lines and their configured metric separation.
    """

    entry: VirtualLine
    exit: VirtualLine
    distance_m: float
    distance_verified: bool


@dataclass(frozen=True)
class LineCrossingEvent:
    """
    Observed or interpolated crossing of a finite virtual line.
    """

    track_id: int
    carriageway: str
    line: str
    timestamp_s: float
    x_px: float
    y_px: float

    def to_record(self) -> dict:
        """
        Convert the event into a flat export record.

        Args:
            None.

        Returns:
            dict: Line crossing fields compatible with the notebook CSV.
        """

        return asdict(self)


@dataclass(frozen=True)
class VehiclePassage:
    """
    Counted downstream passage with its associated speed measurement.
    """

    track_id: int
    carriageway: str
    class_id: int
    class_name: str
    measurement: SpeedMeasurement
    speed_limit_kmh: Optional[float]

    @property
    def exceeds_limit(self) -> Optional[bool]:
        """
        Compare estimated speed against the configured threshold.

        Args:
            None.

        Returns:
            Optional[bool]: Threshold comparison, or None if unavailable.
        """

        return self.measurement.exceeds_limit(self.speed_limit_kmh)

    def to_record(self) -> dict:
        """
        Convert the passage into a flat export record.

        Args:
            None.

        Returns:
            dict: Vehicle, timing, speed and threshold fields compatible
                with the traffic analysis notebook CSV.
        """

        return {
            "track_id": self.track_id,
            "carriageway": self.carriageway,
            "class_id": self.class_id,
            "class_name": self.class_name,
            **asdict(self.measurement),
            "speed_limit_kmh": self.speed_limit_kmh,
            "exceeds_limit": self.exceeds_limit
        }


@dataclass(frozen=True)
class TrafficUpdate:
    """
    Newly generated analytics results for a processed frame.

    Completed statistics windows can be persisted by the caller.
    """

    timestamp_s: float
    crossings: Tuple[LineCrossingEvent, ...]
    passages: Tuple[VehiclePassage, ...]
    completed_windows: Tuple[dict, ...]
    total_count: int


@dataclass
class _TrackState:
    """
    Minimal analytics state associated with a single persistent tracking ID.
    """

    carriageway: str
    previous_point: Optional[Point] = None
    previous_time: Optional[float] = None
    entry_time: Optional[float] = None
    class_scores: Dict[int, float] = field(default_factory=dict)
    passage: Optional[VehiclePassage] = None


class TrafficAnalyzer:
    """
    Stateful, frame-by-frame traffic analysis for independent carriageways.
    """

    def __init__(
        self,
        line_config: Mapping,
        directions: Mapping[str, int],
        class_names: Mapping[int, str],
        carriageway_index: Callable[[int], int],
        speed_limits: Optional[Mapping[str, float]] = None,
        limit_overrides: Optional[Mapping[str, Mapping[str, float]]] = None,
        max_gap_s: float = 0.6,
        min_speed_kmh: float = 1.0,
        max_speed_kmh: float = 250.0,
        window_seconds: float = 10.0,
        allowed_lateness_s: Optional[float] = None,
        speed_bin_width_kmh: float = 1.0
    ) -> None:
        """
        Initialize the measurement geometry and streaming analytics modules.

        Args:
            line_config (Mapping): Entry and exit endpoints, distance_m and
                distance_verified for each carriageway.
            directions (Mapping[str, int]): Expected y-motion directions,
                ordered exactly like the carriageway tracker polygons.
            class_names (Mapping[int, str]): Supported vehicle class names.
            carriageway_index (Callable[[int], int]): Tracker method decoding
                a global tracking ID into its zero-based carriageway index.
            speed_limits (Optional[Mapping[str, float]]): Configured speed
                thresholds by vehicle class name.
            limit_overrides (Optional[Mapping]): Per-carriageway threshold
                overrides, keyed by class name. None disables a threshold.
            max_gap_s (float): Maximum gap accepted for crossing interpolation.
            min_speed_kmh (float): Lower plausible estimated speed.
            max_speed_kmh (float): Upper plausible estimated speed.
            window_seconds (float): Duration of statistics windows.
            allowed_lateness_s (Optional[float]): Statistics event buffer
                delay. Defaults to max_gap_s and must not be smaller.
            speed_bin_width_kmh (float): Speed quantile histogram resolution.

        Returns:
            None.
        """

        self.carriageway_names = tuple(directions)

        self.counter = VehicleCounter(class_names, self.carriageway_names)

        self.class_names = dict(class_names)

        if not callable(carriageway_index):
            raise ValueError("Provide the tracker's carriageway index decoder.")

        self.carriageway_index = carriageway_index

        if set(line_config) != set(self.carriageway_names):
            raise ValueError("Configure measurement lines for every carriageway.")

        self.zones = {}

        for name in self.carriageway_names:

            config = line_config[name]
            direction = directions[name]

            entry = VirtualLine(*config["entry"], direction=direction)
            exit_line = VirtualLine(*config["exit"], direction=direction)

            entry_y = (entry.start[1], entry.end[1])
            exit_y = (exit_line.start[1], exit_line.end[1])

            # The two segments must be disjoint in the travel direction.
            if direction == 1:
                ordered = max(entry_y) < min(exit_y)
            else:
                ordered = min(entry_y) > max(exit_y)

            if not ordered:
                raise ValueError(f"{name}: entry and exit lines are incorrectly ordered.")

            distance = float(config["distance_m"])
            verified = config["distance_verified"]

            if not math.isfinite(distance) or distance <= 0:
                raise ValueError(f"{name}: distance_m must be positive and finite.")

            if not isinstance(verified, bool):
                raise ValueError(f"{name}: distance_verified must be a boolean.")

            self.zones[name] = MeasurementZone(
                entry, exit_line, distance, verified
            )

        self.speed_limits = dict(speed_limits or {})
        self.limit_overrides = {
            name: dict(limits)
            for name, limits in (limit_overrides or {}).items()
        }

        valid_names = set(self.class_names.values())

        if set(self.limit_overrides) - set(self.carriageway_names):
            raise ValueError("Unknown carriageway in speed threshold overrides.")

        for limits in [self.speed_limits, *self.limit_overrides.values()]:

            if set(limits) - valid_names:
                raise ValueError("Unknown vehicle class in speed thresholds.")

            for name, limit in limits.items():

                if limit is not None:

                    limit = float(limit)

                    if not math.isfinite(limit) or limit <= 0:
                        raise ValueError("Speed thresholds must be positive and finite.")

                    limits[name] = limit

        self.max_gap_s = float(max_gap_s)

        if not math.isfinite(self.max_gap_s) or self.max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive and finite.")

        lateness = (
            self.max_gap_s
            if allowed_lateness_s is None
            else float(allowed_lateness_s)
        )

        if lateness < self.max_gap_s:
            raise ValueError("Statistics lateness must be at least max_gap_s.")

        self.speed_estimator = SpeedEstimator(
            min_speed_kmh=min_speed_kmh,
            max_speed_kmh=max_speed_kmh
        )

        self.statistics = TrafficStatistics(
            class_names=self.class_names,
            carriageways=self.carriageway_names,
            window_seconds=window_seconds,
            allowed_lateness_s=lateness,
            speed_bin_width_kmh=speed_bin_width_kmh,
            max_speed_kmh=max_speed_kmh
        )

        self._states: Dict[int, _TrackState] = {}
        self._last_timestamp = None
        self._closed = False

    def validate_geometry(self, camera_config: Mapping) -> None:
        """
        Validate measurement lines against the configured camera geometry.

        Args:
            camera_config (Mapping): Camera YAML containing resolution, ROI,
                carriageway directions and polygons.

        Returns:
            None. Raises ValueError if any segment lies outside its region
                or the geometry differs from the tracker configuration.
        """

        import cv2

        regions = camera_config["carriageways"]

        if tuple(regions) != self.carriageway_names:
            raise ValueError("Carriageway order differs from the tracker configuration.")

        width, height = camera_config["camera"]["resolution"]
        roi = camera_config["roi"]

        for name, zone in self.zones.items():

            if regions[name]["direction"] != zone.entry.direction:
                raise ValueError(f"{name}: inconsistent carriageway direction.")

            polygon = np.asarray(regions[name]["polygon"], dtype=np.float32)

            for line_name, line in (("entry", zone.entry), ("exit", zone.exit)):

                # Check the complete segment at multiple positions.
                for x, y in np.linspace(line.start, line.end, 11):

                    if not (0 <= x < width and 0 <= y < height):
                        raise ValueError(f"{name}/{line_name}: line outside original image.")

                    if not (
                        roi["x"] <= x <= roi["x"] + roi["width"]
                        and roi["y"] <= y <= roi["y"] + roi["height"]
                    ):
                        raise ValueError(f"{name}/{line_name}: line outside ROI.")

                    # One-pixel tolerance for rounded polygon boundaries.
                    if cv2.pointPolygonTest(polygon, (float(x), float(y)), True) < -1.0:
                        raise ValueError(f"{name}/{line_name}: line outside carriageway.")

    def _get_carriageway(self, track_id: int) -> str:
        """
        Recover the carriageway assigned to a global tracking ID.

        Args:
            track_id (int): Positive global tracking ID.

        Returns:
            str: Configured carriageway name.
        """

        index = self.carriageway_index(track_id)

        if not isinstance(index, Integral) or not 0 <= index < len(self.carriageway_names):
            raise ValueError(f"Invalid carriageway index for track {track_id}.")

        return self.carriageway_names[int(index)]

    def _complete(
        self,
        track_id: int,
        state: _TrackState,
        exit_time: float
    ) -> VehiclePassage:
        """
        Count a downstream crossing and create its speed result.

        Args:
            track_id (int): Global tracking ID.
            state (_TrackState): Current line-crossing and class-vote state.
            exit_time (float): Interpolated downstream crossing timestamp.

        Returns:
            VehiclePassage: Counted vehicle and its speed measurement.
        """

        zone = self.zones[state.carriageway]

        # Confidence-weighted vote, with deterministic class-ID tie breaking.
        class_id = max(sorted(state.class_scores), key=state.class_scores.get)
        class_name = self.class_names[class_id]

        speed_limit = self.limit_overrides.get(state.carriageway, {}).get(
            class_name, self.speed_limits.get(class_name)
        )

        measurement = self.speed_estimator.estimate(
            entry_time_s=state.entry_time,
            exit_time_s=exit_time,
            distance_m=zone.distance_m,
            distance_verified=zone.distance_verified
        )

        passage = VehiclePassage(
            track_id=track_id,
            carriageway=state.carriageway,
            class_id=class_id,
            class_name=class_name,
            measurement=measurement,
            speed_limit_kmh=speed_limit
        )

        counted = self.counter.register_passage(
            track_id, state.carriageway, class_id
        )

        if not counted:
            raise RuntimeError(f"Track {track_id} was already counted.")

        self.statistics.record_passage(
            state.carriageway,
            class_id,
            measurement,
            speed_limit
        )

        state.passage = passage

        return passage

    def _observe(
        self,
        track_id: int,
        carriageway: str,
        point: Point,
        timestamp: float,
        class_id: int,
        confidence: float
    ):
        """
        Update the line-crossing state of one observed vehicle.

        Args:
            track_id (int): Global tracking ID.
            carriageway (str): Assigned carriageway.
            point (Point): Observed bounding-box bottom center.
            timestamp (float): Source timestamp in seconds.
            class_id (int): Observed vehicle class.
            confidence (float): Observed detection confidence.

        Returns:
            tuple: Newly detected crossing events and an optional completed
                vehicle passage.
        """

        state = self._states.setdefault(
            track_id, _TrackState(carriageway)
        )

        if state.passage is not None:
            return [], None

        state.class_scores[class_id] = (
            state.class_scores.get(class_id, 0.0) + confidence
        )

        candidates = []

        if state.previous_point is not None:

            zone = self.zones[carriageway]

            for line_name, line in (("entry", zone.entry), ("exit", zone.exit)):

                crossing = line.crossing(
                    state.previous_point,
                    state.previous_time,
                    point,
                    timestamp,
                    self.max_gap_s
                )

                if crossing is not None:

                    crossing_time, crossing_point = crossing
                    candidates.append((crossing_time, line_name, crossing_point))

        events = []
        passage = None

        # A sampled motion segment may cross both lines. Handle its
        # interpolated events in chronological order.
        for crossing_time, line_name, crossing_point in sorted(candidates):

            if line_name == "entry" and state.entry_time is not None:
                continue

            events.append(LineCrossingEvent(
                track_id=track_id,
                carriageway=carriageway,
                line=line_name,
                timestamp_s=crossing_time,
                x_px=crossing_point[0],
                y_px=crossing_point[1]
            ))

            if line_name == "entry":
                state.entry_time = crossing_time

            else:
                # The vehicle is counted even when its entry was not observed.
                passage = self._complete(track_id, state, crossing_time)
                break

        state.previous_point = point
        state.previous_time = timestamp

        return events, passage

    def update(
        self,
        detections: Detections,
        timestamp_s: float,
        active_track_ids: Optional[Iterable[int]] = None
    ) -> TrafficUpdate:
        """
        Analyze all confirmed tracked observations of a processed frame.

        Args:
            detections (Detections): Confirmed vehicle observations with
                global tracking IDs in original frame coordinates.
            timestamp_s (float): Frame source timestamp in seconds.
            active_track_ids (Optional[Iterable[int]]): All still-existing
                tracker IDs, including temporarily lost tracks. If supplied,
                permanently retired states are released after processing.

        Returns:
            TrafficUpdate: New crossings, new counted passages, finalized
                statistics windows and current cumulative vehicle count.

        Note:
            Call once per processed frame, including frames with no
            detections. If active_track_ids is omitted, all analytics states
            are retained for offline inspection.
        """

        timestamp_s = float(timestamp_s)

        if self._closed:
            raise RuntimeError("Traffic analysis session has already been closed.")

        if not math.isfinite(timestamp_s):
            raise ValueError("timestamp_s must be finite.")

        if self._last_timestamp is not None and timestamp_s <= self._last_timestamp:
            raise ValueError("Frame timestamps must increase strictly.")

        if len(detections) and detections.tracker_id is None:
            raise ValueError("Traffic analysis requires tracking IDs.")

        track_ids = (
            detections.tracker_id.tolist()
            if detections.tracker_id is not None else []
        )

        if len(set(track_ids)) != len(track_ids) or any(t < 1 for t in track_ids):
            raise ValueError("Tracking IDs must be positive and unique per frame.")

        if (
            not np.isfinite(detections.xyxy).all()
            or np.any(detections.xyxy[:, 2:] <= detections.xyxy[:, :2])
            or not np.isfinite(detections.confidence).all()
            or np.any((detections.confidence < 0) | (detections.confidence > 1))
            or any(int(c) not in self.class_names for c in detections.class_id)
        ):
            raise ValueError("Invalid vehicle observations.")

        active_ids = None

        if active_track_ids is not None:

            active_ids = self._validate_active_ids(active_track_ids)

            if not set(track_ids).issubset(active_ids):
                raise ValueError("Active IDs must include every observed track.")

        centers = detections.get_bottom_centers()
        observations = []

        # Validate carriageway assignment before changing analytics state.
        for track_id, point, class_id, confidence in zip(
            track_ids, centers, detections.class_id, detections.confidence
        ):
            carriageway = self._get_carriageway(track_id)
            state = self._states.get(track_id)

            if state is not None and state.carriageway != carriageway:
                raise ValueError(f"Track {track_id} changed carriageway assignment.")

            observations.append((
                track_id, carriageway,
                (float(point[0]), float(point[1])),
                int(class_id), float(confidence)
            ))

        if self._last_timestamp is None:
            self.statistics.advance(timestamp_s)

        crossings = []
        passages = []

        for track_id, carriageway, point, class_id, confidence in observations:

            events, passage = self._observe(
                track_id, carriageway, point,
                timestamp_s, class_id, confidence
            )

            crossings.extend(events)

            if passage is not None:
                passages.append(passage)

        windows = self.statistics.advance(timestamp_s)

        self._last_timestamp = timestamp_s

        if active_ids is not None:
            self.prune_retired_tracks(active_ids)

        return TrafficUpdate(
            timestamp_s=timestamp_s,
            crossings=tuple(sorted(crossings, key=lambda event: event.timestamp_s)),
            passages=tuple(sorted(passages, key=lambda item: item.measurement.exit_time_s)),
            completed_windows=tuple(windows),
            total_count=self.counter.total_count
        )

    @staticmethod
    def _validate_active_ids(active_track_ids: Iterable[int]) -> set:
        """
        Normalize the set of tracks still retained by the tracker.

        Args:
            active_track_ids (Iterable[int]): Positive global tracking IDs.

        Returns:
            set: Validated active and temporarily lost tracking IDs.
        """

        ids = set()

        for track_id in active_track_ids:

            if (
                not isinstance(track_id, Integral)
                or isinstance(track_id, bool)
                or track_id < 1
            ):
                raise ValueError("Active tracking IDs must be positive integers.")

            ids.add(int(track_id))

        return ids

    def prune_retired_tracks(self, active_track_ids: Iterable[int]) -> Tuple[int, ...]:
        """
        Release analytics state for tracks permanently removed by the tracker.

        Args:
            active_track_ids (Iterable[int]): All existing tracker IDs,
                including temporarily lost tracks.

        Returns:
            tuple: IDs whose analytics states were removed.

        Note:
            Do not pass only the currently visible IDs: lost tracks may
            reappear. A retired global ID must never be reused.
        """

        active_ids = self._validate_active_ids(active_track_ids)

        retired = tuple(
            track_id
            for track_id in self._states
            if track_id not in active_ids
        )

        self.counter.release_retired_tracks(retired)

        for track_id in retired:
            del self._states[track_id]

        return retired

    def get_passage(self, track_id: int) -> Optional[VehiclePassage]:
        """
        Retrieve a retained completed passage, for example for visualization.

        Args:
            track_id (int): Global tracking ID.

        Returns:
            Optional[VehiclePassage]: Completed passage or None if not
                counted yet or its analytics state has been retired.
        """

        state = self._states.get(int(track_id))

        return state.passage if state is not None else None

    def get_counts(self) -> dict:
        """
        Return immediate cumulative vehicle counts.

        Args:
            None.

        Returns:
            dict: Counts by vehicle class and carriageway.
        """

        return self.counter.get_counts()

    def get_statistics(self) -> dict:
        """
        Return cumulative, event-time-ordered traffic statistics.

        Args:
            None.

        Returns:
            dict: Aggregate metrics through the statistics watermark.
                The count can temporarily trail the immediate counter.
        """

        return self.statistics.get_snapshot()

    def flush(self) -> Tuple[dict, ...]:
        """
        Close the session after the final processed frame.

        Args:
            None. Uses the latest processed source timestamp.

        Returns:
            tuple: Finalized statistics windows, including any final partial
                window. Cumulative statistics now include all passages.
        """

        if self._closed or self._last_timestamp is None:
            raise RuntimeError("No open traffic analysis session to finalize.")

        windows = self.statistics.flush(self._last_timestamp)
        self._closed = True

        return tuple(windows)
