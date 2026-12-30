"""
Integration pipeline for the highway monitoring system.

HighwayMonitoringPipeline connects vehicle detection, carriageway-aware
tracking, trajectory management, optional traffic analysis and visualization.
It loads the camera, detector, tracker and traffic configurations from YAML
files when their corresponding components are enabled.

Frame acquisition remains independent: both recorded videos and live
cameras provide FramePacket objects with source timestamps. Each pipeline
instance maintains tracking state for a single continuous session.
"""

import math
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path
from time import perf_counter
from typing import Dict, Iterable, Iterator, Optional, Tuple, Union

import numpy as np
import yaml

from .analytics.traffic_analyzer import TrafficAnalyzer, TrafficUpdate
from .data_types import Detections, FramePacket
from .roi import ROI
from .tracking.carriageway_tracker import CarriagewayAwareTracker
from .trajectory_manager import TrajectoryManager
from .vehicle_detector import VEHICLE_CLASSES, VehicleDetector
from .visualization import Visualizer


@dataclass(eq=False)
class PipelineResult:
    """
    Output of processing a single frame.

    Attributes:
        packet (FramePacket): Original frame and source metadata.
        detections (Detections): Detector output before tracking.
        tracked_detections (Detections): Confirmed vehicle observations.
        annotated_frame (Optional[np.ndarray]): Annotated BGR image.
        timings_ms (Dict[str, float]): Processing durations in milliseconds,
            independent of the source timestamp.
        traffic_update (Optional[TrafficUpdate]): Newly generated crossings,
            passages and completed traffic statistics windows. None when
            traffic analysis is disabled.
    """

    packet: FramePacket
    detections: Detections
    tracked_detections: Detections
    annotated_frame: Optional[np.ndarray]
    timings_ms: Dict[str, float]
    traffic_update: Optional[TrafficUpdate] = None


class HighwayMonitoringPipeline:
    """
    Stateful integration of the vehicle detection and tracking components.
    """

    def __init__(
        self,
        detector: VehicleDetector,
        tracker: CarriagewayAwareTracker,
        trajectory_manager: TrajectoryManager,
        visualizer: Optional[Visualizer] = None,
        expected_resolution: Optional[Tuple[int, int]] = None,
        max_idle_seconds: Optional[float] = None,
        camera_id: Optional[str] = None,
        traffic_analyzer: Optional[TrafficAnalyzer] = None
    ) -> None:
        """
        Initialize the pipeline using existing components.

        Args:
            detector (VehicleDetector): Configured ONNX vehicle detector.
            tracker (CarriagewayAwareTracker): Independent road trackers.
            trajectory_manager (TrajectoryManager): Trajectory storage.
            visualizer (Optional[Visualizer]): Frame annotation component.
            expected_resolution (Optional[Tuple[int, int]]): Original
                camera resolution in (width, height) order.
            max_idle_seconds (Optional[float]): Remove stale trajectories
                after this duration. None retains all trajectories.
            camera_id (Optional[str]): Camera configuration identifier.
            traffic_analyzer (Optional[TrafficAnalyzer]): Streaming traffic
                analysis component. None preserves detection and tracking only.

        Returns:
            None.
        """

        if expected_resolution is not None:

            if (
                len(expected_resolution) != 2
                or any(
                    not isinstance(value, Integral)
                    or isinstance(value, bool)
                    or value <= 0
                    for value in expected_resolution
                )
            ):
                raise ValueError(
                    "expected_resolution must contain positive integer "
                    "width and height."
                )

            expected_resolution = tuple(expected_resolution)
            width, height = expected_resolution

            if detector.roi.x2 > width or detector.roi.y2 > height:
                raise ValueError("The configured ROI exceeds the frame size.")

            for polygon in tracker.polygons:

                if (
                    (polygon < 0).any()
                    or (polygon[:, 0] > width).any()
                    or (polygon[:, 1] > height).any()
                ):
                    raise ValueError(
                        "Carriageway polygons must lie within the frame."
                    )

        if max_idle_seconds is not None:

            max_lost_seconds = max(
                region.config["max_lost_seconds"]
                for region in tracker.trackers
            )

            if (
                not math.isfinite(max_idle_seconds)
                or max_idle_seconds <= max_lost_seconds
            ):
                raise ValueError(
                    "max_idle_seconds must be finite and greater than "
                    "the tracker's maximum lost-track duration."
                )

        self.detector = detector
        self.tracker = tracker
        self.trajectory_manager = trajectory_manager
        self.visualizer = visualizer
        self.expected_resolution = expected_resolution
        self.max_idle_seconds = max_idle_seconds
        self.camera_id = camera_id
        self.traffic_analyzer = traffic_analyzer
        self.last_timestamp = None
        self._traffic_finalized = False

    @staticmethod
    def _load_yaml(path: Path) -> dict:
        """
        Read a YAML configuration file.

        Args:
            path (Path): Configuration file path.

        Returns:
            dict: Parsed configuration mapping.
        """

        with path.open("r", encoding="utf-8") as file:
            config = yaml.safe_load(file)

        if not isinstance(config, dict):
            raise ValueError(f"Expected a YAML mapping in {path}.")

        return config

    @classmethod
    def from_config(
        cls,
        config_dir: Union[str, Path] = "config",
        project_root: Optional[Union[str, Path]] = None,
        max_history: Optional[int] = None,
        max_idle_seconds: Optional[float] = None,
        enable_visualization: bool = True,
        enable_traffic_analysis: bool = False
    ) -> "HighwayMonitoringPipeline":
        """
        Build the pipeline from the project YAML configurations.

        Args:
            config_dir (str or Path): Directory containing camera_config.yaml,
                detector_config.yaml, tracker_config.yaml and, if enabled,
                traffic_config.yaml.
            project_root (Optional[str or Path]): Base directory for relative
                model paths. Defaults to the parent of config_dir.
            max_history (Optional[int]): Maximum observations per trajectory.
                None preserves the complete history.
            max_idle_seconds (Optional[float]): Stale trajectory removal
                interval in source seconds. None disables removal.
            enable_visualization (bool): Initialize the visualizer.
            enable_traffic_analysis (bool): Initialize virtual line crossing,
                speed estimation, counting and traffic statistics.

        Returns:
            HighwayMonitoringPipeline: Configured processing pipeline.
        """

        config_dir = Path(config_dir).resolve()
        project_root = (
            config_dir.parent
            if project_root is None
            else Path(project_root).resolve()
        )

        camera_config = cls._load_yaml(config_dir / "camera_config.yaml")
        detector_config = cls._load_yaml(config_dir / "detector_config.yaml")
        tracker_config = cls._load_yaml(config_dir / "tracker_config.yaml")

        roi = ROI(**camera_config["roi"])

        # Keep low-confidence detections for the tracker's second stage.
        if (
            detector_config["confidence_threshold"]
            > tracker_config["low_conf_threshold"]
        ):
            raise ValueError(
                "Detector confidence_threshold must not exceed "
                "tracker low_conf_threshold."
            )

        detector_config["model_path"] = (
            project_root / Path(detector_config["model_path"])
        )

        detector = VehicleDetector(
            roi=roi,
            **detector_config
        )

        # Preserve YAML order for the global tracking ID mapping.
        carriageways = camera_config["carriageways"]
        polygons = [
            region["polygon"] for region in carriageways.values()
        ]
        directions = [
            region["direction"] for region in carriageways.values()
        ]

        tracker = CarriagewayAwareTracker(
            config=tracker_config,
            polygons=polygons,
            directions=directions
        )

        class_names = {
            class_id: VEHICLE_CLASSES[class_id]
            for class_id in detector.class_ids
        }

        trajectory_manager = TrajectoryManager(
            class_names=class_names,
            max_history=max_history
        )

        visualizer = None

        if enable_visualization:

            visualizer = Visualizer(
                class_names=class_names,
                roi=roi,
                polygons=tracker.polygons
            )

        traffic_analyzer = None

        if enable_traffic_analysis:

            traffic_config = cls._load_yaml(config_dir / "traffic_config.yaml")

            traffic_analyzer = TrafficAnalyzer(
                directions={
                    name: region["direction"]
                    for name, region in carriageways.items()
                },
                class_names=class_names,
                carriageway_index=tracker.get_carriageway_index,
                **traffic_config
            )

            traffic_analyzer.validate_geometry(camera_config)

        return cls(
            detector=detector,
            tracker=tracker,
            trajectory_manager=trajectory_manager,
            visualizer=visualizer,
            expected_resolution=tuple(camera_config["camera"]["resolution"]),
            max_idle_seconds=max_idle_seconds,
            camera_id=camera_config["camera"]["id"],
            traffic_analyzer=traffic_analyzer
        )

    def warmup(self, iterations: int = 3) -> None:
        """
        Warm up the ONNX inference session without updating tracking state.

        Args:
            iterations (int): Number of dummy inferences.

        Returns:
            None.
        """

        self.detector.warmup(iterations)

    def process(
        self,
        packet: FramePacket,
        visualize: bool = False,
        show_carriageways: bool = False,
        show_measurement_lines: bool = True,
        show_speed: bool = True,
        show_counts: bool = True
    ) -> PipelineResult:
        """
        Process one frame through detection, tracking and optional traffic analysis.

        Args:
            packet (FramePacket): Original frame, frame ID and source timestamp.
                Timestamps must increase strictly within the session.
            visualize (bool): Generate an annotated frame.
            show_carriageways (bool): Draw road polygons when visualizing.
            show_measurement_lines (bool): Draw virtual measurement lines.
            show_speed (bool): Display completed speed estimates.
            show_counts (bool): Display cumulative vehicle counts.

        Returns:
            PipelineResult: Detections, tracks, optional traffic update,
                optional annotated frame and processing durations.
        """

        start = perf_counter()

        if self._traffic_finalized:
            raise RuntimeError("Traffic analysis has been finalized. Start a new pipeline session.")

        if not math.isfinite(packet.timestamp):
            raise ValueError("Source timestamp must be finite.")

        if (
            self.last_timestamp is not None
            and packet.timestamp <= self.last_timestamp
        ):
            raise ValueError("Source timestamps must increase strictly.")

        if self.expected_resolution is not None:

            height, width = packet.frame.shape[:2]

            if (width, height) != self.expected_resolution:
                raise ValueError(
                    f"Expected frame resolution {self.expected_resolution}, "
                    f"got {(width, height)}."
                )

        if visualize and self.visualizer is None:
            raise ValueError("Visualization has not been enabled.")

        # Vehicle detection in original image coordinates.
        stage_start = perf_counter()
        detections = self.detector.detect(packet.frame)
        detection_ms = (perf_counter() - stage_start) * 1000.0

        # Tracking uses the source timestamp, not processing time.
        stage_start = perf_counter()
        tracked_detections = self.tracker.update(
            detections,
            packet.timestamp
        )
        self.last_timestamp = packet.timestamp
        tracking_ms = (perf_counter() - stage_start) * 1000.0

        # Store only confirmed vehicle observations.
        stage_start = perf_counter()
        self.trajectory_manager.update(tracked_detections, packet)

        if self.max_idle_seconds is not None:

            self.trajectory_manager.prune_stale(
                packet.timestamp,
                self.max_idle_seconds
            )

        trajectory_ms = (perf_counter() - stage_start) * 1000.0

        # Analyze confirmed observations using their original source time.
        traffic_update = None
        analytics_ms = 0.0

        if self.traffic_analyzer is not None:

            stage_start = perf_counter()

            traffic_update = self.traffic_analyzer.update(
                detections=tracked_detections,
                timestamp_s=packet.timestamp,
                active_track_ids=self.tracker.get_active_track_ids()
            )

            analytics_ms = (perf_counter() - stage_start) * 1000.0

        # Optional visualization is kept out of the tracking logic.
        annotated_frame = None
        visualization_ms = 0.0

        if visualize:

            stage_start = perf_counter()

            analytics_options = {}

            if self.traffic_analyzer is not None:

                analytics_options = {
                    "traffic_analyzer": self.traffic_analyzer,
                    "show_measurement_lines": show_measurement_lines,
                    "show_speed": show_speed,
                    "show_counts": show_counts
                }

            annotated_frame = self.visualizer.draw(
                frame=packet.frame,
                detections=tracked_detections,
                trajectory_manager=self.trajectory_manager,
                show_carriageways=show_carriageways,
                **analytics_options
            )

            visualization_ms = (perf_counter() - stage_start) * 1000.0

        timings_ms = {
            "detection": detection_ms,
            "tracking": tracking_ms,
            "trajectory": trajectory_ms,
            "visualization": visualization_ms,
            "total": (perf_counter() - start) * 1000.0
        }

        # Preserve the original timing schema for tracking-only workflows.
        if self.traffic_analyzer is not None:
            timings_ms["analytics"] = analytics_ms

        return PipelineResult(
            packet=packet,
            detections=detections,
            tracked_detections=tracked_detections,
            annotated_frame=annotated_frame,
            timings_ms=timings_ms,
            traffic_update=traffic_update
        )

    def run(
        self,
        source: Iterable[FramePacket],
        visualize: bool = False,
        show_carriageways: bool = False,
        show_measurement_lines: bool = True,
        show_speed: bool = True,
        show_counts: bool = True
    ) -> Iterator[PipelineResult]:
        """
        Process an iterable source without accumulating frames in memory.

        Args:
            source (Iterable[FramePacket]): Video, camera or other frame
                source. Opening and closing it is the caller's responsibility.
            visualize (bool): Generate annotated frames.
            show_carriageways (bool): Draw carriageway boundaries.
            show_measurement_lines (bool): Draw virtual measurement lines.
            show_speed (bool): Display completed speed estimates.
            show_counts (bool): Display cumulative vehicle counts.

        Yields:
            PipelineResult: Result of each processed frame.

        Note:
            Call finalize_traffic() after the final frame of the session
            to retrieve the remaining finalized statistics windows.
        """

        for packet in source:

            yield self.process(
                packet,
                visualize=visualize,
                show_carriageways=show_carriageways,
                show_measurement_lines=show_measurement_lines,
                show_speed=show_speed,
                show_counts=show_counts
            )

    def get_traffic_counts(self) -> dict:
        """
        Return immediate cumulative vehicle counts.

        Args:
            None.

        Returns:
            dict: Counts by class and carriageway.
        """

        if self.traffic_analyzer is None:
            raise RuntimeError("Traffic analysis has not been enabled.")

        return self.traffic_analyzer.get_counts()

    def get_traffic_statistics(self) -> dict:
        """
        Return the cumulative traffic statistics snapshot.

        Args:
            None.

        Returns:
            dict: Statistics through the current event-time watermark.
                After finalize_traffic(), all passages are included.
        """

        if self.traffic_analyzer is None:
            raise RuntimeError("Traffic analysis has not been enabled.")

        return self.traffic_analyzer.get_statistics()

    def finalize_traffic(self) -> Tuple[dict, ...]:
        """
        Finalize the streaming traffic analysis after the last source frame.

        Args:
            None. Uses the last processed source timestamp.

        Returns:
            tuple: Remaining statistics windows, including a final partial
                window if present. Returns an empty tuple when analysis is
                disabled, no frames were processed or already finalized.

        Note:
            A finalized traffic session cannot process additional frames.
            Create a new pipeline instance for another video or session.
        """

        if self.traffic_analyzer is None or self._traffic_finalized:
            return ()

        windows = (
            self.traffic_analyzer.flush()
            if self.last_timestamp is not None else ()
        )

        self._traffic_finalized = True

        return windows

    def export_trajectories(
        self,
        output_path: Union[str, Path]
    ) -> Path:
        """
        Export the currently retained trajectories.

        Args:
            output_path (str or Path): Destination CSV file.

        Returns:
            Path: Generated CSV file path.
        """

        return self.trajectory_manager.export_csv(output_path)
