"""
OpenCV visualization for the highway monitoring pipeline.

Visualizer draws the configured ROI, carriageway polygons, vehicle bounding
boxes, tracking IDs and recent vehicle trajectories on the original frame.
When traffic analysis is available, it also displays measurement lines,
estimated speeds, configured threshold exceedances and vehicle counts.

The visualization is independent of detection and tracking, allowing it to
be enabled for debugging and disabled during headless live deployment.
"""

from typing import TYPE_CHECKING, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .data_types import Detections
from .roi import ROI
from .trajectory_manager import TrajectoryManager

if TYPE_CHECKING:
    from .analytics.traffic_analyzer import MeasurementZone, TrafficAnalyzer, VehiclePassage


Color = Tuple[int, int, int]

DEFAULT_CLASS_COLORS = {
    2: (0, 255, 0),     # Car
    3: (255, 128, 0),   # Motorcycle
    5: (0, 255, 255),   # Bus
    7: (0, 128, 255)    # Truck
}

CARRIAGEWAY_COLORS = (
    (255, 100, 0),
    (0, 100, 255)
)


ENTRY_LINE_COLOR = (0, 165, 255)
EXIT_LINE_COLOR = (0, 220, 0)
SPEED_COLOR = (0, 220, 0)
SPEED_EXCEEDANCE_COLOR = (0, 80, 255)
SPEED_UNASSESSED_COLOR = (220, 220, 220)


class Visualizer:
    """
    Render vehicle detections and tracking data on original BGR frames.
    """

    def __init__(
        self,
        class_names: Mapping[int, str],
        roi: Optional[ROI] = None,
        polygons: Optional[Sequence[np.ndarray]] = None,
        class_colors: Optional[Mapping[int, Color]] = None,
        color_by_id: bool = True,
        trajectory_max_points: int = 20,
        box_thickness: int = 2,
        trajectory_thickness: int = 2,
        point_radius: int = 3
    ) -> None:
        """
        Initialize the visualizer and drawing configuration.

        Args:
            class_names (Mapping[int, str]): Class ID to display name mapping.
            roi (Optional[ROI]): Region of interest to outline.
            polygons (Optional[Sequence[np.ndarray]]): Carriageway polygons
                in original frame coordinates.
            class_colors (Optional[Mapping[int, Color]]): BGR class colors.
            color_by_id (bool): Use deterministic tracking ID colors.
            trajectory_max_points (int): Maximum recent trajectory points
                displayed per vehicle.
            box_thickness (int): Bounding box thickness in pixels.
            trajectory_thickness (int): Trajectory line thickness in pixels.
            point_radius (int): Bottom-center marker radius in pixels.

        Returns:
            None.
        """

        if trajectory_max_points < 0:
            raise ValueError("trajectory_max_points must be non-negative.")

        if min(box_thickness, trajectory_thickness, point_radius) < 1:
            raise ValueError("Drawing sizes must be positive.")

        self.class_names = dict(class_names)
        self.roi = roi

        self.polygons = []

        if polygons is not None:

            for polygon in polygons:

                polygon = np.asarray(polygon, dtype=np.float64)

                if (
                    polygon.ndim != 2
                    or polygon.shape[1] != 2
                    or len(polygon) < 3
                    or not np.isfinite(polygon).all()
                ):
                    raise ValueError(
                        "Expected finite carriageway polygons of shape (N, 2)."
                    )

                self.polygons.append(
                    np.rint(polygon).astype(np.int32)
                )

        self.class_colors = dict(
            DEFAULT_CLASS_COLORS if class_colors is None else class_colors
        )

        self.color_by_id = color_by_id
        self.trajectory_max_points = trajectory_max_points
        self.box_thickness = box_thickness
        self.trajectory_thickness = trajectory_thickness
        self.point_radius = point_radius

    def get_color(
        self,
        class_id: int,
        track_id: Optional[int] = None
    ) -> Color:
        """
        Select a drawing color for a vehicle.

        Args:
            class_id (int): Detected vehicle class ID.
            track_id (Optional[int]): Global tracking ID, if available.

        Returns:
            tuple: BGR color with three integer components.
        """

        if self.color_by_id and track_id is not None:

            # Same deterministic hue used in the tracking notebook.
            hsv = np.uint8([[
                [int((track_id * 53) % 180), 230, 255]
            ]])

            return tuple(int(value) for value in cv2.cvtColor(
                hsv, cv2.COLOR_HSV2BGR
            )[0, 0])

        return self.class_colors.get(class_id, (255, 255, 255))

    def draw_carriageways(
        self,
        frame: np.ndarray,
        alpha: float = 0.30
    ) -> np.ndarray:
        """
        Overlay the configured road regions on the original frame.

        Args:
            frame (np.ndarray): Original BGR image.
            alpha (float): Polygon fill opacity between 0 and 1.
                Use zero to draw outlines only.

        Returns:
            np.ndarray: Annotated copy of the input frame.
        """

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1.")

        annotated = frame.copy()

        if not self.polygons:
            return annotated

        if alpha > 0.0:

            overlay = frame.copy()

            for region_id, polygon in enumerate(self.polygons):

                color = CARRIAGEWAY_COLORS[
                    region_id % len(CARRIAGEWAY_COLORS)
                ]

                cv2.fillPoly(overlay, [polygon], color)

            annotated = cv2.addWeighted(
                overlay, alpha,
                annotated, 1.0 - alpha,
                0
            )

        for region_id, polygon in enumerate(self.polygons):

            color = CARRIAGEWAY_COLORS[
                region_id % len(CARRIAGEWAY_COLORS)
            ]

            cv2.polylines(
                annotated,
                [polygon],
                isClosed=True,
                color=color,
                thickness=2
            )

        return annotated

    @staticmethod
    def _draw_readable_text(
        frame: np.ndarray,
        text: str,
        position: Tuple[int, int],
        color: Color,
        font_scale: float = 0.45
    ) -> None:
        """
        Draw outlined text within the image bounds.

        Args:
            frame (np.ndarray): BGR image to annotate in place.
            text (str): Text to display.
            position (Tuple[int, int]): Preferred text baseline (x, y).
            color (Color): BGR text color.
            font_scale (float): OpenCV font scale.

        Returns:
            None. Modifies the supplied image.
        """

        height, width = frame.shape[:2]

        (text_width, text_height), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )

        x = max(0, min(int(position[0]), width - text_width - 3))
        y = max(text_height + 2, min(int(position[1]), height - baseline - 3))

        for thickness, text_color in ((3, (0, 0, 0)), (1, color)):

            cv2.putText(
                frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, text_color, thickness, cv2.LINE_AA
            )

    def _draw_measurement_lines(
        self,
        frame: np.ndarray,
        zones: Mapping[str, "MeasurementZone"]
    ) -> None:
        """
        Draw all virtual measurement lines in original image coordinates.

        Args:
            frame (np.ndarray): BGR image to annotate in place.
            zones (Mapping): Measurement zones keyed by carriageway name.

        Returns:
            None. Modifies the supplied image.
        """

        for name, zone in zones.items():

            for line, label, color in (
                (zone.entry, "L1", ENTRY_LINE_COLOR),
                (zone.exit, "L2", EXIT_LINE_COLOR)
            ):

                start = tuple(int(round(value)) for value in line.start)
                end = tuple(int(round(value)) for value in line.end)

                cv2.line(
                    frame, start, end, color, 2, cv2.LINE_AA
                )

                self._draw_readable_text(
                    frame, f"{name} {label}",
                    (start[0] + 3, start[1] - 5), color
                )

    def _draw_speed_label(
        self,
        frame: np.ndarray,
        bbox: np.ndarray,
        passage: "VehiclePassage"
    ) -> None:
        """
        Display the speed result associated with a completed vehicle passage.

        Args:
            frame (np.ndarray): BGR image to annotate in place.
            bbox (np.ndarray): Vehicle bounding box in xyxy format.
            passage (VehiclePassage): Completed downstream passage.

        Returns:
            None. Modifies the supplied image.

        Note:
            The tilde indicates an estimated speed. Colors indicate
            comparison with configured thresholds, not legal violations.
        """

        measurement = passage.measurement

        if not measurement.is_valid:

            label = "Counted | speed N/A"
            color = SPEED_UNASSESSED_COLOR

        else:

            label = f"~{measurement.speed_kmh:.0f} km/h"

            if passage.exceeds_limit is True:
                color = SPEED_EXCEEDANCE_COLOR
            elif passage.exceeds_limit is False:
                color = SPEED_COLOR
            else:
                color = SPEED_UNASSESSED_COLOR

        self._draw_readable_text(
            frame, label,
            (int(bbox[0]), int(bbox[3]) + 13),
            color
        )

    def _draw_vehicle_counts(
        self,
        frame: np.ndarray,
        traffic_analyzer: "TrafficAnalyzer"
    ) -> None:
        """
        Overlay the cumulative count and count by carriageway.

        Args:
            frame (np.ndarray): BGR image to annotate in place.
            traffic_analyzer (TrafficAnalyzer): Current traffic analysis state.

        Returns:
            None. Modifies the supplied image.
        """

        counts = traffic_analyzer.get_counts()

        parts = [f"Count: {counts['total']}"]

        parts.extend(
            f"{name}: {count}"
            for name, count in counts["by_carriageway"].items()
        )

        label = " | ".join(parts)

        height, width = frame.shape[:2]
        font_scale = 0.55

        (text_width, _), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1
        )

        # Keep the counter readable on smaller input frames.
        if text_width > max(1, width - 16):
            font_scale *= max(1, width - 16) / text_width

        cv2.rectangle(
            frame, (0, 0), (width - 1, min(height - 1, 31)),
            (20, 20, 20), -1
        )

        self._draw_readable_text(
            frame, label, (8, 21), (255, 255, 255), font_scale
        )

    def draw(
        self,
        frame: np.ndarray,
        detections: Detections,
        trajectory_manager: Optional[TrajectoryManager] = None,
        show_roi: bool = True,
        show_carriageways: bool = False,
        traffic_analyzer: Optional["TrafficAnalyzer"] = None,
        show_measurement_lines: bool = True,
        show_speed: bool = True,
        show_counts: bool = True
    ) -> np.ndarray:
        """
        Draw vehicle detections, tracking IDs, trajectories and traffic results.

        Args:
            frame (np.ndarray): Original BGR image.
            detections (Detections): Raw or tracked vehicle detections in
                original frame coordinates.
            trajectory_manager (Optional[TrajectoryManager]): Stored
                trajectories. If omitted, no trajectory lines are drawn.
            show_roi (bool): Display the configured ROI boundaries.
            show_carriageways (bool): Display carriageway polygon outlines.
            traffic_analyzer (Optional[TrafficAnalyzer]): Traffic analytics
                state for the current frame. If omitted, no analytics
                overlays are drawn.
            show_measurement_lines (bool): Display entry and exit lines.
            show_speed (bool): Display estimated speed after counting.
            show_counts (bool): Display cumulative vehicle counts.

        Returns:
            np.ndarray: Annotated copy of the original frame.
        """

        if show_carriageways:
            annotated = self.draw_carriageways(frame, alpha=0.0)
        else:
            annotated = frame.copy()

        if show_roi and self.roi is not None:

            self.roi.validate_frame(frame)

            cv2.rectangle(
                annotated,
                (self.roi.x, self.roi.y),
                (self.roi.x2 - 1, self.roi.y2 - 1),
                (255, 255, 255),
                1
            )

        if traffic_analyzer is not None and show_measurement_lines:
            self._draw_measurement_lines(annotated, traffic_analyzer.zones)

        # The measurement lines and counters remain visible on empty frames.
        if len(detections) == 0:

            if traffic_analyzer is not None and show_counts:
                self._draw_vehicle_counts(annotated, traffic_analyzer)

            return annotated

        centers = detections.get_bottom_centers()

        for idx, (bbox, confidence, class_id) in enumerate(zip(
            detections.xyxy,
            detections.confidence,
            detections.class_id
        )):

            class_id = int(class_id)

            track_id = (
                int(detections.tracker_id[idx])
                if detections.tracker_id is not None
                else None
            )

            x1, y1, x2, y2 = bbox.astype(int)

            class_name = self.class_names.get(
                class_id, str(class_id)
            )

            color = self.get_color(class_id, track_id)

            # Draw vehicle bounding box.
            cv2.rectangle(
                annotated,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                color,
                self.box_thickness
            )

            # Draw the vehicle class, confidence and optional tracking ID.
            if track_id is not None:
                label = f"ID {track_id} | {class_name} {confidence:.2f}"
            else:
                label = f"{class_name} {confidence:.2f}"

            cv2.putText(
                annotated,
                label,
                (int(x1), max(int(y1) - 5, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA
            )

            # Draw recent observed positions for confirmed tracks.
            if (
                track_id is not None
                and trajectory_manager is not None
                and self.trajectory_max_points > 0
            ):

                history = trajectory_manager.get_history(
                    track_id,
                    max_points=self.trajectory_max_points
                )

                points = np.array(
                    [(obs["x"], obs["y"]) for obs in history],
                    dtype=np.int32
                )

                if len(points) > 1:

                    cv2.polylines(
                        annotated,
                        [points.reshape(-1, 1, 2)],
                        isClosed=False,
                        color=color,
                        thickness=self.trajectory_thickness,
                        lineType=cv2.LINE_AA
                    )

            # Draw the bottom-center point of the detection.
            center_x, center_y = centers[idx]

            cv2.circle(
                annotated,
                (int(center_x), int(center_y)),
                self.point_radius,
                color,
                -1
            )

            if traffic_analyzer is not None and show_speed and track_id is not None:

                passage = traffic_analyzer.get_passage(track_id)

                if passage is not None:
                    self._draw_speed_label(annotated, bbox, passage)

        if traffic_analyzer is not None and show_counts:
            self._draw_vehicle_counts(annotated, traffic_analyzer)

        return annotated
