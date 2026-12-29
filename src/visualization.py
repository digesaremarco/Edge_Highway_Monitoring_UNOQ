"""
OpenCV visualization for the highway monitoring pipeline.

Visualizer draws the configured ROI, carriageway polygons, vehicle bounding
boxes, tracking IDs and recent vehicle trajectories on the original frame.

The visualization is independent of detection and tracking, allowing it to
be enabled for debugging and disabled during headless live deployment.
"""

from typing import Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

from .data_types import Detections
from .roi import ROI
from .trajectory_manager import TrajectoryManager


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

    def draw(
        self,
        frame: np.ndarray,
        detections: Detections,
        trajectory_manager: Optional[TrajectoryManager] = None,
        show_roi: bool = True,
        show_carriageways: bool = False
    ) -> np.ndarray:
        """
        Draw vehicle detections, tracking IDs and recent trajectories.

        Args:
            frame (np.ndarray): Original BGR image.
            detections (Detections): Raw or tracked vehicle detections in
                original frame coordinates.
            trajectory_manager (Optional[TrajectoryManager]): Stored
                trajectories. If omitted, no trajectory lines are drawn.
            show_roi (bool): Display the configured ROI boundaries.
            show_carriageways (bool): Display carriageway polygon outlines.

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

        if len(detections) == 0:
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

        return annotated
