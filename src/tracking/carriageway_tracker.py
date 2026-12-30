"""
Carriageway-aware multi-object tracking for the highway monitoring pipeline.

CarriagewayAwareTracker assigns each vehicle detection to a configured
road polygon and maintains an independent LowFPSTracker for each region.
This prevents associations between vehicles on opposite carriageways.

Local tracking IDs are converted into globally unique IDs before the
results are merged into a single Detections container. The tracker also
exposes all retained global IDs, including temporarily lost tracks,
so downstream analytics can safely release permanently retired states.
"""

from numbers import Integral
from typing import Mapping, Optional, Sequence, Set

import cv2
import numpy as np

from ..data_types import Detections
from .kalman_track import get_bottom_center
from .low_fps_tracker import LowFPSTracker


def get_carriageway(
    bbox: np.ndarray,
    polygons: Sequence[np.ndarray]
) -> int:
    """
    Determine the carriageway containing the bottom-center of a detection.

    Args:
        bbox (np.ndarray): Vehicle bounding box in original frame
            coordinates, using xyxy format.
        polygons (Sequence[np.ndarray]): Carriageway polygons expressed
            in original frame coordinates.

    Returns:
        int: Zero-based carriageway index. Returns -1 if the detection
            is outside all regions or belongs to multiple regions.
    """

    point = get_bottom_center(bbox)

    matched_regions = []

    for region_id, polygon in enumerate(polygons):

        inside = cv2.pointPolygonTest(
            polygon,
            point,
            False
        )

        if inside >= 0:
            matched_regions.append(region_id)

    if len(matched_regions) == 1:

        return matched_regions[0]

    # Exclude outside or ambiguously assigned detections.
    return -1


class CarriagewayAwareTracker:
    """
    Independent low-FPS tracking across multiple carriageways.
    """

    def __init__(
        self,
        config: Mapping[str, float],
        polygons: Sequence[np.ndarray],
        directions: Optional[Sequence[int]] = None
    ) -> None:
        """
        Initialize one low-FPS tracker for each carriageway.

        Args:
            config (Mapping): Shared low-FPS tracker configuration.
            polygons (Sequence[np.ndarray]): Road polygons with shape
                (N, 2), expressed in original frame coordinates. Lists of
                vertices loaded from YAML are also accepted.
            directions (Optional[Sequence[int]]): Expected image-space
                vertical travel direction for each polygon.
                -1 = decreasing y, +1 = increasing y, 0 = disabled.

        Returns:
            None.
        """

        if len(polygons) == 0:
            raise ValueError("Provide at least one carriageway polygon.")

        self.polygons = []

        for polygon in polygons:

            polygon = np.asarray(polygon, dtype=np.float32)

            if (
                polygon.ndim != 2
                or polygon.shape[1] != 2
                or len(polygon) < 3
                or not np.isfinite(polygon).all()
            ):
                raise ValueError(
                    "Each carriageway must be a finite polygon "
                    "with at least three vertices."
                )

            if cv2.contourArea(polygon) <= 0:
                raise ValueError("Carriageway polygon must have positive area.")

            self.polygons.append(polygon.copy())

        if directions is None:
            directions = [0] * len(self.polygons)

        if len(directions) != len(self.polygons):
            raise ValueError("Provide one motion direction per carriageway.")

        if any(direction not in (-1, 0, 1) for direction in directions):
            raise ValueError("Each direction must be -1, 0 or +1.")

        self.directions = tuple(int(direction) for direction in directions)

        self.trackers = [
            LowFPSTracker({
                **config,
                "expected_y_direction": direction
            })
            for direction in self.directions
        ]

    def update(
        self,
        detections: Detections,
        timestamp: float
    ) -> Detections:
        """
        Assign detections to carriageways and update their independent trackers.

        Args:
            detections (Detections): Current-frame vehicle detections in
                original image coordinates.
            timestamp (float): Source timestamp in seconds, strictly
                increasing across calls.

        Returns:
            Detections: Confirmed observations from all carriageways with
                globally unique tracking IDs, grouped by carriageway order.
        """

        region_ids = np.array([
            get_carriageway(bbox, self.polygons)
            for bbox in detections.xyxy
        ], dtype=np.int32)

        tracking_results = []

        num_regions = len(self.trackers)

        for region_id, tracker in enumerate(self.trackers):

            # Select detections belonging to this carriageway.
            region_detections = detections[
                region_ids == region_id
            ]

            # Update every tracker, including regions without detections.
            tracked = tracker.update(
                region_detections,
                timestamp
            )

            if len(tracked) == 0:
                continue

            # Generate globally unique tracking IDs.
            tracked.tracker_id = (
                (tracked.tracker_id - 1) * num_regions
                + region_id + 1
            )

            tracking_results.append(tracked)

        if not tracking_results:
            return Detections.empty(tracked=True)

        # Merge confirmed observations from all carriageways.
        return Detections.merge(tracking_results)

    def get_active_track_ids(self) -> Set[int]:
        """
        Return all global tracking IDs still retained by the local trackers.

        Returns:
            Set[int]: Globally unique IDs of confirmed and tentative
                tracks, including temporarily lost tracks.

        Note:
            Call after update(). IDs absent from this set have been
            permanently removed or have not yet been created. The set
            must not be restricted to currently visible detections,
            because temporarily lost tracks may be recovered.
        """

        num_regions = len(self.trackers)

        return {
            (int(local_id) - 1) * num_regions + region_id + 1
            for region_id, tracker in enumerate(self.trackers)
            for local_id in tracker.tracks
        }

    def get_carriageway_index(self, track_id: int) -> int:
        """
        Recover the carriageway index encoded in a global tracking ID.

        Args:
            track_id (int): Positive global tracking ID generated by
                this tracker with its current carriageway configuration.

        Returns:
            int: Zero-based carriageway index. Useful for directional
                counting and speed estimation.

        Note:
            This method decodes the ID; it does not check whether the
            corresponding track is currently active or has ever existed.
        """

        if not isinstance(track_id, Integral) or track_id < 1:
            raise ValueError("track_id must be a positive integer.")

        return (int(track_id) - 1) % len(self.trackers)
