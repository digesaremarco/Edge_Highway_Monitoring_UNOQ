"""
Vehicle trajectory management for the highway monitoring pipeline.

TrajectoryManager stores observed vehicle positions, bounding boxes, class
information, frame IDs and source timestamps by global tracking ID.

The stored trajectories can be used for visualization, virtual line
crossing and CSV export. Full histories are retained by default; optional
history limits and stale-track pruning are available for live deployment.
"""

import csv
import math
from collections import defaultdict
from numbers import Integral
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Union

from .data_types import Detections, FramePacket


# Keep the CSV schema compatible with the vehicle tracking notebook.
TRAJECTORY_COLUMNS = [
    "track_id", "class_id", "class_name",
    "confidence", "frame_id", "timestamp",
    "x", "y", "x1", "y1", "x2", "y2"
]


class TrajectoryManager:
    """
    Store and retrieve observations associated with confirmed vehicle tracks.
    """

    def __init__(
        self,
        class_names: Mapping[int, str],
        max_history: Optional[int] = None
    ) -> None:
        """
        Initialize the trajectory manager.

        Args:
            class_names (Mapping[int, str]): Class ID to vehicle name mapping.
            max_history (Optional[int]): Maximum number of observations
                retained per track. None preserves the complete history.

        """

        if max_history is not None:

            if (
                not isinstance(max_history, Integral)
                or isinstance(max_history, bool)
                or max_history < 1
            ):
                raise ValueError("max_history must be a positive integer or None.")

            max_history = int(max_history)

        self.class_names = dict(class_names)
        self.max_history = max_history

        self.trajectories: Dict[int, List[dict]] = defaultdict(list)

    def update(
        self,
        tracked_detections: Detections,
        frame_packet: FramePacket
    ) -> None:
        """
        Append the current observations to their corresponding trajectories.

        Args:
            tracked_detections (Detections): Observations with globally
                unique tracking IDs, in original frame coordinates.
            frame_packet (FramePacket): Source frame metadata, including
                the original frame ID and acquisition timestamp.

        Returns:
            None. Updates the stored vehicle trajectories.
        """

        if len(tracked_detections) == 0:
            return

        if tracked_detections.tracker_id is None:
            raise ValueError("Trajectory observations require tracking IDs.")

        if len(tracked_detections.tracker_id) != len(tracked_detections):
            raise ValueError("Tracking IDs must match the number of detections.")

        centers = tracked_detections.get_bottom_centers()

        for bbox, center, confidence, class_id, track_id in zip(
            tracked_detections.xyxy,
            centers,
            tracked_detections.confidence,
            tracked_detections.class_id,
            tracked_detections.tracker_id
        ):

            track_id = int(track_id)
            class_id = int(class_id)

            center_x, center_y = center
            x1, y1, x2, y2 = bbox

            observation = {
                "track_id": track_id,
                "class_id": class_id,
                "class_name": self.class_names[class_id],
                "confidence": float(confidence),
                "frame_id": int(frame_packet.frame_id),
                "timestamp": float(frame_packet.timestamp),
                "x": float(center_x),
                "y": float(center_y),
                "x1": float(x1),
                "y1": float(y1),
                "x2": float(x2),
                "y2": float(y2)
            }

            history = self.trajectories[track_id]
            history.append(observation)

            # Optional bounded history for live operation.
            if self.max_history is not None:
                del history[:-self.max_history]

    def get_history(
        self,
        track_id: int,
        max_points: Optional[int] = None
    ) -> List[dict]:
        """
        Retrieve a vehicle trajectory or its most recent observations.

        Args:
            track_id (int): Global tracking ID.
            max_points (Optional[int]): Maximum number of recent
                observations to return. None returns the complete retained
                history; zero returns an empty list.

        Returns:
            list: Copies of the observation dictionaries in chronological
                insertion order. Returns an empty list for unknown IDs.
        """

        history = self.trajectories.get(track_id, [])

        if max_points is not None:

            if (
                not isinstance(max_points, Integral)
                or isinstance(max_points, bool)
                or max_points < 0
            ):
                raise ValueError("max_points must be a non-negative integer.")

            if max_points == 0:
                return []

            history = history[-max_points:]

        return [observation.copy() for observation in history]

    def to_records(self) -> List[dict]:
        """
        Convert all retained trajectories into tabular records.

        Returns:
            list: Copies of observation dictionaries sorted by tracking
                ID and timestamp, compatible with the notebook CSV schema.
        """

        return [
            observation.copy()
            for track_id in sorted(self.trajectories)
            for observation in sorted(
                self.trajectories[track_id],
                key=lambda item: item["timestamp"]
            )
        ]

    def export_csv(self, output_path: Union[str, Path]) -> Path:
        """
        Export the retained trajectory observations to a CSV file.

        Args:
            output_path (str or Path): Destination CSV file path.

        Returns:
            Path: Path to the generated CSV file. A header is written
                even when no observations have been recorded.
        """

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with output_path.open(
            "w", encoding="utf-8", newline=""
        ) as file:

            writer = csv.DictWriter(
                file, fieldnames=TRAJECTORY_COLUMNS
            )

            writer.writeheader()
            writer.writerows(self.to_records())

        return output_path

    def prune_stale(
        self,
        timestamp: float,
        max_idle_seconds: float
    ) -> List[int]:
        """
        Remove trajectories that have not been updated recently.

        Args:
            timestamp (float): Current source timestamp in seconds.
            max_idle_seconds (float): Maximum allowed time since a track's
                last observation. In live use, this should exceed the
                tracker's maximum lost-track duration.

        Returns:
            list: Tracking IDs whose retained trajectories were removed.

        Note:
            Pruning permanently removes retained history. Do not use it
            when complete offline trajectory export is required.
        """

        if not math.isfinite(timestamp):
            raise ValueError("timestamp must be finite.")

        if (
            not math.isfinite(max_idle_seconds)
            or max_idle_seconds <= 0
        ):
            raise ValueError("max_idle_seconds must be positive and finite.")

        stale_ids = [
            track_id
            for track_id, history in self.trajectories.items()
            if history
            and timestamp - history[-1]["timestamp"] > max_idle_seconds
        ]

        for track_id in stale_ids:
            del self.trajectories[track_id]

        return stale_ids

    def clear(self) -> None:
        """
        Remove all retained trajectories.
        """

        self.trajectories.clear()
