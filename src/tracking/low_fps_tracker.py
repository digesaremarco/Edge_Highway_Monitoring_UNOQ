"""
Low-FPS multi-object tracking for the highway monitoring pipeline.

LowFPSTracker maintains individual Kalman tracks and associates vehicle
detections through motion-constrained costs and Hungarian assignment.
It prioritizes confirmed tracks, recovers existing tracks using weak
detections, and manages track creation, confirmation and expiration.

This module preserves the custom tracking algorithm developed in the
vehicle tracking notebook while using the shared Detections container.
"""

from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..data_types import Detections
from .association import compute_association_cost
from .kalman_track import KalmanTrack


class LowFPSTracker:
    """
    Timestamp-aware multi-object tracker for a single traffic region.
    """

    def __init__(self, config: Mapping[str, float]) -> None:
        """
        Initialize the tracker and its local track ID sequence.

        Args:
            config (Mapping): Kalman, association, confidence and track
                lifecycle parameters.

        """

        self.config = dict(config)

        self.tracks: Dict[int, KalmanTrack] = {}
        self.next_track_id = 1

        self.last_timestamp = None

    def associate(
        self,
        track_ids: Iterable[int],
        detection_indices: Iterable[int],
        detections: Detections,
        distance_gate: float
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Associate selected tracks and detections using Hungarian assignment.

        Args:
            track_ids (Iterable[int]): Local IDs of candidate tracks.
            detection_indices (Iterable[int]): Indices of candidate detections
                in the complete detection container.
            detections (Detections): Current-frame vehicle detections.
            distance_gate (float): Maximum normalized distance allowed for
                this matching stage.

        Returns:
            tuple: (matches, unmatched_tracks, unmatched_detections).
                Each match is a (track_id, detection_index) pair.
        """

        track_ids = list(track_ids)
        detection_indices = list(detection_indices)

        if not track_ids or not detection_indices:

            return [], track_ids, detection_indices

        # Large finite cost for invalid associations.
        invalid_cost = 1e6

        cost_matrix = np.full(
            (len(track_ids), len(detection_indices)),
            invalid_cost,
            dtype=np.float64
        )

        for i, track_id in enumerate(track_ids):

            track = self.tracks[track_id]

            for j, detection_idx in enumerate(detection_indices):

                cost = compute_association_cost(
                    track,
                    detections.xyxy[detection_idx],
                    int(detections.class_id[detection_idx]),
                    self.config,
                    distance_gate
                )

                if np.isfinite(cost):
                    cost_matrix[i, j] = cost

        # Optimal linear assignment.
        rows, cols = linear_sum_assignment(cost_matrix)

        matches = []

        matched_tracks = set()
        matched_detections = set()

        for row, col in zip(rows, cols):

            if cost_matrix[row, col] >= invalid_cost:
                continue

            track_id = track_ids[row]
            detection_idx = detection_indices[col]

            matches.append(
                (track_id, detection_idx)
            )

            matched_tracks.add(track_id)
            matched_detections.add(detection_idx)

        unmatched_tracks = [
            tid for tid in track_ids
            if tid not in matched_tracks
        ]

        unmatched_detections = [
            idx for idx in detection_indices
            if idx not in matched_detections
        ]

        return (
            matches,
            unmatched_tracks,
            unmatched_detections
        )

    def update(
        self,
        detections: Detections,
        timestamp: float
    ) -> Detections:
        """
        Predict existing tracks, associate detections and update track states.

        Args:
            detections (Detections): Current-frame vehicle detections in
                original image coordinates, including weak detections.
            timestamp (float): Source timestamp in seconds. Must be strictly
                increasing across calls, including frames without detections.

        Returns:
            Detections: Detections assigned to confirmed tracks, in original
                detection order, with their local tracking IDs. Unconfirmed
                tracks and predictions without observations are not returned.
        """

        if (
            self.last_timestamp is not None
            and timestamp <= self.last_timestamp
        ):
            raise ValueError("Timestamps must be increasing.")

        self.last_timestamp = timestamp

        # Remove expired tracks and predict remaining tracks.
        for track_id in list(self.tracks.keys()):

            track = self.tracks[track_id]

            if (
                timestamp - track.last_seen
                > self.config["max_lost_seconds"] + 1e-9
            ):
                del self.tracks[track_id]

            else:
                track.predict(timestamp)

        # Separate high and low-confidence detections.
        high_indices = np.where(
            detections.confidence
            >= self.config["high_conf_threshold"]
        )[0]

        low_indices = np.where(
            (detections.confidence
             >= self.config["low_conf_threshold"])
            &
            (detections.confidence
             < self.config["high_conf_threshold"])
        )[0]

        # Give confirmed trajectories priority over tentative tracks.
        confirmed_ids = [
            tid for tid, track in self.tracks.items()
            if track.confirmed
        ]
        tentative_ids = [
            tid for tid, track in self.tracks.items()
            if not track.confirmed
        ]

        # Stage 1: match confirmed tracks with high-confidence detections.
        matches_confirmed, unmatched_confirmed, remaining_high = (
            self.associate(
                confirmed_ids,
                high_indices,
                detections,
                self.config["max_normalized_distance"]
            )
        )

        # Stage 2: match tentative tracks with remaining strong detections.
        matches_tentative, unmatched_tentative, unmatched_high = (
            self.associate(
                tentative_ids,
                remaining_high,
                detections,
                self.config["tentative_distance"]
            )
        )

        # Stage 3: recover unmatched confirmed tracks with weak detections.
        matches_low, _, _ = self.associate(
            unmatched_confirmed,
            low_indices,
            detections,
            self.config["low_conf_distance"]
        )

        matches = matches_confirmed + matches_tentative + matches_low

        output_pairs = []

        # Update matched tracks.
        for track_id, detection_idx in matches:

            track = self.tracks[track_id]

            track.update(
                detections.xyxy[detection_idx],
                int(detections.class_id[detection_idx]),
                float(detections.confidence[detection_idx]),
                timestamp
            )

            if track.confirmed:

                output_pairs.append(
                    (detection_idx, track_id)
                )

        # Remove unmatched tentative tracks.
        for track_id in unmatched_tentative:
            del self.tracks[track_id]

        # Initialize new tracks from unmatched strong detections.
        for detection_idx in unmatched_high:

            track_id = self.next_track_id
            self.next_track_id += 1

            track = KalmanTrack(
                track_id=track_id,
                bbox=detections.xyxy[detection_idx],
                class_id=detections.class_id[detection_idx],
                confidence=detections.confidence[detection_idx],
                timestamp=timestamp,
                config=self.config
            )

            self.tracks[track_id] = track

            if track.confirmed:

                output_pairs.append(
                    (detection_idx, track_id)
                )

        # Return confirmed observations in original detection order.
        output_pairs.sort(key=lambda pair: pair[0])

        indices = np.array(
            [idx for idx, _ in output_pairs],
            dtype=np.int64
        )

        track_ids = np.array(
            [tid for _, tid in output_pairs],
            dtype=np.int64
        )

        tracked_detections = detections[indices]
        tracked_detections.tracker_id = track_ids

        return tracked_detections
