"""
Timestamp-aware Kalman filtering for individual vehicle tracks.

KalmanTrack represents the state of a single vehicle using its bottom-center
image position and velocity in pixels per second. It predicts the vehicle
motion between acquisitions, corrects the state with associated detections
and maintains track confirmation and confidence-weighted class information.

The motion model and covariance updates are inherited from the custom
low-FPS tracker developed in the vehicle tracking notebook.
"""

from collections import defaultdict
from typing import Mapping, Tuple

import numpy as np


def get_bottom_center(bbox: np.ndarray) -> Tuple[float, float]:
    """
    Compute the bottom-center point of a vehicle bounding box.

    Args:
        bbox (np.ndarray): Bounding box in original image coordinates,
            using [x1, y1, x2, y2].

    Returns:
        tuple: Bottom-center position (x, y) in pixels.
    """

    x1, y1, x2, y2 = bbox

    center_x = (x1 + x2) / 2.0
    center_y = y2

    return float(center_x), float(center_y)


class KalmanTrack:
    """
    Kalman filter and lifecycle state for an individual vehicle track.

    The state vector is [x, y, vx, vy], where x and y represent the
    bottom-center position in pixels and vx and vy represent image-space
    velocities in pixels per second.
    """

    def __init__(
        self,
        track_id: int,
        bbox: np.ndarray,
        class_id: int,
        confidence: float,
        timestamp: float,
        config: Mapping[str, float]
    ) -> None:
        """
        Initialize a new vehicle track from its first detection.

        Args:
            track_id (int): Unique identifier within the local tracker.
            bbox (np.ndarray): Initial bounding box in xyxy format.
            class_id (int): Detected vehicle class ID.
            confidence (float): Detection confidence.
            timestamp (float): Source timestamp in seconds.
            config (Mapping): Kalman filter and track lifecycle parameters.
                Required keys: measurement_std, acceleration_std,
                initial_velocity_std and min_hits.
        """

        self.track_id = track_id
        self.config = config

        self.bbox = np.asarray(bbox, dtype=np.float64).copy()

        x, y = get_bottom_center(bbox)

        # State: [x, y, vx, vy].
        self.state = np.array(
            [x, y, 0.0, 0.0],
            dtype=np.float64
        )

        measurement_var = config["measurement_std"] ** 2
        velocity_var = config["initial_velocity_std"] ** 2

        # Initial state covariance.
        self.P = np.diag([
            measurement_var,
            measurement_var,
            velocity_var,
            velocity_var
        ])

        # Measurement matrix: observe position, not velocity.
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ], dtype=np.float64)

        # Measurement noise covariance.
        self.R = np.eye(2) * measurement_var

        self.last_timestamp = timestamp
        self.last_seen = timestamp

        self.hits = 1

        # Confidence-weighted class history.
        self.class_scores = defaultdict(float)
        self.class_scores[int(class_id)] += float(confidence)

    @property
    def class_id(self) -> int:
        """
        Determine the most likely vehicle class across its detection history.

        Args:
            None.

        Returns:
            int: Class ID with the highest accumulated confidence.
        """

        return max(
            self.class_scores,
            key=self.class_scores.get
        )

    @property
    def confirmed(self) -> bool:
        """
        Check whether the track has enough associated observations.

        Returns:
            bool: True if the number of hits reaches min_hits.
        """

        return self.hits >= self.config["min_hits"]

    def predict(self, timestamp: float) -> np.ndarray:
        """
        Predict the vehicle state and covariance at a new timestamp.

        Args:
            timestamp (float): Source timestamp in seconds. Must be
                greater than or equal to the last prediction timestamp.

        Returns:
            np.ndarray: Copy of the predicted state [x, y, vx, vy].
        """

        dt = timestamp - self.last_timestamp

        if dt < 0:
            raise ValueError("Non-monotonic timestamp.")

        # Constant-velocity state transition matrix.
        F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ], dtype=np.float64)

        # Process noise: uncertain acceleration.
        G = np.array([
            [dt**2 / 2, 0],
            [0, dt**2 / 2],
            [dt, 0],
            [0, dt]
        ])

        Q = (
            self.config["acceleration_std"] ** 2
            * G @ G.T
        )

        self.state = F @ self.state
        self.P = F @ self.P @ F.T + Q

        self.last_timestamp = timestamp

        return self.state.copy()

    def update(
        self,
        bbox: np.ndarray,
        class_id: int,
        confidence: float,
        timestamp: float
    ) -> None:
        """
        Correct the predicted state using an associated vehicle detection.

        Args:
            bbox (np.ndarray): Associated detection bounding box in xyxy
                format, in original image coordinates.
            class_id (int): Detected vehicle class ID.
            confidence (float): Detection confidence.
            timestamp (float): Source timestamp corresponding to the
                prediction. Call predict(timestamp) before this method.

        Returns:
            None. Updates the state, covariance, detection history
                and track lifecycle information.
        """

        z = np.array(
            get_bottom_center(bbox),
            dtype=np.float64
        )

        # Innovation and innovation covariance.
        innovation = z - self.H @ self.state
        S = self.H @ self.P @ self.H.T + self.R

        # Kalman gain, computed without explicit matrix inversion.
        K = np.linalg.solve(
            S,
            self.H @ self.P
        ).T

        # State correction.
        self.state = self.state + K @ innovation

        # Joseph-form covariance update.
        I = np.eye(4)
        A = I - K @ self.H

        self.P = (
            A @ self.P @ A.T
            + K @ self.R @ K.T
        )

        self.bbox = np.asarray(
            bbox, dtype=np.float64
        ).copy()

        self.class_scores[int(class_id)] += float(confidence)

        self.last_seen = timestamp
        self.hits += 1

    def predicted_bbox(self) -> np.ndarray:
        """
        Reconstruct a bounding box around the predicted bottom-center point.

        Args:
            None. Uses the current state position and the width and height
                of the last associated detection.

        Returns:
            np.ndarray: Predicted bounding box [x1, y1, x2, y2] in pixels.
        """

        x, y = self.state[:2]

        box_width = self.bbox[2] - self.bbox[0]
        box_height = self.bbox[3] - self.bbox[1]

        return np.array([
            x - box_width / 2,
            y - box_height,
            x + box_width / 2,
            y
        ])
