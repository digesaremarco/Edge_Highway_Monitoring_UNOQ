"""
Detection-to-track association for the highway monitoring pipeline.

This module evaluates the compatibility of vehicle detections with predicted
Kalman tracks using normalized distance, bounding-box IoU, class consistency
and motion constraints.

Invalid associations receive an infinite cost. The low-FPS tracker uses the
remaining costs to construct the assignment matrix for Hungarian matching.
"""

from typing import Mapping

import numpy as np

from .kalman_track import KalmanTrack, get_bottom_center


def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
    """
    Compute the Intersection over Union of two bounding boxes.

    Args:
        box1 (np.ndarray): First valid bounding box in xyxy format.
        box2 (np.ndarray): Second valid bounding box in xyxy format.

    Returns:
        float: IoU value between 0 and 1.
    """

    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = (
        max(0.0, x2 - x1)
        * max(0.0, y2 - y1)
    )

    area1 = (
        (box1[2] - box1[0])
        * (box1[3] - box1[1])
    )

    area2 = (
        (box2[2] - box2[0])
        * (box2[3] - box2[1])
    )

    union = area1 + area2 - intersection

    return intersection / max(union, 1e-6)


def compute_association_cost(
    track: KalmanTrack,
    bbox: np.ndarray,
    class_id: int,
    config: Mapping[str, float],
    distance_gate: float
) -> float:
    """
    Evaluate the association cost between a predicted track and a detection.

    Args:
        track (KalmanTrack): Track predicted to the current frame timestamp.
        bbox (np.ndarray): Detection bounding box in xyxy format and original
            image coordinates.
        class_id (int): Detected vehicle class ID.
        config (Mapping): Association weights, motion gating thresholds and
            optional expected_y_direction for the carriageway.
        distance_gate (float): Maximum normalized distance allowed for
            the current association stage.

    Returns:
        float: Association cost, where smaller values indicate better
            compatibility. Returns np.inf when any gating condition fails.
    """

    predicted_bbox = track.predicted_bbox()
    predicted_position = track.state[:2]

    detected_position = np.asarray(
        get_bottom_center(bbox), dtype=np.float64
    )

    last_position = np.asarray(
        get_bottom_center(track.bbox), dtype=np.float64
    )

    innovation = detected_position - predicted_position
    displacement = detected_position - last_position

    diagonal_pred = np.linalg.norm(
        predicted_bbox[2:] - predicted_bbox[:2]
    )
    diagonal_det = np.linalg.norm(bbox[2:] - bbox[:2])

    scale = max(12.0, (diagonal_pred + diagonal_det) / 2.0)
    normalized_distance = np.linalg.norm(innovation) / scale

    # Reject spatially incompatible associations.
    if normalized_distance > distance_gate:
        return np.inf

    # Carriageway direction: image y increases downwards.
    # Allow small reverse displacements caused by detector jitter.
    expected_y = config.get("expected_y_direction", 0)

    box_height = max(
        track.bbox[3] - track.bbox[1],
        bbox[3] - bbox[1]
    )

    reverse_tolerance = max(
        config["reverse_tolerance_px"],
        config["reverse_tolerance_fraction"] * box_height
    )

    if expected_y != 0:
        if expected_y * displacement[1] < -reverse_tolerance:
            return np.inf

    # Mahalanobis gating based on predicted uncertainty.
    # P is the covariance after prediction and R is measurement noise.
    S = track.H @ track.P @ track.H.T + track.R

    mahalanobis_squared = float(
        innovation @ np.linalg.solve(S, innovation)
    )

    if mahalanobis_squared > config["mahalanobis_gate"]:
        return np.inf

    # Direction and lateral consistency for established tracks.
    # Use the velocity estimate and elapsed time since the last match.
    direction_penalty = 0.0

    if track.confirmed:

        dt = track.last_timestamp - track.last_seen
        expected_motion = track.state[2:] * dt

        expected_norm = np.linalg.norm(expected_motion)
        observed_norm = np.linalg.norm(displacement)

        if expected_norm >= config["min_motion_px"]:

            direction = expected_motion / expected_norm

            # Lateral residual relative to the predicted motion axis.
            lateral = abs(
                direction[0] * innovation[1]
                - direction[1] * innovation[0]
            )

            if lateral / scale > config["max_lateral_normalized"]:
                return np.inf

            if observed_norm >= config["min_motion_px"]:

                cosine = float(np.clip(
                    np.dot(direction, displacement / observed_norm),
                    -1.0, 1.0
                ))

                if cosine < config["min_direction_cosine"]:
                    return np.inf

                direction_penalty = (
                    config["direction_weight"] * (1.0 - cosine) / 2.0
                )

    iou = compute_iou(predicted_bbox, bbox)

    class_penalty = (
        config["class_penalty"]
        if track.class_id != class_id
        else 0.0
    )

    return (
        config["distance_weight"] * normalized_distance
        + config["iou_weight"] * (1.0 - iou)
        + class_penalty
        + direction_penalty
    )
