"""
Shared data structures for the highway monitoring pipeline.

FramePacket represents a frame together with its source timestamp and frame ID.
Detections stores vehicle bounding boxes, confidence scores, class IDs and
optional tracking IDs using NumPy arrays.

These structures provide a common interface between video acquisition,
vehicle detection, multi-object tracking and traffic analysis.
"""

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

@dataclass(eq=False)
class FramePacket:
    """
    Container for a frame acquired from a video or a live camera.

    Attributes:
        frame (np.ndarray): Original BGR image with shape (H, W, 3).
        timestamp (float): Source timestamp in seconds, not inference time.
        frame_id (int): Sequential identifier of the acquired frame.
    """

    frame: np.ndarray
    timestamp: float
    frame_id: int

@dataclass(eq=False)
class Detections:
    """
    Container for vehicle detections and optional tracking information.

    Attributes:
        xyxy (np.ndarray): Bounding boxes of shape (N, 4), in original
            image coordinates, using [x1, y1, x2, y2].
        confidence (np.ndarray): Detection confidence scores, shape (N,).
        class_id (np.ndarray): Vehicle class IDs, shape (N,).
        tracker_id (Optional[np.ndarray]): Tracking IDs, shape (N,).
            None indicates that tracking IDs have not been assigned.
    """

    xyxy: np.ndarray
    confidence: np.ndarray
    class_id: np.ndarray
    tracker_id: Optional[np.ndarray] = None

    def __post_init__(self):
        """
        Convert input data to NumPy arrays and validate their dimensions.

        Args:
            None. Uses the detection arrays provided to the constructor.

        Returns:
            None. Updates and validates the instance attributes.
        """

        # Convert input data to NumPy arrays
        self.xyxy = np.asarray(self.xyxy, dtype=np.float32)
        self.confidence = np.asarray(self.confidence, dtype=np.float32)
        self.class_id = np.asarray(self.class_id, dtype=np.int32)

        if self.xyxy.shape == (0,):
            self.xyxy = self.xyxy.reshape(0, 4)

        if self.xyxy.ndim != 2 or self.xyxy.shape[1] != 4:
            raise ValueError(f"Invalid shape for xyxy: {self.xyxy.shape}. Expected (N, 4).")

        n = len(self.xyxy)

        if len(self.confidence) != n:
            raise ValueError(f"Length of confidence ({len(self.confidence)}) does not match number of boxes ({n}).")

        if len(self.class_id) != n:
            raise ValueError(f"Length of class_id ({len(self.class_id)}) does not match number of boxes ({n}).")

        if self.tracker_id is not None:
            self.tracker_id = np.asarray(self.tracker_id, dtype=np.int32)
            if len(self.tracker_id) != n:
                raise ValueError(f"Length of tracker_id ({len(self.tracker_id)}) does not match number of boxes ({n}).")

    def __len__(self) -> int:
        """
        Returns the number of detections.

        Returns:
            int: Number of detections (N).
        """
        return len(self.xyxy)

    def __getitem__(self, idx: int) -> 'Detections':
        """
        Returns a new Detections object containing only the detections at the specified indices.

        Args:
            idx (int): Index or slice of detections to retrieve.

        Returns:
            Detections: New Detections object with selected detections.
        """
        return Detections(
            xyxy=self.xyxy[idx],
            confidence=self.confidence[idx],
            class_id=self.class_id[idx],
            tracker_id=self.tracker_id[idx] if self.tracker_id is not None else None
        )

    @classmethod
    def empty(cls, tracked: bool = False) -> "Detections":
        """
        Create an empty detection container.

        Args:
            tracked (bool): Whether to include an empty tracking ID array.

        Returns:
            Detections: Empty container with correctly shaped arrays.
        """
        return cls(
            xyxy=np.empty((0, 4), dtype=np.float32),
            confidence=np.empty(0, dtype=np.float32),
            class_id=np.empty(0, dtype=np.int32),
            tracker_id=(np.empty(0, dtype=np.int64) if tracked else None)
        )

    @classmethod
    def merge(cls, detections: Sequence["Detections"]) -> "Detections":
        """
        Merge multiple detection containers into a single container.

        Args:
            detections (Sequence[Detections]): Containers to merge.
                All containers must either include tracking IDs or omit them.

        Returns:
            Detections: Concatenated detections in their original order.
        """

        if len(detections) == 0:
            return cls.empty()

        tracked = detections[0].tracker_id is not None

        if any((d.tracker_id is not None) != tracked for d in detections):
            raise ValueError("Cannot merge tracked and untracked detections.")

        return cls(
            xyxy=np.concatenate([d.xyxy for d in detections]),
            confidence=np.concatenate([d.confidence for d in detections]),
            class_id=np.concatenate([d.class_id for d in detections]),
            tracker_id=(
                np.concatenate([d.tracker_id for d in detections])
                if tracked else None
            )
        )

    def get_bottom_centers(self) -> np.ndarray:
        """
        Compute the bottom-center point of each bounding box.

        Args:
            None.

        Returns:
            np.ndarray: Bottom-center positions of shape (N, 2),
                expressed in original image coordinates.
        """

        centers_x = (self.xyxy[:, 0] + self.xyxy[:, 2]) / 2.0
        centers_y = self.xyxy[:, 3]

        return np.column_stack((centers_x, centers_y))