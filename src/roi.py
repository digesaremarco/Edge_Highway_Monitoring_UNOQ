"""
Region of interest management for the highway monitoring pipeline.

ROI defines a rectangular crop in the original image, extracts the region
without resizing or padding, and converts detection bounding boxes from
ROI coordinates back to the original frame.

The same ROI configuration is shared by vehicle detection, tracking
and visualization.
"""

from dataclasses import dataclass
from numbers import Integral
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class ROI:
    """
    Rectangular region of interest expressed in original image coordinates.

    Attributes:
        x (int): Horizontal coordinate of the top-left corner.
        y (int): Vertical coordinate of the top-left corner.
        width (int): ROI width in pixels.
        height (int): ROI height in pixels.
    """

    x: Integral
    y: Integral
    width: Integral
    height: Integral

    def __post_init__(self):
        """
        Validate the ROI dimensions
        """

        if self.width <= 0:
            raise ValueError(f"ROI width must be positive, got {self.width}")
        if self.height <= 0:
            raise ValueError(f"ROI height must be positive, got {self.height}")

    @property
    def x2(self) -> Integral:
        """
        Horizontal coordinate of the bottom-right corner
        """

        return int(self.x + self.width)

    @property
    def y2(self) -> Integral:
        """
        Vertical coordinate of the bottom-right corner
        """

        return int(self.y + self.height)

    @property
    def bounds(self) -> Tuple[Integral, Integral, Integral, Integral]:
        """
        Returns the ROI bounds as a tuple (x1, y1, x2, y2)
        """

        return (self.x, self.y, self.x2, self.y2)

    @classmethod
    def bottom_centered(
            cls,
            frame_width: int,
            frame_height: int,
            roi_width: int,
            roi_height: int
    ) -> "ROI":
        """
        Create a crop centered horizontally and aligned to the bottom
        of the original image.

        Args:
            frame_width (int): Original image width in pixels.
            frame_height (int): Original image height in pixels.
            roi_width (int): Desired ROI width in pixels.
            roi_height (int): Desired ROI height in pixels.

        Returns:
            ROI: Bottom-centered region of interest.
        """

        if roi_width > frame_width:
            raise ValueError(
                f"ROI width {roi_width} exceeds frame width {frame_width}"
            )
        if roi_height > frame_height:
            raise ValueError(
                f"ROI height {roi_height} exceeds frame height {frame_height}"
            )

        x = (frame_width - roi_width) // 2
        y = frame_height - roi_height

        return cls(x=x, y=y, width=roi_width, height=roi_height)

    def validate_frame(self, frame: np.ndarray) -> None:
        """
        Check that the entire ROI is contained in the input image.

        Args:
            frame (np.ndarray): Original image with shape (H, W) or (H, W, C).

        Returns:
            None. Raises ValueError if the ROI is outside the image.
        """

        if frame.ndim not in (2, 3):
            raise ValueError("Expected a grayscale or multichannel image.")

        frame_height, frame_width = frame.shape[:2]

        if self.x2 > frame_width or self.y2 > frame_height:
            raise ValueError(
                f"ROI {self.bounds} is outside frame "
                f"{frame_width}x{frame_height}."
            )

    def extract(self, frame: np.ndarray) -> np.ndarray:
        """
        Extract the ROI using NumPy slicing, without resizing or padding.

        Args:
            frame (np.ndarray): Original image.

        Returns:
            np.ndarray: ROI image of shape (height, width, ...).
                The result is a view of the original image.
        """

        self.validate_frame(frame)

        return frame[self.y:self.y2, self.x:self.x2]

    def _copy_boxes(self, boxes: np.ndarray) -> np.ndarray:
        """
        Convert bounding boxes to a validated, independent float32 array.

        Args:
            boxes (np.ndarray): Bounding boxes of shape (N, 4).

        Returns:
            np.ndarray: Copy of the bounding boxes with shape (N, 4).
        """

        boxes = np.asarray(boxes, dtype=np.float32)

        if boxes.shape == (0,):
            boxes = boxes.reshape(0, 4)

        if boxes.ndim != 2 or boxes.shape[1] != 4:
            raise ValueError("Bounding boxes must have shape (N, 4).")

        return boxes.copy()

    def clip_boxes(self, boxes: np.ndarray) -> np.ndarray:
        """
        Clip bounding boxes to the ROI boundaries.

        Args:
            boxes (np.ndarray): ROI-relative bounding boxes in xyxy format.

        Returns:
            np.ndarray: Clipped boxes of shape (N, 4), still expressed in
                ROI coordinates. Degenerate boxes are left for the detector
                to filter together with their confidence scores and classes.
        """

        clipped = self._copy_boxes(boxes)

        clipped[:, [0, 2]] = np.clip(
            clipped[:, [0, 2]], 0, self.width
        )

        clipped[:, [1, 3]] = np.clip(
            clipped[:, [1, 3]], 0, self.height
        )

        return clipped

    def to_frame_coordinates(self, boxes: np.ndarray) -> np.ndarray:
        """
        Translate ROI-relative bounding boxes into original frame coordinates.

        Args:
            boxes (np.ndarray): Bounding boxes in ROI coordinates, xyxy format.

        Returns:
            np.ndarray: Bounding boxes in original frame coordinates.
                No resizing or clipping is performed by this method.
        """

        translated = self._copy_boxes(boxes)

        translated[:, [0, 2]] += self.x
        translated[:, [1, 3]] += self.y

        return translated

    def coverage(self, frame: np.ndarray) -> float:
        """
        Compute the percentage of the original image covered by the ROI.

        Args:
            frame (np.ndarray): Original image.

        Returns:
            float: ROI coverage as a percentage between 0 and 100.
        """

        self.validate_frame(frame)

        frame_height, frame_width = frame.shape[:2]

        return 100.0 * self.width * self.height / (
                frame_width * frame_height
        )