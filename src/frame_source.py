"""
Frame acquisition for the highway monitoring pipeline.

VideoSource reads recorded videos with configurable frame stride and uses
the original video timeline. CameraSource continuously acquires frames
and publishes the latest available frame with a monotonic timestamp.

Both sources return FramePacket objects, providing a common interface
for detection, tracking and traffic analysis.
"""

import math
import threading
import time
import warnings
from pathlib import Path
from typing import Iterator, Optional, Union

import cv2

from .data_types import FramePacket

class VideoSource:
    """
    Recorded video source with configurable frame sampling.
    """

    def __init__(self, video_path: Union[str, Path], frame_stride: int = 1):
        """
        Initialize the video source.

        Args:
            video_path: Path to the recorded video.
            frame_stride (int): Process one frame every N source frames.
        """

        if not isinstance(frame_stride, int) or frame_stride < 1:
            raise ValueError("frame_stride must be a positive integer.")

        self.video_path = Path(video_path)
        self.frame_stride = frame_stride

        self.width = None
        self.height = None
        self.fps = None
        self.frame_count = None
        self.duration = None

        self._capture = None

    def open(self) -> "VideoSource":
        """
        Open the video and retrieve its metadata.

        Returns:
            VideoSource: The initialized video source.
        """

        if self._capture is not None:
            return self

        capture = cv2.VideoCapture(self.video_path)
        if not capture.isOpened():
            capture.release()
            raise IOError(f"Failed to open video: {self.video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            capture.release()
            raise ValueError(f"Invalid FPS value: {fps}")

        self.width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = fps

        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.frame_count = frame_count if math.isfinite(frame_count) and frame_count > 0 else None
        self.duration = self.frame_count / self.fps if self.frame_count is not None and self.fps > 0 else None

        self.capture = capture

        return self

    def __iter__(self) -> Iterator[FramePacket]:
        """
        Iterate over the video using its original constant-FPS timeline.

        Args:
            None.

        Yields:
            FramePacket: Original image, timestamp in seconds and source
                frame ID. Skipped frames preserve their original indices.
        """

        self.open()
        frame_id = 0

        try:

            while True:
                success, frame = self.capture.read()
                if not success:
                    break

                if frame_id % self.frame_stride == 0:
                    timestamp = frame_id / self.fps
                    yield FramePacket(frame=frame, timestamp=timestamp, frame_id=frame_id)
                frame_id += 1

        finally:
            self.close()

    def close(self):
        """
        Release the video capture resource.
        """

        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self):
        """
        Context manager entry, opens the video source.
        """

        return self.open()

    def __exit__(self, exc_type, exc_value, traceback):
        """
        Context manager exit, closes the video source.
        """

        self.close()