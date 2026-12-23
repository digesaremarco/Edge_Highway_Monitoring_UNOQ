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

    def __init__(
        self,
        video_path: Union[str, Path],
        frame_stride: int = 1
    ) -> None:
        """
        Initialize the video source.

        Args:
            video_path: Path to the recorded video.
            frame_stride (int): Process one frame every N source frames.

        Returns:
            None.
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

        capture = cv2.VideoCapture(str(self.video_path))

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open video: {self.video_path}")

        fps = float(capture.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0:
            capture.release()
            raise ValueError("Invalid video frame rate.")

        self.width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.fps = fps

        frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)

        self.frame_count = (
            int(frame_count)
            if math.isfinite(frame_count) and frame_count > 0
            else None
        )

        self.duration = (
            self.frame_count / self.fps
            if self.frame_count is not None else None
        )

        self._capture = capture

        return self

    def __iter__(self) -> Iterator[FramePacket]:
        """
        Iterate over the video using its original constant-FPS timeline.

        Yields:
            FramePacket: Original image, timestamp in seconds and source
                frame ID. Skipped frames preserve their original indices.
        """

        self.open()
        frame_id = 0

        try:

            while True:

                success, frame = self._capture.read()
                if not success:
                    break
                if frame_id % self.frame_stride == 0:
                    yield FramePacket(
                        frame=frame,
                        timestamp=frame_id / self.fps,
                        frame_id=frame_id
                    )
                frame_id += 1

        finally:
            self.close()

    def close(self) -> None:
        """
        Release the video capture resource.
        """

        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> "VideoSource":
        """
        Open the video when entering a context manager.
        """

        return self.open()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """
        Release capture when exiting a context manager.
        """

        self.close()


class CameraSource:
    """
    Live camera source with latest-frame acquisition.

    A background thread continuously reads the camera. Only the most recent
    frame is retained, preventing an application-side queue from accumulating
    when inference is slower than camera acquisition.
    """

    def __init__(
        self,
        device: Union[int, str] = 0,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[float] = None
    ) -> None:
        """
        Initialize the live camera source.

        Args:
            device: Camera index or device path, e.g. /dev/video2.
            width: Requested capture width in pixels.
            height: Requested capture height in pixels.
            fps: Requested camera frame rate.
        """

        if width is not None and width <= 0:
            raise ValueError("width must be positive.")

        if height is not None and height <= 0:
            raise ValueError("height must be positive.")

        if fps is not None and (not math.isfinite(fps) or fps <= 0):
            raise ValueError("fps must be positive and finite.")

        self.device = device
        self.requested_width = width
        self.requested_height = height
        self.requested_fps = fps

        self.width = None
        self.height = None
        self.fps = None

        self._condition = threading.Condition()
        self._stop_event = threading.Event()

        self._thread = None
        self._latest = None
        self._finished = False
        self._error = None

    def open(self) -> "CameraSource":
        """
        Open the camera and start continuous frame acquisition.

        Returns:
            CameraSource: The initialized camera source.
        """

        if self._thread is not None:

            if self._stop_event.is_set():
                raise RuntimeError("The previous camera session is stopping.")

            return self

        capture = cv2.VideoCapture(self.device)

        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Unable to open camera: {self.device}")

        try:

            if self.requested_width is not None:
                capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.requested_width)

            if self.requested_height is not None:
                capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.requested_height)

            if self.requested_fps is not None:
                capture.set(cv2.CAP_PROP_FPS, self.requested_fps)

            # Best-effort backend buffer configuration.
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)

            self.width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            self.height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

            actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
            self.fps = (
                actual_fps
                if math.isfinite(actual_fps) and actual_fps > 0
                else None
            )

            with self._condition:
                self._latest = None
                self._finished = False
                self._error = None

            self._stop_event.clear()

            self._thread = threading.Thread(
                target=self._capture_loop,
                args=(capture,),
                daemon=True
            )

            self._thread.start()

        except BaseException:
            capture.release()
            self._thread = None
            raise

        return self

    def _capture_loop(self, capture) -> None:
        """
        Read camera frames continuously and update the latest frame.

        Args:
            capture: OpenCV VideoCapture instance owned by this thread.

        Returns:
            None. Publishes FramePacket objects through a shared buffer.
        """

        frame_id = 0
        start_time = None

        try:

            while not self._stop_event.is_set():

                success, frame = capture.read()
                acquisition_time = time.monotonic()

                if not success:

                    if self._stop_event.is_set():
                        break

                    raise RuntimeError("Unable to read a camera frame.")

                if start_time is None:
                    start_time = acquisition_time

                packet = FramePacket(
                    frame=frame,
                    timestamp=acquisition_time - start_time,
                    frame_id=frame_id
                )

                with self._condition:

                    if self._stop_event.is_set():
                        break

                    self.height, self.width = frame.shape[:2]
                    self._latest = packet
                    self._condition.notify_all()

                frame_id += 1

        except Exception as error:

            with self._condition:
                self._error = error

        finally:

            try:
                capture.release()
            finally:
                with self._condition:
                    self._finished = True
                    self._condition.notify_all()

    def __iter__(self) -> Iterator[FramePacket]:
        """
        Yield the latest available camera frame without returning duplicates.

        Yields:
            FramePacket: Latest image, relative acquisition timestamp in
                seconds and sequential camera frame ID.
        """

        self.open()
        last_frame_id = -1

        try:

            while True:

                with self._condition:

                    self._condition.wait_for(
                        lambda: (
                            self._stop_event.is_set()
                            or self._finished
                            or (
                                self._latest is not None
                                and self._latest.frame_id > last_frame_id
                            )
                        )
                    )

                    if self._stop_event.is_set():
                        break

                    if (
                        self._latest is not None
                        and self._latest.frame_id > last_frame_id
                    ):
                        packet = self._latest
                        last_frame_id = packet.frame_id

                    elif self._error is not None:
                        raise self._error

                    else:
                        break

                yield packet

        finally:
            self.close()

    def close(self) -> None:
        """
        Stop acquisition and wait for the capture thread to release the camera.
        """

        if self._thread is None:
            return

        self._stop_event.set()

        with self._condition:
            self._condition.notify_all()

        self._thread.join(timeout=2.0)

        if self._thread.is_alive():

            warnings.warn(
                "Camera acquisition is still stopping; "
                "the backend may be blocking on read().",
                RuntimeWarning
            )

        else:
            self._thread = None

    def __enter__(self) -> "CameraSource":
        """
        Start camera acquisition when entering a context manager.

        Returns:
            CameraSource: The opened camera source.
        """

        return self.open()

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        """
        Stop camera acquisition when exiting a context manager.

        Args:
            exc_type: Exception type, if any.
            exc_value: Exception instance, if any.
            traceback: Exception traceback, if any.
        """

        self.close()