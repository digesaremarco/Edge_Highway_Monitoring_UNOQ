"""
YOLO11n vehicle detection for the highway monitoring pipeline.

VehicleDetector loads an FP32 ONNX model using the CPU execution provider,
extracts the configured ROI, preprocesses the image, runs inference and
performs class-aware non-maximum suppression.

The resulting bounding boxes are returned in original frame coordinates
as Detections objects. Low-confidence detections are retained when needed
by the multi-object tracker.
"""

from pathlib import Path
from typing import Optional, Sequence, Union

import cv2
import numpy as np
import onnxruntime as ort

from .data_types import Detections
from .roi import ROI


VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}


class VehicleDetector:
    """
    CPU-based detector for raw YOLO11n COCO ONNX outputs.
    """

    def __init__(
        self,
        model_path: Union[str, Path],
        roi: ROI,
        confidence_threshold: float = 0.10,
        iou_threshold: float = 0.45,
        class_ids: Sequence[int] = (2, 3, 5, 7),
        cpu_threads: int = 4
    ) -> None:
        """
        Initialize the vehicle detector and load the ONNX model.

        Args:
            model_path: Path to the FP32 YOLO11n ONNX model.
            roi (ROI): Region of interest matching the model input size.
            confidence_threshold (float): Minimum detection confidence.
            iou_threshold (float): IoU threshold for class-aware NMS.
            class_ids (Sequence[int]): COCO vehicle classes to retain.
            cpu_threads (int): Number of ONNX Runtime intra-op CPU threads.
        """

        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")

        if not 0.0 <= iou_threshold <= 1.0:
            raise ValueError("iou_threshold must be between 0 and 1.")

        if not isinstance(cpu_threads, int) or cpu_threads < 1:
            raise ValueError("cpu_threads must be a positive integer.")

        class_ids = tuple(class_ids)

        if not class_ids or any(c not in VEHICLE_CLASSES for c in class_ids):
            raise ValueError("class_ids must contain supported COCO vehicle IDs.")

        if len(set(class_ids)) != len(class_ids):
            raise ValueError("class_ids must not contain duplicates.")

        self.model_path = Path(model_path)
        self.roi = roi
        self.confidence_threshold = float(confidence_threshold)
        self.iou_threshold = float(iou_threshold)
        self.class_ids = class_ids
        self.cpu_threads = cpu_threads

        # Initialize the ONNX Runtime session with CPU execution provider.
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = self.cpu_threads
        session_options.inter_op_num_threads = 1

        session_options.graph_optimization_level = (
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        )

        session_options.execution_mode = (
            ort.ExecutionMode.ORT_SEQUENTIAL
        )

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=session_options,
            providers=["CPUExecutionProvider"]
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected a single-input, single-output YOLO model.")

        model_input = inputs[0]
        model_output = outputs[0]

        self.input_name = model_input.name
        self.output_name = model_output.name

        self.input_shape = tuple(model_input.shape)
        self.output_shape = tuple(model_output.shape)

        expected_shape = (
            1, 3, self.roi.height, self.roi.width
        )

        if self.input_shape != expected_shape:
            raise ValueError(
                f"Expected model input {expected_shape}, "
                f"got {self.input_shape}."
            )

        if model_input.type != "tensor(float)":
            raise ValueError("Expected an FP32 model input.")

        if model_output.type != "tensor(float)":
            raise ValueError("Expected an FP32 model output.")

        # Raw YOLO11n COCO output: [batch, xywh + 80 classes, candidates].
        if (
            len(self.output_shape) != 3
            or self.output_shape[0] != 1
            or self.output_shape[1] != 84
        ):
            raise ValueError(
                "Expected a raw YOLO11n COCO output shaped [1, 84, N]. "
                "Models with embedded NMS are not supported."
            )

        self.input_height = self.roi.height
        self.input_width = self.roi.width

    def preprocess(self, roi_image: np.ndarray) -> np.ndarray:
        """
        Convert a cropped BGR image into the YOLO input tensor.

        Args:
            roi_image (np.ndarray): BGR uint8 ROI image of shape (H, W, 3),
                matching the static ONNX input dimensions.

        Returns:
            np.ndarray: Contiguous FP32 RGB tensor of shape (1, 3, H, W),
                normalized to the range [0, 1].
        """

        expected_shape = (
            self.input_height, self.input_width, 3
        )

        if roi_image.shape != expected_shape:
            raise ValueError(
                f"Expected ROI image {expected_shape}, got {roi_image.shape}."
            )

        if roi_image.dtype != np.uint8:
            raise ValueError("Expected an 8-bit BGR image.")

        rgb_image = cv2.cvtColor(
            roi_image, cv2.COLOR_BGR2RGB
        )

        input_tensor = rgb_image.astype(np.float32) / 255.0

        input_tensor = np.transpose(
            input_tensor, (2, 0, 1)
        )

        input_tensor = np.expand_dims(
            input_tensor, axis=0
        )

        return np.ascontiguousarray(input_tensor)

    def run_inference(self, input_tensor: np.ndarray) -> np.ndarray:
        """
        Run the ONNX model on the prepared input tensor.

        Args:
            input_tensor (np.ndarray): FP32 tensor matching input_shape.

        Returns:
            np.ndarray: Raw YOLO11n predictions with shape (1, 84, N).
        """

        if input_tensor.shape != self.input_shape:
            raise ValueError("Input tensor shape does not match the model.")

        if input_tensor.dtype != np.float32:
            raise ValueError("Input tensor must have dtype float32.")

        outputs = self.session.run(
            [self.output_name],
            {self.input_name: input_tensor}
        )

        return outputs[0]

    def postprocess(
        self,
        raw_output: np.ndarray,
        confidence_threshold: Optional[float] = None
    ) -> Detections:
        """
        Filter YOLO predictions, apply NMS and restore original coordinates.

        Args:
            raw_output (np.ndarray): Raw predictions of shape (1, 84, N).
            confidence_threshold (Optional[float]): Override the configured
                minimum confidence for this inference.

        Returns:
            Detections: Vehicle boxes in original frame coordinates,
                confidence scores and COCO class IDs, without tracking IDs.
        """

        threshold = (
            self.confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )

        if not 0.0 <= threshold <= 1.0:
            raise ValueError("confidence_threshold must be between 0 and 1.")

        if raw_output.ndim != 3 or raw_output.shape[:2] != (1, 84):
            raise ValueError("Expected raw YOLO output shaped (1, 84, N).")

        predictions = raw_output[0].T

        # Extract center-based boxes and class confidence scores.
        boxes_xywh = predictions[:, :4]
        class_scores = predictions[:, 4:]

        class_ids = np.argmax(class_scores, axis=1)
        confidences = np.max(class_scores, axis=1)

        # Select the best class before vehicle-class filtering.
        valid_mask = (
            (confidences >= threshold)
            & np.isfinite(confidences)
            & np.isin(class_ids, self.class_ids)
            & np.isfinite(boxes_xywh).all(axis=1)
            & (boxes_xywh[:, 2] > 0)
            & (boxes_xywh[:, 3] > 0)
        )

        boxes_xywh = boxes_xywh[valid_mask]
        class_ids = class_ids[valid_mask]
        confidences = confidences[valid_mask]

        if len(boxes_xywh) == 0:
            return Detections.empty()

        # Convert xywh center coordinates to xyxy.
        boxes_xyxy = np.empty_like(boxes_xywh)

        boxes_xyxy[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] / 2
        boxes_xyxy[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] / 2
        boxes_xyxy[:, 2] = boxes_xywh[:, 0] + boxes_xywh[:, 2] / 2
        boxes_xyxy[:, 3] = boxes_xywh[:, 1] + boxes_xywh[:, 3] / 2

        # Apply NMS independently to each vehicle class.
        keep_indices = []

        for class_id in self.class_ids:

            class_indices = np.where(class_ids == class_id)[0]

            if len(class_indices) == 0:
                continue

            class_boxes = boxes_xyxy[class_indices].copy()

            # OpenCV NMS expects top-left x, y, width and height.
            class_boxes[:, 2] -= class_boxes[:, 0]
            class_boxes[:, 3] -= class_boxes[:, 1]

            indices = cv2.dnn.NMSBoxes(
                class_boxes.tolist(),
                confidences[class_indices].tolist(),
                threshold,
                self.iou_threshold
            )

            indices = np.asarray(indices, dtype=np.int64).reshape(-1)

            keep_indices.extend(class_indices[indices].tolist())

        keep_indices = np.asarray(keep_indices, dtype=np.int64)

        if len(keep_indices) == 0:
            return Detections.empty()

        boxes_xyxy = boxes_xyxy[keep_indices]
        class_ids = class_ids[keep_indices]
        confidences = confidences[keep_indices]

        # Clip boxes and remove degenerate detections.
        boxes_xyxy = self.roi.clip_boxes(boxes_xyxy)

        valid_boxes = (
            (boxes_xyxy[:, 2] > boxes_xyxy[:, 0])
            & (boxes_xyxy[:, 3] > boxes_xyxy[:, 1])
        )

        boxes_xyxy = boxes_xyxy[valid_boxes]
        class_ids = class_ids[valid_boxes]
        confidences = confidences[valid_boxes]

        # Restore bounding boxes to the original image coordinate system.
        boxes_xyxy = self.roi.to_frame_coordinates(boxes_xyxy)

        return Detections(
            xyxy=boxes_xyxy,
            confidence=confidences,
            class_id=class_ids
        )

    def detect(
        self,
        frame: np.ndarray,
        confidence_threshold: Optional[float] = None
    ) -> Detections:
        """
        Execute the complete vehicle detection pipeline.

        Args:
            frame (np.ndarray): Original BGR uint8 image.
            confidence_threshold (Optional[float]): Override the configured
                minimum detection confidence.

        Returns:
            Detections: Postprocessed vehicle detections in original
                frame coordinates.
        """

        roi_image = self.roi.extract(frame)

        input_tensor = self.preprocess(roi_image)

        raw_output = self.run_inference(input_tensor)

        return self.postprocess(
            raw_output,
            confidence_threshold
        )

    def warmup(self, iterations: int = 3) -> None:
        """
        Run a few dummy inferences before processing real frames.

        Args:
            iterations (int): Number of warmup inferences.
        """

        if not isinstance(iterations, int) or iterations < 0:
            raise ValueError("iterations must be a non-negative integer.")

        dummy_input = np.zeros(
            self.input_shape, dtype=np.float32
        )

        for _ in range(iterations):
            self.run_inference(dummy_input)