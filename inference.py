"""
YOLO-World Inference Wrapper with structured detection metadata.

Returns both annotated frames AND structured detection data (bounding boxes,
class names, confidence scores) for downstream analytics/tracking.
"""

import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

# Default classes to detect — customize this list for your use case
DEFAULT_CLASSES = [
    "person", "face", "car", "bus", "truck", "bicycle", "motorcycle",
    "dog", "cat", "chair", "table", "laptop", "phone", "bottle", "cup",
    "backpack", "book",
]


@dataclass
class Detection:
    """A single detected object.

    In DeepStream, this maps to NvDsObjectMeta.
    """
    bbox: tuple[int, int, int, int]  # (x1, y1, x2, y2)
    class_name: str
    confidence: float
    track_id: int = -1  # assigned by tracker later

    @property
    def center(self) -> tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def area(self) -> int:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


@dataclass
class FrameMeta:
    """Metadata for one processed frame.

    In DeepStream, this maps to NvDsFrameMeta.
    """
    stream_id: int = 0
    frame_number: int = 0
    timestamp: float = 0.0
    detections: list[Detection] = field(default_factory=list)
    inference_time_ms: float = 0.0

    @property
    def object_count(self) -> int:
        return len(self.detections)

    def count_by_class(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for det in self.detections:
            counts[det.class_name] = counts.get(det.class_name, 0) + 1
        return counts


class ObjectDetector:
    """Wrapper for YOLO-World open-vocabulary object detection."""

    def __init__(
        self,
        model_path: str = "yolov8s-worldv2.pt",
        conf_threshold: float = 0.3,
        classes: list[str] | None = None,
    ):
        self.conf_threshold = conf_threshold
        self.classes = classes or DEFAULT_CLASSES

        print(f"[Inference] Loading YOLO-World model: {model_path}...")
        try:
            self.model = YOLO(model_path)
            self.model.set_classes(self.classes)
            print(f"[Inference] Model loaded successfully.")
            print(f"[Inference] Detecting: {', '.join(self.classes)}")
        except Exception as e:
            print(f"[Inference] ERROR: Failed to load model '{model_path}'. {e}")
            raise e

    def set_classes(self, classes: list[str]) -> None:
        self.classes = classes
        self.model.set_classes(classes)
        print(f"[Inference] Updated classes: {', '.join(classes)}")

    def detect(self, frame: np.ndarray, stream_id: int = 0) -> tuple[np.ndarray, FrameMeta]:
        """Run object detection and return annotated frame + structured metadata.

        Args:
            frame: Input BGR image (numpy array).
            stream_id: Which camera stream this frame came from.

        Returns:
            Tuple of (annotated_frame, frame_metadata).
        """
        t0 = time.time()
        results = self.model(frame, conf=self.conf_threshold, verbose=False)
        inference_ms = (time.time() - t0) * 1000

        meta = FrameMeta(
            stream_id=stream_id,
            timestamp=time.time(),
            inference_time_ms=inference_ms,
        )

        annotated_frame = frame
        for result in results:
            annotated_frame = result.plot()

            # Extract structured detections
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
                    cls_idx = int(box.cls[0])
                    conf = float(box.conf[0])
                    class_name = result.names.get(cls_idx, f"class_{cls_idx}")

                    meta.detections.append(Detection(
                        bbox=(int(x1), int(y1), int(x2), int(y2)),
                        class_name=class_name,
                        confidence=conf,
                    ))
            break  # only first result

        return annotated_frame, meta
