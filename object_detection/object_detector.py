"""
object_detection/object_detector.py
------------------------------------
YOLOv8 (Ultralytics) based object detector for road scenes: cars, trucks,
buses, motorcycles, bicycles, pedestrians, traffic lights, and stop signs.

Design notes for the 30+ FPS target:
  * The model is loaded once (singleton-style usage from app.py) and kept
    resident on the GPU/CPU — never reloaded per-frame or per-request.
  * Inference runs at half precision (FP16) automatically when CUDA is
    available (config.USE_HALF_PRECISION).
  * `stream=True`-style single-frame calls avoid Ultralytics' internal
    video-writing overhead; we only ask for what we need (boxes/conf/cls).
  * Only "relevant" COCO classes are kept post-inference, which keeps the
    downstream drawing/merging cheap.
"""

import cv2
import numpy as np
from ultralytics import YOLO

from config import config

# COCO class names used by the pretrained YOLOv8 checkpoints.
COCO_CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
    9: "traffic light",
    11: "stop sign",
    15: "cat",
    16: "dog",
    17: "horse",
    18: "sheep",
    19: "cow",
    20: "elephant",
    21: "bear",
    22: "zebra",
    23: "giraffe",
}

# Distinct BGR colors per class for a legible overlay.
CLASS_COLORS = {
    0: (0, 215, 255),    # person   - amber
    1: (255, 191, 0),    # bicycle  - blue
    2: (60, 220, 60),    # car      - green
    3: (255, 128, 0),    # motorcycle - deep blue
    5: (200, 80, 220),   # bus      - magenta/purple
    7: (0, 128, 255),    # truck    - orange
    9: (0, 0, 255),      # traffic light - red
    11: (0, 0, 200),     # stop sign - dark red
    15: (255, 0, 255),   # cat - bright magenta/purple (obstacle alert)
    16: (255, 0, 255),   # dog
    17: (255, 0, 255),   # horse
    18: (255, 0, 255),   # sheep
    19: (255, 0, 255),   # cow
    20: (255, 0, 255),   # elephant
    21: (255, 0, 255),   # bear
    22: (255, 0, 255),   # zebra
    23: (255, 0, 255),   # giraffe
}


class ObjectDetector:
    """Thin wrapper around an Ultralytics YOLOv8 model tuned for real-time
    inference on driving footage."""

    def __init__(
        self,
        model_path: str = None,
        device: str = None,
        confidence: float = None,
        iou: float = None,
    ):
        self.model_path = model_path if model_path is not None else config.YOLO_MODEL_PATH
        self.device = device if device is not None else config.DEVICE
        self.confidence = confidence if confidence is not None else config.CONFIDENCE_THRESHOLD
        self.iou = iou if iou is not None else config.IOU_THRESHOLD
        self.relevant_classes = set(config.RELEVANT_CLASS_IDS)

        self.model = YOLO(self.model_path)
        self.model.to(self.device)
        if config.USE_HALF_PRECISION and self.device == "cuda":
            self.model.half()

        # Warm up the model once so the first real frame isn't slowed down
        # by lazy CUDA kernel compilation / graph tracing.
        dummy = np.zeros((config.PROCESS_WIDTH, config.PROCESS_WIDTH, 3), dtype=np.uint8)
        self.model.predict(
            dummy,
            device=self.device,
            verbose=False,
        )

    # ------------------------------------------------------------------
    def detect(self, frame):
        """Run YOLOv8 on a single BGR frame.

        Returns
        -------
        detections : list[dict]
            Each dict has: box (x1,y1,x2,y2), class_id, class_name,
            confidence, color.
        """
        results = self.model.predict(
            frame,
            device=self.device,
            conf=self.confidence,
            iou=self.iou,
            classes=list(self.relevant_classes),
            verbose=False,
        )

        detections = []
        if not results:
            return detections

        boxes = results[0].boxes
        if boxes is None:
            return detections

        h, w = frame.shape[:2]
        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            # Filter out ego-vehicle hood detections (vehicle boxes spanning the bottom region of the frame)
            if cls_id in {2, 5, 7}:
                box_w = x2 - x1
                if (
                    (y2 >= int(h * 0.70) and y1 >= int(h * 0.45) and box_w >= int(w * 0.25))
                    or (y1 >= int(h * 0.50) and box_w >= int(w * 0.25))
                    or (y2 >= int(h * 0.75) and box_w >= int(w * 0.30))
                ):
                    continue

            detections.append(
                {
                    "box": (x1, y1, x2, y2),
                    "class_id": cls_id,
                    "class_name": COCO_CLASS_NAMES.get(cls_id, str(cls_id)),
                    "confidence": conf,
                    "color": CLASS_COLORS.get(cls_id, (255, 255, 255)),
                }
            )
        return detections

    # ------------------------------------------------------------------
    @staticmethod
    def draw(frame, detections):
        """Draw bounding boxes, labels, and confidence scores in-place."""
        for det in detections:
            x1, y1, x2, y2 = det["box"]
            color = det["color"]
            label = f'{det["class_name"]} {det["confidence"] * 100:.0f}%'

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            cv2.rectangle(
                frame,
                (x1, max(0, y1 - text_h - baseline - 4)),
                (x1 + text_w + 4, y1),
                color,
                -1,
            )
            cv2.putText(
                frame,
                label,
                (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        return frame
