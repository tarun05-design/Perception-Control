"""
utils/frame_processor.py
--------------------------
Ties the lane-detection and object-detection modules together into a
single per-frame pipeline:

    resize -> lane overlay -> object detection -> merge -> annotate -> FPS

Kept as its own class (rather than inline in app.py) so it can be unit
tested independently and reused identically by both the upload-processing
route and the live-webcam route.
"""

import cv2

from config import config
from lane_detection import LaneDetector
from object_detection import ObjectDetector
from utils.fps_meter import FPSMeter


class FrameProcessor:
    def __init__(self):
        self.lane_detector = LaneDetector()
        self.object_detector = ObjectDetector()
        self.fps_meter = FPSMeter()
        self._frame_count = 0

    def _resize(self, frame):
        h, w = frame.shape[:2]
        target_w = config.PROCESS_WIDTH
        if w == target_w:
            return frame
        scale = target_w / float(w)
        target_h = int(h * scale)
        return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    def process(self, frame, draw_fps: bool = True):
        """Run the full perception pipeline on one BGR frame.

        Returns
        -------
        annotated : np.ndarray
            The frame with lane overlay + bounding boxes + HUD text.
        meta : dict
            {"fps": float, "detections": [...], "lane_info": {...}}
        """
        frame = self._resize(frame)
        self._frame_count += 1

        # --- Object detection (runs or uses cached detections) ----------
        run_detection = (self._frame_count % config.DETECTION_FRAME_SKIP) == 0
        detections = []
        if run_detection:
            detections = self.object_detector.detect(frame)
            self._last_detections = detections
        else:
            detections = getattr(self, "_last_detections", [])

        # Extract bounding boxes of obstacles (vehicles, pedestrians, animals) to mask out from lane detection
        obstacle_boxes = [det["box"] for det in detections]

        # --- Lane detection (with vehicle/obstacle masking) ------------
        lane_overlay, lane_info = self.lane_detector.detect(frame, obstacle_boxes=obstacle_boxes)
        annotated = cv2.addWeighted(frame, 1.0, lane_overlay, 1.0, 0)

        annotated = self.object_detector.draw(annotated, detections)

        # --- HUD: FPS counter + lane status ------------------------------
        fps = self.fps_meter.tick()
        if draw_fps:
            self._draw_hud(annotated, fps, lane_info, len(detections))

        meta = {"fps": fps, "detections": detections, "lane_info": lane_info}
        return annotated, meta

    @staticmethod
    def _draw_hud(frame, fps, lane_info, num_detections):
        h, w = frame.shape[:2]
        text = f"FPS: {fps:.1f}  |  Objects: {num_detections}"
        cv2.rectangle(frame, (0, 0), (min(w, 260), 30), (0, 0, 0), -1)
        cv2.putText(
            frame, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (0, 255, 0), 1, cv2.LINE_AA,
        )
        lane_status = "L:{}  R:{}".format(
            "OK" if lane_info.get("left_detected") else "--",
            "OK" if lane_info.get("right_detected") else "--",
        )
        cv2.putText(
            frame, lane_status, (8, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            (0, 255, 255), 1, cv2.LINE_AA,
        )

    def reset(self):
        self.lane_detector.reset()
        self._frame_count = 0
        self._last_detections = []
