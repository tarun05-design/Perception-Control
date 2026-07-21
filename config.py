"""
config.py
---------
Central configuration for the Lane & Object Detection perception system.
All tunable parameters live here so the rest of the codebase never
hardcodes a magic number. Values can be overridden with environment
variables, which makes the same image usable across dev / staging /
production (e.g. in Docker) without code changes.
"""

import os
import torch

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # ---------------------------------------------------------------
    # Flask
    # ---------------------------------------------------------------
    SECRET_KEY = os.environ.get("SECRET_KEY", "dev-secret-change-in-production")
    DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"
    HOST = os.environ.get("HOST", "0.0.0.0")
    PORT = int(os.environ.get("PORT", 5000))

    # ---------------------------------------------------------------
    # Paths
    # ---------------------------------------------------------------
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")
    ALLOWED_VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
    MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500 MB upload cap

    # ---------------------------------------------------------------
    # Device / performance
    # ---------------------------------------------------------------
    # "cuda" if a GPU is available and torch was built with CUDA support,
    # otherwise fall back to CPU automatically. Can be forced via env var.
    DEVICE = os.environ.get(
        "DETECTION_DEVICE",
        "cuda" if torch.cuda.is_available() else "cpu",
    )
    USE_HALF_PRECISION = DEVICE == "cuda"  # FP16 inference only makes sense on GPU

    # Frames are resized before inference to hit the 30+ FPS target.
    # 640px width is the YOLOv8 sweet spot; drop to 480 on weak CPUs.
    PROCESS_WIDTH = int(os.environ.get("PROCESS_WIDTH", 640))

    # Skip N-1 out of every N frames for object detection on very slow
    # hardware (lane detection still runs on every frame since it's cheap).
    # 1 = detect on every frame.
    DETECTION_FRAME_SKIP = int(os.environ.get("DETECTION_FRAME_SKIP", 1))

    JPEG_QUALITY = int(os.environ.get("JPEG_QUALITY", 80))  # webcam MJPEG stream

    # ---------------------------------------------------------------
    # YOLOv8 object detection
    # ---------------------------------------------------------------
    # yolov8n.pt (nano) is the fastest checkpoint and comfortably clears
    # 30 FPS on a modern GPU and is usable in real time on a decent CPU.
    # Swap for yolov8s/m/l.pt for higher accuracy at the cost of speed.
    YOLO_MODEL_PATH = os.environ.get("YOLO_MODEL_PATH", "yolov8n.pt")
    CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", 0.45))
    IOU_THRESHOLD = float(os.environ.get("IOU_THRESHOLD", 0.45))

    # Only these COCO classes are relevant to a driving scene. Filtering
    # them out post-inference keeps the overlay focused and cheap to draw.
    # COCO class ids: 0 person, 1 bicycle, 2 car, 3 motorcycle, 5 bus,
    # 7 truck, 9 traffic light, 11 stop sign,
    # Animals/Obstacles: 15 cat, 16 dog, 17 horse, 18 sheep, 19 cow, 20 elephant, 21 bear, 22 zebra, 23 giraffe
    RELEVANT_CLASS_IDS = [0, 1, 2, 3, 5, 7, 9, 11, 15, 16, 17, 18, 19, 20, 21, 22, 23]

    # ---------------------------------------------------------------
    # Classical CV lane detection
    # ---------------------------------------------------------------
    GAUSSIAN_KERNEL = (5, 5)
    CANNY_LOW_THRESHOLD = 50
    CANNY_HIGH_THRESHOLD = 150
    HOUGH_RHO = 2
    HOUGH_THETA_DEG = 1  # converted to radians in code
    HOUGH_MIN_VOTES = 40
    HOUGH_MIN_LINE_LENGTH = 40
    HOUGH_MAX_LINE_GAP = 120

    # Region of interest as fractions of (width, height); a trapezoid
    # covering the road ahead of the camera. Tuned for a dash-cam-style
    # forward-facing view. Adjust per camera mounting position.
    ROI_VERTICES_RATIO = [
        (0.08, 0.95),
        (0.42, 0.55),
        (0.58, 0.55),
        (0.92, 0.95),
    ]

    # Smooth lane lines across frames (exponential moving average) so the
    # overlay doesn't flicker frame to frame.
    LANE_SMOOTHING_ALPHA = 0.2

    # ---------------------------------------------------------------
    # Webcam
    # ---------------------------------------------------------------
    WEBCAM_INDEX = int(os.environ.get("WEBCAM_INDEX", 0))


config = Config()
