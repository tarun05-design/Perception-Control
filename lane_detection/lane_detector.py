"""
lane_detection/lane_detector.py
--------------------------------
Classical computer-vision lane detection pipeline:

    Grayscale -> Gaussian Blur -> Canny Edge Detection -> ROI Mask
    -> Hough Line Transform -> Slope/Intercept Averaging -> Overlay

A perspective ("bird's-eye") transform helper is also included so the
lane geometry can optionally be analyzed in a top-down view (useful for
curvature / lane-departure estimation in future enhancements).

The whole pipeline is pure NumPy/OpenCV, so it is very cheap (sub-millisecond
per 640px-wide frame on a CPU) and runs comfortably alongside YOLOv8 without
threatening the 30 FPS target.
"""

from collections import deque
import cv2
import numpy as np

from config import config


class LaneDetector:
    """Detects and overlays lane lines on a single video frame."""

    def __init__(self):
        self.gaussian_kernel = config.GAUSSIAN_KERNEL
        self.canny_low = config.CANNY_LOW_THRESHOLD
        self.canny_high = config.CANNY_HIGH_THRESHOLD
        self.hough_rho = config.HOUGH_RHO
        self.hough_theta = np.deg2rad(config.HOUGH_THETA_DEG)
        self.hough_votes = config.HOUGH_MIN_VOTES
        self.hough_min_len = config.HOUGH_MIN_LINE_LENGTH
        self.hough_max_gap = config.HOUGH_MAX_LINE_GAP
        self.roi_ratio = config.ROI_VERTICES_RATIO
        self.alpha = config.LANE_SMOOTHING_ALPHA

        # Rolling state for temporal smoothing (EMA) of the left/right lane
        self._left_avg = None
        self._right_avg = None
        self._left_miss_count = 0
        self._right_miss_count = 0
        # Short history purely for optional diagnostics
        self._history = deque(maxlen=10)

    # ------------------------------------------------------------------
    # Pipeline stages
    # ------------------------------------------------------------------
    def _color_mask(self, frame):
        """Isolate yellow and white pixels in HLS color space to reject dirt,
        grass, shadow, and concrete curb edges."""
        hls = cv2.cvtColor(frame, cv2.COLOR_BGR2HLS)
        # Yellow lane markings: H: 15-35, L: 80-255, S: 80-255
        lower_yellow = np.array([15, 80, 80], dtype=np.uint8)
        upper_yellow = np.array([35, 255, 255], dtype=np.uint8)
        mask_yellow = cv2.inRange(hls, lower_yellow, upper_yellow)

        # White lane markings: L >= 130 (more permissive for asphalt/daylight)
        lower_white = np.array([0, 130, 0], dtype=np.uint8)
        upper_white = np.array([255, 255, 255], dtype=np.uint8)
        mask_white = cv2.inRange(hls, lower_white, upper_white)

        return cv2.bitwise_or(mask_yellow, mask_white)

    def _grayscale_blur(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.GaussianBlur(gray, self.gaussian_kernel, 0)

    def _canny(self, blurred):
        return cv2.Canny(blurred, self.canny_low, self.canny_high)

    def _region_of_interest(self, edges, obstacle_boxes=None):
        h, w = edges.shape[:2]
        vertices = np.array(
            [[(int(x * w), int(y * h)) for (x, y) in self.roi_ratio]],
            dtype=np.int32,
        )
        mask = np.zeros_like(edges)
        cv2.fillPoly(mask, vertices, 255)

        # Mask out bounding boxes of detected external vehicles/obstacles
        if obstacle_boxes:
            for x1, y1, x2, y2 in obstacle_boxes:
                box_w = x2 - x1
                # Ignore ego-vehicle bonnet detections
                if y2 > int(h * 0.80) and box_w > int(w * 0.35):
                    continue

                margin = 5
                bx1, by1 = max(0, x1 - margin), max(0, y1 - margin)
                bx2, by2 = min(w, x2 + margin), min(int(h * 0.80), y2 + margin)
                if by2 > by1 and bx2 > bx1:
                    mask[by1:by2, bx1:bx2] = 0

        return cv2.bitwise_and(edges, mask), vertices

    def _hough_lines(self, masked_edges):
        return cv2.HoughLinesP(
            masked_edges,
            self.hough_rho,
            self.hough_theta,
            self.hough_votes,
            minLineLength=self.hough_min_len,
            maxLineGap=self.hough_max_gap,
        )

    @staticmethod
    def _make_line_points(y1, y2, slope, intercept):
        if slope == 0:
            slope = 1e-6
        x1 = int((y1 - intercept) / slope)
        x2 = int((y2 - intercept) / slope)
        return x1, y1, x2, y2

    @staticmethod
    def _filter_outliers(fits):
        if not fits or len(fits) < 3:
            return fits
        fits_arr = np.array(fits)
        slopes = fits_arr[:, 0]
        med = np.median(slopes)
        std = np.std(slopes)
        if std == 0:
            return fits
        valid_idx = np.abs(slopes - med) <= 1.5 * std
        filtered = fits_arr[valid_idx]
        return filtered.tolist() if len(filtered) > 0 else fits

    def _average_slope_intercept(self, lines, frame_shape):
        """Separate Hough segments into left/right lanes using strict bottom-X intercept
        validation to prevent cross-over 'X' lines."""
        h, w = frame_shape[:2]
        left_fits, right_fits = [], []
        y1 = int(h * 0.95)
        y2 = int(h * 0.55)

        if lines is not None:
            pts = lines.reshape(-1, 4)
            for lx1, ly1, lx2, ly2 in pts:
                if lx2 == lx1:
                    continue  # vertical line
                slope = (ly2 - ly1) / (lx2 - lx1)
                intercept = ly1 - slope * lx1

                # Ignore near-horizontal noise, allow steep vertical slopes up to 10.0
                if abs(slope) < 0.3 or abs(slope) > 10.0:
                    continue

                # Calculate bottom x-intercept at y1 (bottom of road ROI)
                x_bottom = (y1 - intercept) / slope

                # Strict Left Lane Validation: slope MUST be negative AND bottom intercept MUST be on left half of vehicle
                if slope < -0.3 and x_bottom < w * 0.50:
                    left_fits.append((slope, intercept))
                # Strict Right Lane Validation: slope MUST be positive AND bottom intercept MUST be on right half of vehicle
                elif slope > 0.3 and x_bottom > w * 0.50:
                    right_fits.append((slope, intercept))

        left_fits = self._filter_outliers(left_fits)
        right_fits = self._filter_outliers(right_fits)

        left_line = self._smooth("_left_avg", "_left_miss_count", left_fits, y1, y2)
        right_line = self._smooth("_right_avg", "_right_miss_count", right_fits, y1, y2)
        return left_line, right_line

    def _smooth(self, attr_name, miss_attr, fits, y1, y2):
        current = getattr(self, attr_name)
        misses = getattr(self, miss_attr)

        if fits:
            setattr(self, miss_attr, 0)
            slope, intercept = np.mean(fits, axis=0)
            if current is None:
                current = (slope, intercept)
            else:
                prev_slope, prev_intercept = current
                slope = self.alpha * slope + (1 - self.alpha) * prev_slope
                intercept = self.alpha * intercept + (1 - self.alpha) * prev_intercept
                current = (slope, intercept)
            setattr(self, attr_name, current)
        else:
            misses += 1
            setattr(self, miss_attr, misses)
            if misses > 5:
                setattr(self, attr_name, None)
                return None
            if current is None:
                return None

        slope, intercept = current
        return self._make_line_points(y1, y2, slope, intercept)

    # ------------------------------------------------------------------
    # Perspective transform (bird's-eye view) — for future curvature work
    # ------------------------------------------------------------------
    def perspective_transform(self, frame):
        h, w = frame.shape[:2]
        src = np.float32(
            [(int(x * w), int(y * h)) for (x, y) in self.roi_ratio]
        )
        dst = np.float32([[0, h], [0, 0], [w, 0], [w, h]])
        matrix = cv2.getPerspectiveTransform(src, dst)
        warped = cv2.warpPerspective(frame, matrix, (w, h))
        return warped, matrix

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect(self, frame, obstacle_boxes=None):
        """Run the full lane-detection pipeline on a BGR frame."""
        h, w = frame.shape[:2]
        color_mask = self._color_mask(frame)
        blurred = self._grayscale_blur(frame)
        canny_edges = self._canny(blurred)
        # Require edge pixels to match white or yellow lane color threshold
        edges = cv2.bitwise_and(canny_edges, color_mask)
        masked_edges, roi_vertices = self._region_of_interest(edges, obstacle_boxes=obstacle_boxes)
        lines = self._hough_lines(masked_edges)
        left_line, right_line = self._average_slope_intercept(lines, frame.shape)

        overlay = np.zeros_like(frame)
        lane_fill = np.zeros_like(frame)

        if left_line is not None:
            cv2.line(overlay, left_line[:2], left_line[2:], (0, 255, 255), 8)
        if right_line is not None:
            cv2.line(overlay, right_line[:2], right_line[2:], (0, 255, 255), 8)

        # Fill the drivable lane area only when BOTH lines exist and form valid geometry (right_bottom > left_bottom + min_width)
        if (
            left_line is not None
            and right_line is not None
            and right_line[0] > left_line[0] + int(w * 0.15)
        ):
            poly = np.array(
                [[left_line[:2], left_line[2:], right_line[2:], right_line[:2]]],
                dtype=np.int32,
            )
            cv2.fillPoly(lane_fill, poly, (0, 100, 0))
            overlay = cv2.addWeighted(overlay, 1.0, lane_fill, 0.3, 0)

        info = {
            "left_detected": left_line is not None,
            "right_detected": right_line is not None,
            "roi_vertices": roi_vertices,
        }
        return overlay, info

    def reset(self):
        """Clear temporal smoothing state, e.g. between separate video files."""
        self._left_avg = None
        self._right_avg = None
        self._left_miss_count = 0
        self._right_miss_count = 0
