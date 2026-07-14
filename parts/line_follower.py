"""
Stage 1 mission: classical-CV line following.

Three small DonkeyCar Parts, wired independently in manage.py's
`elif model_type == 'line_follow':` branch, so later missions can replace one
without touching the others:

    cam/image_array -> LineFollower -> line/x_norm, line/found
    line/x_norm     -> PSteeringController -> pilot/angle
    line/found      -> LineFollowThrottle -> pilot/throttle

`LineFollower` is the only part Stage 2 (lane following) needs to replace —
it just needs to keep emitting a `line/x_norm` in [-1, 1] / `line/found` bool
pair. `PSteeringController` and `LineFollowThrottle` are generic over that
contract and are meant to be reused unchanged.
"""
import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class LineFollower:
    """Detect a single line in a bottom ROI band and report its horizontal
    offset from the frame center, normalized to [-1, 1].

    Two detection modes (cfg.LINE_DETECT_MODE):
      - "HSV_COLOR": threshold on hue/saturation/value range (cfg.LINE_HSV_LOWER/
        LINE_HSV_UPPER). Use for colored lines (e.g. yellow tape/paint) where
        the line and floor may have similar brightness, so a grayscale
        threshold can't separate them but color can.
      - "GRAYSCALE": threshold on brightness (cfg.LINE_IS_DARK/LINE_THRESHOLD).
        Use for a plain dark-on-light or light-on-dark line with no reliable
        color to key off.

    Handles dashed lines by holding the last known position for up to
    cfg.LINE_DASH_HOLD_FRAMES consecutive frames with no detection, so a gap
    between dashes doesn't snap steering to straight or (via LineFollowThrottle)
    cut power. Only reports line/found=False once a gap outlasts the hold
    window, i.e. the line is genuinely gone rather than just dashed.
    """

    def __init__(self, cfg):
        self.roi_top = cfg.LINE_FOLLOW_ROI_TOP
        self.roi_bottom = cfg.LINE_FOLLOW_ROI_BOTTOM
        self.detect_mode = cfg.LINE_DETECT_MODE
        self.line_is_dark = cfg.LINE_IS_DARK
        self.threshold = cfg.LINE_THRESHOLD
        self.hsv_lower = np.array(cfg.LINE_HSV_LOWER, dtype=np.uint8)
        self.hsv_upper = np.array(cfg.LINE_HSV_UPPER, dtype=np.uint8)
        self.min_contour_area = cfg.LINE_MIN_CONTOUR_AREA
        self.dash_hold_frames = cfg.LINE_DASH_HOLD_FRAMES

        self.last_x_norm = None
        self.hold_count = 0

    def _mask(self, roi):
        if self.detect_mode == "HSV_COLOR":
            hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)
            return cv2.inRange(hsv, self.hsv_lower, self.hsv_upper)

        if roi.ndim == 3:
            gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
        else:
            gray = roi
        thresh_type = cv2.THRESH_BINARY_INV if self.line_is_dark else cv2.THRESH_BINARY
        _, mask = cv2.threshold(gray, self.threshold, 255, thresh_type)
        return mask

    def _detect(self, img_arr):
        """Single-frame detection, no dash holding. Returns (x_norm, found)."""
        height, width = img_arr.shape[:2]
        y0 = int(height * self.roi_top)
        y1 = int(height * self.roi_bottom)
        roi = img_arr[y0:y1, :]

        mask = self._mask(roi)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return 0.0, False

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < self.min_contour_area:
            return 0.0, False

        moments = cv2.moments(largest)
        if moments['m00'] == 0:
            return 0.0, False

        cx = moments['m10'] / moments['m00']
        roi_center = mask.shape[1] / 2.0
        x_norm = (cx - roi_center) / roi_center
        x_norm = float(np.clip(x_norm, -1.0, 1.0))

        return x_norm, True

    def run(self, img_arr):
        if img_arr is None:
            return 0.0, False

        x_norm, found = self._detect(img_arr)

        if found:
            self.last_x_norm = x_norm
            self.hold_count = 0
            return x_norm, True

        # Not found this frame -- likely a gap between dashes. Hold the last
        # known position for a few frames rather than snapping to straight.
        self.hold_count += 1
        if self.last_x_norm is not None and self.hold_count <= self.dash_hold_frames:
            return self.last_x_norm, True

        return 0.0, False

    def shutdown(self):
        pass


class PSteeringController:
    """Proportional controller: normalized offset -> steering command."""

    def __init__(self, cfg):
        self.kp = cfg.LINE_STEERING_KP

    def run(self, x_norm):
        if x_norm is None:
            return 0.0
        steering = self.kp * x_norm
        return float(np.clip(steering, -1.0, 1.0))

    def shutdown(self):
        pass


class LineFollowThrottle:
    """Constant throttle while the line is being found; cuts to zero after
    too many consecutive misses so the car stops instead of driving blind."""

    def __init__(self, cfg):
        self.throttle = cfg.LINE_FOLLOW_THROTTLE
        self.lost_frames_stop = cfg.LINE_LOST_FRAMES_STOP
        self.miss_count = 0

    def run(self, found):
        if found:
            self.miss_count = 0
        else:
            self.miss_count += 1

        if self.miss_count >= self.lost_frames_stop:
            return 0.0
        return self.throttle

    def shutdown(self):
        pass
