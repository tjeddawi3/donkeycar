"""
LineFollowStrategy -- classical-CV strategy for intermittent greenish-blue
center tape.

Pipeline: crop to a region of interest -> HSV color threshold -> clean up
the mask -> find the tape's contour and its centroid -> steer
proportionally to how far that centroid is from the target pixel, at a
constant throttle. Degrades gracefully when the tape isn't found: holds
the last steering/throttle briefly (dashed-tape gaps), then ramps
throttle down, then stops if it's been missing too long. See
center_line_follower.md for the full pipeline write-up and tuning guide.

This is Stage 1's behavior, unchanged, refactored (Stage 2) out of the
`CenterLineFollower` DonkeyCar Part into a plain strategy class consumed
by the `CVPilot` dispatcher Part (donkeycar/parts/cv_pilot.py), so line
following and lane following (donkeycar/parts/lane_follower.py) can sit
behind one MODE toggle without either strategy needing to know the other
exists. The vision/control building blocks this strategy is built from
(ROI crop, HSV mask, contour centroid, the gap-hold state machine, the PD
steering controller) live in donkeycar/parts/cv_lane_utils.py, shared with
LaneFollowStrategy.
"""

import logging

import cv2
import numpy as np

from donkeycar.parts.cv_lane_utils import (
    LaneMode,
    GapHoldStateMachine,
    PDSteeringController,
    crop_roi_pixels,
    hsv_mask,
    clean_mask,
    find_largest_contour,
    normalized_error,
    build_trapezoid_mask,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunable defaults. Every value here can be overridden by setting the same
# CENTER_LINE_<NAME> constant in myconfig.py -- this strategy reads
# `cfg.CENTER_LINE_<NAME>` if present and falls back to the DEFAULT_<NAME>
# value below otherwise, so it runs out of the box with zero config changes.
# See donkeycar/templates/cfg_cv_control.py for the commented reference
# block and center_line_follower.md for what each one does and how to tune
# it moving from DonkeySim to the real car.
# ---------------------------------------------------------------------------

# Region of interest: a tall horizontal band (not a thin slice), so a dash
# fragment is likely to intersect it even across gaps in the tape.
DEFAULT_ROI_Y_TOP = 130
DEFAULT_ROI_Y_BOTTOM = 230

# HSV threshold for the greenish-blue/teal tape (opencv hue is 0..179).
DEFAULT_COLOR_LOW = (75, 80, 40)
DEFAULT_COLOR_HIGH = (105, 255, 255)

DEFAULT_MORPH_KERNEL = 5
DEFAULT_MIN_AREA_FRACTION = 0.005

DEFAULT_TARGET_PIXEL = None  # None => geometric center of the frame

DEFAULT_STEER_KP = 0.8
DEFAULT_STEER_KD = 0.0
DEFAULT_ERROR_SMOOTHING_ALPHA = 0.5

DEFAULT_THROTTLE = 0.2
DEFAULT_THROTTLE_LOST_MIN = 0.0

DEFAULT_HOLD_TIME_SEC = 0.5
DEFAULT_LOST_TIME_SEC = 2.0

DEFAULT_OVERLAY_IMAGE = True

# Background/foliage rejection: optional trapezoidal ROI mask, shared with
# LaneFollowStrategy (see lane_follower.md §2a). Off by default here to
# preserve this already-validated pipeline's exact existing behavior.
DEFAULT_ROI_TOP_HALF_WIDTH_FRAC = 0.35
DEFAULT_ROI_BOTTOM_HALF_WIDTH_FRAC = 0.5


class LineFollowStrategy:
    """
    Classical-CV line follower for intermittent greenish-blue center tape.
    Implements the CVPilot strategy interface: process(frame) -> (steering,
    throttle, debug_img). See the module docstring above for the pipeline
    summary.
    """

    def __init__(self, cfg):
        # --- Region of interest --- kept pixel-based (not fraction-based
        # like LaneFollowStrategy's ROI) so this already-tuned, working
        # pipeline is untouched by the fraction-vs-pixel decision made for
        # the new lane-following ROI.
        self.roi_y_top = getattr(cfg, 'CENTER_LINE_ROI_Y_TOP', DEFAULT_ROI_Y_TOP)
        self.roi_y_bottom = getattr(cfg, 'CENTER_LINE_ROI_Y_BOTTOM', DEFAULT_ROI_Y_BOTTOM)

        # --- Detection ---
        self.color_low = np.asarray(getattr(cfg, 'CENTER_LINE_COLOR_LOW', DEFAULT_COLOR_LOW))
        self.color_high = np.asarray(getattr(cfg, 'CENTER_LINE_COLOR_HIGH', DEFAULT_COLOR_HIGH))

        # --- Morphology ---
        k = getattr(cfg, 'CENTER_LINE_MORPH_KERNEL', DEFAULT_MORPH_KERNEL)
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

        # --- Contour filtering ---
        self.min_area_fraction = getattr(cfg, 'CENTER_LINE_MIN_AREA_FRACTION', DEFAULT_MIN_AREA_FRACTION)

        # --- Control ---
        self.target_pixel = getattr(cfg, 'CENTER_LINE_TARGET_PIXEL', DEFAULT_TARGET_PIXEL)
        steer_kp = getattr(cfg, 'CENTER_LINE_STEER_KP', DEFAULT_STEER_KP)
        steer_kd = getattr(cfg, 'CENTER_LINE_STEER_KD', DEFAULT_STEER_KD)
        error_smoothing_alpha = getattr(cfg, 'CENTER_LINE_ERROR_SMOOTHING_ALPHA', DEFAULT_ERROR_SMOOTHING_ALPHA)
        self._pd = PDSteeringController(steer_kp, steer_kd, error_smoothing_alpha)

        # --- Throttle ---
        self.throttle_constant = getattr(cfg, 'CENTER_LINE_THROTTLE', DEFAULT_THROTTLE)
        self.throttle_lost_min = getattr(cfg, 'CENTER_LINE_THROTTLE_LOST_MIN', DEFAULT_THROTTLE_LOST_MIN)

        # --- Gap tolerance ---
        hold_time_sec = getattr(cfg, 'CENTER_LINE_HOLD_TIME_SEC', DEFAULT_HOLD_TIME_SEC)
        lost_time_sec = getattr(cfg, 'CENTER_LINE_LOST_TIME_SEC', DEFAULT_LOST_TIME_SEC)
        self._gap = GapHoldStateMachine(hold_time_sec, lost_time_sec, self.throttle_lost_min)

        # --- Background/foliage rejection: optional trapezoidal ROI mask ---
        self.trapezoid_enabled = getattr(cfg, 'CENTER_LINE_TRAPEZOID_ENABLED', False)
        self.roi_top_half_width_frac = getattr(
            cfg, 'CENTER_LINE_ROI_TOP_HALF_WIDTH_FRAC', DEFAULT_ROI_TOP_HALF_WIDTH_FRAC)
        self.roi_bottom_half_width_frac = getattr(
            cfg, 'CENTER_LINE_ROI_BOTTOM_HALF_WIDTH_FRAC', DEFAULT_ROI_BOTTOM_HALF_WIDTH_FRAC)
        self._trapezoid_mask = None  # built lazily -- see _get_trapezoid_mask()

        # --- Debug --- (unprefixed/shared: cv_control.py itself also reads
        # cfg.OVERLAY_IMAGE directly to decide what to show in the web UI)
        self.overlay_image = getattr(cfg, 'OVERLAY_IMAGE', DEFAULT_OVERLAY_IMAGE)

        # --- Lane-select --- kept only for API symmetry with
        # LaneFollowStrategy.set_lane_select(); this strategy has no real
        # lane concept and always targets frame-center (or TARGET_PIXEL)
        # regardless of the value here.
        self.lane_mode = LaneMode.CENTER

        # --- Runtime state ---
        self.steering = 0.0
        self.throttle = 0.0

    def set_lane_mode(self, lane_mode):
        """Kept for API symmetry with LaneFollowStrategy -- this strategy
        ignores the value."""
        self.lane_mode = LaneMode(lane_mode)

    def reset(self):
        """Called by CVPilot on every MODE transition (whether entering or
        leaving this strategy) so stale D-term/gap-hold state never leaks
        across a switch -- see cv_pilot.py."""
        self._gap.reset()
        self._pd.reset_full()

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------
    def _get_target_x(self, width):
        if self.target_pixel is not None:
            return float(self.target_pixel)
        return width / 2.0

    def _get_trapezoid_mask(self, roi_shape, width):
        """Built once and cached -- ROI dimensions are constant at
        runtime, no need to rebuild the polygon every frame."""
        if self._trapezoid_mask is None or self._trapezoid_mask.shape[:2] != roi_shape[:2]:
            top_half_width_px = self.roi_top_half_width_frac * width
            bottom_half_width_px = self.roi_bottom_half_width_frac * width
            self._trapezoid_mask = build_trapezoid_mask(roi_shape, top_half_width_px, bottom_half_width_px)
        return self._trapezoid_mask

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def process(self, cam_img):
        """
        input: cam_img, an RGB numpy array (OAK-D preview stream, RGB not
        BGR -- see hsv_mask() in cv_lane_utils.py).
        output: steering, throttle, and the (possibly annotated) image.
        """
        if cam_img is None:
            return self.steering, self.throttle, cam_img

        width = cam_img.shape[1]
        # Stage 1: crop to the region of interest -- a tall horizontal band
        # near the bottom of the frame, full width.
        roi = crop_roi_pixels(cam_img, self.roi_y_top, self.roi_y_bottom)

        # Stage 2: threshold the ROI in HSV to isolate the teal tape.
        mask = hsv_mask(roi, self.color_low, self.color_high)
        # Optional geometric background rejection (off by default -- see
        # LaneFollowStrategy/lane_follower.md for why/when this helps).
        if self.trapezoid_enabled:
            trapezoid = self._get_trapezoid_mask(mask.shape, width)
            mask = cv2.bitwise_and(mask, trapezoid)
        # Stage 3: clean up small noise / small holes in the mask.
        mask = clean_mask(mask, self.morph_kernel)
        # Stage 4: find the tape's contour and its centroid.
        found = find_largest_contour(mask, self.min_area_fraction)

        cx = cy = None
        if found is not None:
            cx, cy, _confidence = found
            # Stage 5: steer proportionally toward the target pixel.
            target_x = self._get_target_x(width)
            error = normalized_error(cx, target_x, width)
            self.steering = self._pd.steer(error)
            self.throttle = self._gap.on_detection(self.throttle_constant)
        else:
            # Reset the derivative baseline while not tracking, so the D
            # term doesn't spike from comparing against a stale error once
            # the line is reacquired.
            self._pd.reset_derivative()
            self.throttle = self._gap.on_miss(self.throttle_constant)

        cv_img = cam_img
        if self.overlay_image:
            cv_img = self._draw_overlay(cam_img, mask, cx, cy)

        return self.steering, self.throttle, cv_img

    # ------------------------------------------------------------------
    # Debug overlay
    # ------------------------------------------------------------------
    def _draw_overlay(self, cam_img, mask, cx, cy):
        """Composite the mask onto the ROI and burn in state/steering/throttle."""
        img = np.copy(cam_img)

        mask_rgb = np.zeros_like(img[self.roi_y_top:self.roi_y_bottom, :, :])
        mask_rgb[:, :, 1] = mask  # green tint
        img[self.roi_y_top:self.roi_y_bottom, :, :] = cv2.addWeighted(
            img[self.roi_y_top:self.roi_y_bottom, :, :], 0.6, mask_rgb, 0.4, 0)
        cv2.rectangle(img, (0, self.roi_y_top), (img.shape[1] - 1, self.roi_y_bottom - 1), (255, 0, 0), 1)

        if cx is not None:
            cv2.drawMarker(img, (int(cx), int(self.roi_y_top + cy)), (0, 0, 255),
                            markerType=cv2.MARKER_CROSS, markerSize=12, thickness=2)

        display_str = [
            f"STATE:{self._gap.state}",
            f"STEERING:{self.steering:.2f}",
            f"THROTTLE:{self.throttle:.2f}",
        ]
        y = 10
        for s in display_str:
            cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
            y += 10

        return img
