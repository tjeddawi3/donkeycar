"""
Shared classical-CV building blocks used by both CV driving strategies:
LineFollowStrategy (donkeycar/parts/center_line_follower.py) and
LaneFollowStrategy (donkeycar/parts/lane_follower.py). Everything here is a
plain function or a small stateful class that only takes plain values
(numpy arrays, floats, ints) -- nothing here touches `cfg` or the Vehicle,
so it's easy to unit test and easy to reuse from either strategy.
"""

import time
from enum import Enum

import cv2
import numpy as np

from donkeycar.utils import clamp


class LaneMode(str, Enum):
    """
    Which lane a lane-following strategy should track (LEFT/RIGHT), plus a
    CENTER value kept for backwards-compatible API symmetry with
    LineFollowStrategy (which has no real lane concept -- it always
    targets frame-center regardless of this value).
    """
    LEFT = "left"
    CENTER = "center"
    RIGHT = "right"


# ---------------------------------------------------------------------------
# Region of interest (ROI)
# ---------------------------------------------------------------------------

def crop_roi_pixels(frame_rgb, y_top, y_bottom):
    """Crop to a horizontal band by absolute pixel rows, full width."""
    return frame_rgb[y_top:y_bottom, :, :]


def crop_roi_fraction(frame_rgb, y_top_frac, y_bottom_frac):
    """
    Crop to a horizontal band specified as fractions of frame height (e.g.
    0.55 -> 0.90), full width. Fractions are resolution-independent, so the
    same config works whether the frame is DonkeySim's size or the OAK-D's
    426x240. Returns (roi, y_top_px) -- callers need y_top_px to map
    ROI-local y back to full-frame y (e.g. for overlay drawing), the same
    way LineFollowStrategy already tracks self.roi_y_top.
    """
    height = frame_rgb.shape[0]
    y_top_px = int(round(y_top_frac * height))
    y_bottom_px = int(round(y_bottom_frac * height))
    return crop_roi_pixels(frame_rgb, y_top_px, y_bottom_px), y_top_px


# ---------------------------------------------------------------------------
# Masking
# ---------------------------------------------------------------------------

def hsv_mask(roi_rgb, low, high):
    """
    HSV color threshold. cam_img (and therefore the ROI cropped from it) is
    RGB, not BGR -- OAK-D's driver is configured for RGB output, so this
    must be COLOR_RGB2HSV, not the more commonly-seen COLOR_BGR2HSV.
    """
    hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
    return cv2.inRange(hsv, np.asarray(low), np.asarray(high))


def clean_mask(mask, kernel):
    """
    OPEN (erode-then-dilate) removes small noise specks; CLOSE
    (dilate-then-erode) fills small holes, e.g. a glare streak. Order
    matters: OPEN first, so a stray noise speck can't fuse to the real blob
    before it gets a chance to be removed.
    """
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


# ---------------------------------------------------------------------------
# Contours
# ---------------------------------------------------------------------------

def find_contours_above_area(mask, min_area_fraction):
    """
    All contours whose area is at least min_area_fraction of the mask's
    area, as (cx, cy, area_fraction, contour) tuples sorted by cx
    ascending. Keeping the raw contour lets callers apply shape filtering
    (contour_shape_ok) on top when they need it (lane-following's
    foliage/glare rejection); line-following's divider detection ignores
    the contour and just wants the position + confidence.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = mask.shape[0] * mask.shape[1]
    min_area_px = min_area_fraction * roi_area

    candidates = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area_px:
            continue
        M = cv2.moments(c)
        if M['m00'] == 0:
            continue
        cx = M['m10'] / M['m00']
        cy = M['m01'] / M['m00']
        candidates.append((cx, cy, area / roi_area, c))

    candidates.sort(key=lambda item: item[0])
    return candidates


def normalized_error(measured_x, target_x, width):
    """
    Steering error normalized to roughly [-1, 1] by half the frame width
    (so Kp doesn't need retuning if resolution changes), clamped to that
    range. Positive = measured_x is to the right of target_x.

    Shared by both strategies even though what "measured" and "target"
    mean is flipped between them: line-following steers a *detected*
    centroid (measured_x) toward a *fixed* target_x (frame-center or
    configured pixel) -- normalized_error(cx, target_x, width). Lane-
    following steers the vehicle's *fixed* centerline (width/2.0) toward
    a *computed* lane-center -- the lane-center is the "detected feature"
    here, so IT plays the measured_x role, and frame-center plays the
    target_x role: normalized_error(lane_center, width/2.0, width). Using
    the same function both ways keeps the sign convention consistent by
    construction instead of two hand-written formulas that could drift
    out of sync -- but the caller must still get the argument ORDER right
    per strategy; swapping it silently inverts every steering command.
    """
    return clamp((measured_x - target_x) / (width / 2.0), -1.0, 1.0)


def find_largest_contour(mask, min_area_fraction):
    """
    The single largest surviving contour, as (cx, cy, confidence) -- or
    None if nothing passed the area filter. Matches the original
    CenterLineFollower._find_line contract exactly: used where there's
    normally only one real blob (the center divider tape).
    """
    candidates = find_contours_above_area(mask, min_area_fraction)
    if not candidates:
        return None
    cx, cy, area_fraction, _contour = max(candidates, key=lambda item: item[2])
    return cx, cy, area_fraction


def contour_shape_ok(contour, min_aspect_ratio, min_solidity):
    """
    Rejects contours that aren't tape-shaped -- the main defense against a
    leafy background blob that happens to pass the color/area filters.
    Tape (viewed at a shallow forward angle) is elongated and smooth; a
    foliage clump is typically compact and full of small gaps between
    individual leaves.
      - aspect ratio: long side / short side of the minimum-area bounding
        rectangle must be at least min_aspect_ratio.
      - solidity: contour area / convex-hull area must be at least
        min_solidity (foliage clusters have low solidity; a tape stripe is
        close to fully convex).
    """
    (_center, (w, h), _angle) = cv2.minAreaRect(contour)
    if w == 0 or h == 0:
        return False
    long_side, short_side = max(w, h), min(w, h)
    if long_side / short_side < min_aspect_ratio:
        return False

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area == 0:
        return False
    solidity = cv2.contourArea(contour) / hull_area
    if solidity < min_solidity:
        return False

    return True


def build_trapezoid_mask(roi_shape, top_half_width_px, bottom_half_width_px):
    """
    A binary mask (uint8, same H/W as the ROI) that is 255 inside a
    trapezoid -- narrow at the top row (far from the car), wide at the
    bottom row (near the car) -- and 0 outside. ANDing a color mask with
    this before morphological cleanup zeroes out background sitting
    outside the expected track cone (background clutter to the sides of
    the track at a given row), which a plain rectangular ROI alone cannot
    exclude. Cheap to compute once (ROI dimensions are constant at
    runtime) and reuse every frame -- callers should build it once in
    __init__, not every call.
    """
    height, width = roi_shape[0], roi_shape[1]
    center_x = width / 2.0
    points = np.array([
        (center_x - top_half_width_px, 0),
        (center_x + top_half_width_px, 0),
        (center_x + bottom_half_width_px, height - 1),
        (center_x - bottom_half_width_px, height - 1),
    ], dtype=np.int32)
    mask = np.zeros((height, width), dtype=np.uint8)
    cv2.fillPoly(mask, [points], 255)
    return mask


def is_plausible(candidate_x, last_x, max_jump_px):
    """
    Frame-to-frame continuity gate: is candidate_x within max_jump_px of
    the last confidently-accepted position for this same feature? A stray
    background blob that passes color/area/shape filters will still
    typically land far from where the real feature was last seen. If
    there's no prior reading yet (last_x is None -- startup, or several
    consecutive missed frames), accept unconditionally; there's nothing to
    compare against.
    """
    if last_x is None:
        return True
    return abs(candidate_x - last_x) <= max_jump_px


# ---------------------------------------------------------------------------
# Reusable stateful control helpers
# ---------------------------------------------------------------------------

class GapHoldStateMachine:
    """
    Extracted from CenterLineFollower's original _apply_gap_tolerance:
    don't overwrite throttle unless the target is confidently detected --
    a brief gap (HOLD) keeps the last commanded throttle exactly unchanged
    (dashed/intermittent tape or a momentary glare/occlusion is expected,
    not a fault); only once a gap has run on far longer than any single
    dash-gap plausibly should does throttle ramp down (DEGRADED) and
    eventually floor out (STOPPED). Steering is deliberately not this
    class's concern -- it never had it; the caller just leaves steering as
    it was on a miss.
    """
    TRACKING = "TRACKING"
    HOLD = "HOLD"
    DEGRADED = "DEGRADED"
    STOPPED = "STOPPED"

    def __init__(self, hold_time_sec, lost_time_sec, throttle_lost_min):
        self.hold_time_sec = hold_time_sec
        self.lost_time_sec = lost_time_sec
        self.throttle_lost_min = throttle_lost_min
        self.state = self.TRACKING
        self.last_seen_time = time.time()
        self.throttle = 0.0

    def on_detection(self, throttle_constant):
        """Call when the target was found this frame. Returns the throttle
        to command (always throttle_constant while confidently tracking)."""
        self.state = self.TRACKING
        self.last_seen_time = time.time()
        self.throttle = throttle_constant
        return self.throttle

    def on_miss(self, throttle_constant):
        """Call when nothing was found this frame. Returns the throttle to
        command this tick."""
        elapsed = time.time() - self.last_seen_time
        if elapsed <= self.hold_time_sec:
            self.state = self.HOLD
            # self.throttle intentionally left unchanged.
        elif elapsed <= self.lost_time_sec:
            self.state = self.DEGRADED
            t = (elapsed - self.hold_time_sec) / (self.lost_time_sec - self.hold_time_sec)
            self.throttle = throttle_constant * (1.0 - t) + self.throttle_lost_min * t
        else:
            self.state = self.STOPPED
            self.throttle = self.throttle_lost_min
        return self.throttle

    def reset(self):
        """Full reset -- used when a strategy becomes newly active after a
        MODE switch, so a strategy that's been parked (not fed frames)
        doesn't instantly read as DEGRADED/STOPPED from a stale
        last_seen_time the moment it's re-entered."""
        self.state = self.TRACKING
        self.last_seen_time = time.time()
        self.throttle = 0.0


class PDSteeringController:
    """
    Extracted from CenterLineFollower's original _steer_towards: takes a
    normalized error in [-1, 1] (positive = target is to the right of
    where we're currently pointed) and returns clamped steering. No
    integral term, deliberately -- avoids windup across periodic tape gaps;
    a persistent one-sided offset should be fixed via a target-pixel config
    override instead, not accumulated I-term correction.
    """
    def __init__(self, kp, kd, alpha):
        self.kp = kp
        self.kd = kd
        self.alpha = alpha
        self.smoothed_error = 0.0
        self.prev_smoothed_error = 0.0

    def steer(self, error):
        self.smoothed_error = self.alpha * error + (1 - self.alpha) * self.smoothed_error
        derivative = self.smoothed_error - self.prev_smoothed_error
        self.prev_smoothed_error = self.smoothed_error
        return clamp(self.kp * self.smoothed_error + self.kd * derivative, -1.0, 1.0)

    def reset_derivative(self):
        """Call on every miss, so the D term doesn't spike from comparing
        against a stale error once the target is reacquired."""
        self.prev_smoothed_error = self.smoothed_error

    def reset_full(self):
        """Call when a strategy becomes newly active after a MODE switch,
        so old error history doesn't leak into the newly-active strategy's
        first few frames."""
        self.smoothed_error = 0.0
        self.prev_smoothed_error = 0.0
