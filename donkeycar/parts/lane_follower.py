"""
LaneFollowStrategy -- classical-CV strategy for driving down the center of
one lane of a two-lane track: two WHITE boundary tapes mark the outer
edges, and a discontinuous GREENISH-BLUE tape runs down the middle,
dividing the track into a LEFT and a RIGHT lane.

Pipeline, stage by stage (see donkeycar/parts/lane_follower.md for the
full write-up and tuning guide):
  1. Crop to a region of interest, as FRACTIONS of frame size (not pixel
     rows like LineFollowStrategy) so the same config works at any camera
     resolution.
  2. Threshold the ROI in HSV twice: once for the greenish-blue divider,
     once for the white boundaries. A trapezoidal geometric mask (narrow
     at the top/far rows, wide at the bottom/near rows) is ANDed onto both
     BEFORE cleanup, to reject background clutter (foliage, sky, glare)
     sitting outside the expected track cone -- see cv_lane_utils.py's
     build_trapezoid_mask() and lane_follower.md's background-rejection
     section.
  3. Find contours in each cleaned mask, reject any that aren't tape-shaped
     (contour_shape_ok: elongated + solid, not a compact leafy blob), and
     reject any that jumped implausibly far from last frame's known
     position (is_plausible).
  4. Classify the surviving white contours into "own boundary" (the active
     lane's own outer edge) and "far boundary" (the other lane's edge, only
     used as a sanity check, never for the target itself).
  5. Compute the lane-center target from whichever of {own boundary,
     divider} is visible this frame -- a priority cascade, not a single
     failure mode, since the far boundary is never actually needed for the
     target computation itself. See _compute_target()/_maybe_update_half_width()
     and lane_follower.md.
  6. Feed the resulting offset into the same PDSteeringController
     (donkeycar/parts/cv_lane_utils.py) LineFollowStrategy uses, just with
     lane-following's own gains.

Sign convention note (read this before touching _compute_target/process):
line-following steers a *detected* centroid toward a *fixed* target
(frame-center). Lane-following steers the vehicle's *fixed* centerline
(width/2) toward a *computed* target (the lane center) -- the computed
lane-center is the "detected feature" here, so it plays measured_x's role,
and frame-center plays target_x's role: both cases go through the same
cv_lane_utils.normalized_error(measured_x, target_x, width), but
line-following calls it as normalized_error(cx, target_x, width) while
lane-following calls it as normalized_error(lane_center, width/2.0,
width) -- NOT normalized_error(width/2.0, lane_center, width), which
silently inverts every steering command in this mode (caught and fixed
during implementation verification -- see process()'s comment at the call
site).
"""

import logging

import cv2
import numpy as np

from donkeycar.parts.center_line_follower import (
    DEFAULT_COLOR_LOW as DEFAULT_DIVIDER_COLOR_LOW,
    DEFAULT_COLOR_HIGH as DEFAULT_DIVIDER_COLOR_HIGH,
)
from donkeycar.parts.cv_lane_utils import (
    LaneMode,
    GapHoldStateMachine,
    PDSteeringController,
    crop_roi_fraction,
    hsv_mask,
    clean_mask,
    find_contours_above_area,
    contour_shape_ok,
    build_trapezoid_mask,
    is_plausible,
    normalized_error,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Tunable defaults. Every value here can be overridden by setting the same
# LANE_FOLLOW_<NAME> constant in myconfig.py -- see cfg_cv_control.py for
# the commented reference block and lane_follower.md for what each one
# does and how to tune it moving from DonkeySim to the real car.
# ---------------------------------------------------------------------------

# Region of interest, as FRACTIONS of frame height (not pixel rows).
DEFAULT_ROI_Y_TOP_FRAC = 0.55
DEFAULT_ROI_Y_BOTTOM_FRAC = 0.90

# White boundary HSV threshold. White tape is low-saturation/high-value
# (unlike the divider's high saturation); hue is left unconstrained since
# white has no reliable hue. THE LEAST VALIDATED CONSTANT IN THIS FILE --
# never run against sim or real footage yet, retune first.
DEFAULT_WHITE_COLOR_LOW = (0, 0, 180)
DEFAULT_WHITE_COLOR_HIGH = (179, 60, 255)

DEFAULT_WHITE_MORPH_KERNEL = 5
DEFAULT_DIVIDER_MORPH_KERNEL = 5
DEFAULT_MIN_AREA_FRACTION = 0.005

# Background/foliage rejection -- shape filtering (see lane_follower.md).
DEFAULT_WHITE_MIN_ASPECT_RATIO = 2.0
DEFAULT_DIVIDER_MIN_ASPECT_RATIO = 2.0
DEFAULT_WHITE_MIN_SOLIDITY = 0.7
DEFAULT_DIVIDER_MIN_SOLIDITY = 0.7

# Background/foliage rejection -- frame-to-frame continuity (max plausible
# per-frame movement, in pixels, for a genuinely-tracked feature).
DEFAULT_CONTINUITY_MAX_JUMP_PX = 40
DEFAULT_DIVIDER_CONTINUITY_MAX_JUMP_PX = 40

# Background/foliage rejection -- trapezoidal ROI mask. Half-widths as
# fractions of frame width, at the top (far) and bottom (near) ROI rows.
# Sized generously around the expected track position (with margin for
# lateral drift/curves), not hugging the lane tightly -- FIRST-PASS
# NUMBERS, validate against real footage.
DEFAULT_ROI_TOP_HALF_WIDTH_FRAC = 0.25
DEFAULT_ROI_BOTTOM_HALF_WIDTH_FRAC = 0.45

# A single boundary split into two blobs (shadow/glare) is merged into one
# before left/right role assignment if the two candidates are closer
# together than this fraction of the current half-lane-width estimate.
DEFAULT_MIN_SEPARATION_FRACTION_OF_HALF_WIDTH = 0.3

# Optional LAB-space secondary gate for the divider mask -- an escape
# hatch if HSV + shape + geometry alone don't separate the tape from
# foliage well enough in the field. Off by default.
DEFAULT_USE_LAB_GATE = False
DEFAULT_DIVIDER_LAB_A_LOW = 0
DEFAULT_DIVIDER_LAB_A_HIGH = 255
DEFAULT_DIVIDER_LAB_B_LOW = 0
DEFAULT_DIVIDER_LAB_B_HIGH = 255

# Half-lane-width estimator (EMA), seeded by a hand measurement. See
# lane_follower.md's single-visible-boundary cascade section.
DEFAULT_HALF_WIDTH_SEED = 60  # px -- CERTAINLY WRONG for your track, measure by hand
DEFAULT_HALF_WIDTH_EMA_ALPHA = 0.08
DEFAULT_HALF_WIDTH_CLAMP_BAND = 0.4  # +/-40%
DEFAULT_EMA_UPDATE_STEER_THRESHOLD = 0.15  # only learn while driving near-straight

DEFAULT_STEER_KP = 0.5
DEFAULT_STEER_KD = 0.0
DEFAULT_ERROR_SMOOTHING_ALPHA = 0.4

DEFAULT_THROTTLE = 0.2
DEFAULT_THROTTLE_LOST_MIN = 0.0

DEFAULT_HOLD_TIME_SEC = 0.5
DEFAULT_LOST_TIME_SEC = 2.0

DEFAULT_OVERLAY_IMAGE = True
DEFAULT_DEBUG_MASKS = False  # show raw + filtered mask strips under the main view


class LaneFollowStrategy:
    """
    Steers toward the center of whichever lane (LEFT/RIGHT) is currently
    selected, using the greenish-blue divider and the active lane's own
    white boundary. Implements the CVPilot strategy interface:
    process(frame) -> (steering, throttle, debug_img).
    """

    def __init__(self, cfg):
        # --- Region of interest (fractions, not pixels) ---
        self.roi_y_top_frac = getattr(cfg, 'LANE_FOLLOW_ROI_Y_TOP_FRAC', DEFAULT_ROI_Y_TOP_FRAC)
        self.roi_y_bottom_frac = getattr(cfg, 'LANE_FOLLOW_ROI_Y_BOTTOM_FRAC', DEFAULT_ROI_Y_BOTTOM_FRAC)

        # --- Divider (greenish-blue) detection ---
        self.divider_color_low = np.asarray(getattr(cfg, 'LANE_FOLLOW_DIVIDER_COLOR_LOW', DEFAULT_DIVIDER_COLOR_LOW))
        self.divider_color_high = np.asarray(getattr(cfg, 'LANE_FOLLOW_DIVIDER_COLOR_HIGH', DEFAULT_DIVIDER_COLOR_HIGH))
        dk = getattr(cfg, 'LANE_FOLLOW_DIVIDER_MORPH_KERNEL', DEFAULT_DIVIDER_MORPH_KERNEL)
        self.divider_morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dk, dk))
        self.divider_min_aspect_ratio = getattr(cfg, 'LANE_FOLLOW_DIVIDER_MIN_ASPECT_RATIO', DEFAULT_DIVIDER_MIN_ASPECT_RATIO)
        self.divider_min_solidity = getattr(cfg, 'LANE_FOLLOW_DIVIDER_MIN_SOLIDITY', DEFAULT_DIVIDER_MIN_SOLIDITY)
        self.divider_continuity_max_jump_px = getattr(
            cfg, 'LANE_FOLLOW_DIVIDER_CONTINUITY_MAX_JUMP_PX', DEFAULT_DIVIDER_CONTINUITY_MAX_JUMP_PX)

        # --- White boundary detection ---
        self.white_color_low = np.asarray(getattr(cfg, 'LANE_FOLLOW_WHITE_COLOR_LOW', DEFAULT_WHITE_COLOR_LOW))
        self.white_color_high = np.asarray(getattr(cfg, 'LANE_FOLLOW_WHITE_COLOR_HIGH', DEFAULT_WHITE_COLOR_HIGH))
        wk = getattr(cfg, 'LANE_FOLLOW_WHITE_MORPH_KERNEL', DEFAULT_WHITE_MORPH_KERNEL)
        self.white_morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wk, wk))
        self.white_min_aspect_ratio = getattr(cfg, 'LANE_FOLLOW_WHITE_MIN_ASPECT_RATIO', DEFAULT_WHITE_MIN_ASPECT_RATIO)
        self.white_min_solidity = getattr(cfg, 'LANE_FOLLOW_WHITE_MIN_SOLIDITY', DEFAULT_WHITE_MIN_SOLIDITY)
        self.continuity_max_jump_px = getattr(cfg, 'LANE_FOLLOW_CONTINUITY_MAX_JUMP_PX', DEFAULT_CONTINUITY_MAX_JUMP_PX)
        self.min_separation_fraction_of_half_width = getattr(
            cfg, 'LANE_FOLLOW_MIN_SEPARATION_FRACTION_OF_HALF_WIDTH', DEFAULT_MIN_SEPARATION_FRACTION_OF_HALF_WIDTH)

        # --- Contour area filter (shared by both masks) ---
        self.min_area_fraction = getattr(cfg, 'LANE_FOLLOW_MIN_AREA_FRACTION', DEFAULT_MIN_AREA_FRACTION)

        # --- Background/foliage rejection: trapezoidal ROI ---
        self.trapezoid_enabled = getattr(cfg, 'LANE_FOLLOW_TRAPEZOID_ENABLED', True)
        self.roi_top_half_width_frac = getattr(cfg, 'LANE_FOLLOW_ROI_TOP_HALF_WIDTH_FRAC', DEFAULT_ROI_TOP_HALF_WIDTH_FRAC)
        self.roi_bottom_half_width_frac = getattr(
            cfg, 'LANE_FOLLOW_ROI_BOTTOM_HALF_WIDTH_FRAC', DEFAULT_ROI_BOTTOM_HALF_WIDTH_FRAC)
        self._trapezoid_mask = None  # built lazily -- see _get_trapezoid_mask()

        # --- Background/foliage rejection: optional LAB escape hatch ---
        self.use_lab_gate = getattr(cfg, 'LANE_FOLLOW_USE_LAB_GATE', DEFAULT_USE_LAB_GATE)
        self.divider_lab_a_low = getattr(cfg, 'LANE_FOLLOW_DIVIDER_LAB_A_LOW', DEFAULT_DIVIDER_LAB_A_LOW)
        self.divider_lab_a_high = getattr(cfg, 'LANE_FOLLOW_DIVIDER_LAB_A_HIGH', DEFAULT_DIVIDER_LAB_A_HIGH)
        self.divider_lab_b_low = getattr(cfg, 'LANE_FOLLOW_DIVIDER_LAB_B_LOW', DEFAULT_DIVIDER_LAB_B_LOW)
        self.divider_lab_b_high = getattr(cfg, 'LANE_FOLLOW_DIVIDER_LAB_B_HIGH', DEFAULT_DIVIDER_LAB_B_HIGH)

        # --- Half-lane-width estimator (EMA) ---
        self.half_width_seed = getattr(cfg, 'LANE_FOLLOW_HALF_WIDTH_SEED', DEFAULT_HALF_WIDTH_SEED)
        self.half_width_ema_alpha = getattr(cfg, 'LANE_FOLLOW_HALF_WIDTH_EMA_ALPHA', DEFAULT_HALF_WIDTH_EMA_ALPHA)
        self.half_width_clamp_band = getattr(cfg, 'LANE_FOLLOW_HALF_WIDTH_CLAMP_BAND', DEFAULT_HALF_WIDTH_CLAMP_BAND)
        self.ema_update_steer_threshold = getattr(
            cfg, 'LANE_FOLLOW_EMA_UPDATE_STEER_THRESHOLD', DEFAULT_EMA_UPDATE_STEER_THRESHOLD)
        self._half_width_ema = float(self.half_width_seed)

        # --- Steering control ---
        steer_kp = getattr(cfg, 'LANE_FOLLOW_STEER_KP', DEFAULT_STEER_KP)
        steer_kd = getattr(cfg, 'LANE_FOLLOW_STEER_KD', DEFAULT_STEER_KD)
        error_smoothing_alpha = getattr(cfg, 'LANE_FOLLOW_ERROR_SMOOTHING_ALPHA', DEFAULT_ERROR_SMOOTHING_ALPHA)
        self._pd = PDSteeringController(steer_kp, steer_kd, error_smoothing_alpha)

        # --- Throttle + gap tolerance ---
        self.throttle_constant = getattr(cfg, 'LANE_FOLLOW_THROTTLE', DEFAULT_THROTTLE)
        self.throttle_lost_min = getattr(cfg, 'LANE_FOLLOW_THROTTLE_LOST_MIN', DEFAULT_THROTTLE_LOST_MIN)
        hold_time_sec = getattr(cfg, 'LANE_FOLLOW_HOLD_TIME_SEC', DEFAULT_HOLD_TIME_SEC)
        lost_time_sec = getattr(cfg, 'LANE_FOLLOW_LOST_TIME_SEC', DEFAULT_LOST_TIME_SEC)
        self._gap = GapHoldStateMachine(hold_time_sec, lost_time_sec, self.throttle_lost_min)

        # --- Debug ---
        self.overlay_image = getattr(cfg, 'OVERLAY_IMAGE', DEFAULT_OVERLAY_IMAGE)
        self.debug_show_masks = getattr(cfg, 'LANE_FOLLOW_DEBUG_MASKS', DEFAULT_DEBUG_MASKS)

        # --- Lane selection (LEFT/RIGHT only -- CENTER is not meaningful
        # here, see set_lane_select()) ---
        self.lane_select = LaneMode.LEFT

        # --- Runtime / continuity state ---
        self.steering = 0.0
        self.throttle = 0.0
        self._last_own_cx = None
        self._last_far_cx = None
        self._last_divider_cx = None
        self._last_steering = 0.0

    def set_lane_select(self, lane_mode):
        """Switch which lane (LEFT/RIGHT) this strategy tracks. CENTER is
        silently ignored -- it has no meaning for lane-following, unlike
        LineFollowStrategy where it's the only mode that matters."""
        lane_mode = LaneMode(lane_mode)
        if lane_mode == LaneMode.CENTER:
            return
        if lane_mode != self.lane_select:
            # What was the far boundary a moment ago is now the own
            # boundary and vice versa -- last frame's continuity history no
            # longer applies to either.
            self._last_own_cx = None
            self._last_far_cx = None
        self.lane_select = lane_mode

    def reset(self):
        """Called by CVPilot on every MODE transition (whether entering or
        leaving this strategy) so stale D-term/gap-hold/continuity/learned-
        width state never leaks across a switch -- see cv_pilot.py."""
        self._gap.reset()
        self._pd.reset_full()
        self._last_own_cx = None
        self._last_far_cx = None
        self._last_divider_cx = None
        self._last_steering = 0.0
        self._half_width_ema = float(self.half_width_seed)

    # ------------------------------------------------------------------
    # Background/foliage rejection helpers
    # ------------------------------------------------------------------
    def _get_trapezoid_mask(self, roi_shape, width):
        """Built once and cached -- ROI dimensions are constant at runtime,
        no need to rebuild the polygon every frame."""
        if self._trapezoid_mask is None or self._trapezoid_mask.shape[:2] != roi_shape[:2]:
            top_half_width_px = self.roi_top_half_width_frac * width
            bottom_half_width_px = self.roi_bottom_half_width_frac * width
            self._trapezoid_mask = build_trapezoid_mask(roi_shape, top_half_width_px, bottom_half_width_px)
        return self._trapezoid_mask

    def _apply_lab_gate(self, roi_rgb, mask):
        """Optional secondary AND gate in LAB color space -- an escape
        hatch for separating the divider tape from foliage if HSV alone
        proves insufficient in the field (see lane_follower.md). L
        (lightness) is left unconstrained; only a*/b* (chrominance) are
        thresholded, since lighting mostly affects L."""
        lab = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2LAB)
        lab_low = (0, self.divider_lab_a_low, self.divider_lab_b_low)
        lab_high = (255, self.divider_lab_a_high, self.divider_lab_b_high)
        lab_mask = cv2.inRange(lab, lab_low, lab_high)
        return cv2.bitwise_and(mask, lab_mask)

    def _merge_close_contours(self, candidates, min_separation_px):
        """A single boundary split into two blobs by shadow/glare should be
        one candidate, not a bogus left+right pair -- merge any two
        candidates closer together (in cx) than min_separation_px into one
        area-weighted centroid before role assignment."""
        if not candidates:
            return []
        merged = [candidates[0]]
        for c in candidates[1:]:
            last = merged[-1]
            if abs(c[0] - last[0]) < min_separation_px:
                total_area = last[2] + c[2]
                merged_cx = (last[0] * last[2] + c[0] * c[2]) / total_area
                merged_cy = (last[1] * last[2] + c[1] * c[2]) / total_area
                merged[-1] = (merged_cx, merged_cy, total_area, last[3])
            else:
                merged.append(c)
        return merged

    # ------------------------------------------------------------------
    # Detection
    # ------------------------------------------------------------------
    def _find_divider(self, mask):
        """Largest shape-valid, plausible contour in the divider mask, or
        None. There's normally only one real divider blob per frame."""
        candidates = find_contours_above_area(mask, self.min_area_fraction)
        candidates = [c for c in candidates
                      if contour_shape_ok(c[3], self.divider_min_aspect_ratio, self.divider_min_solidity)]
        if not candidates:
            return None
        cx, _cy, _area, _contour = max(candidates, key=lambda c: c[2])
        if not is_plausible(cx, self._last_divider_cx, self.divider_continuity_max_jump_px):
            return None
        self._last_divider_cx = cx
        return cx

    def _classify_boundaries(self, merged, divider_cx, own_side, roi_width):
        """
        Assigns the (at most 2) surviving white contours to
        (own_boundary_cx, far_boundary_cx). own_side is 'left' or 'right'
        -- which physical side the active lane's own boundary is expected
        on. See the module docstring and lane_follower.md for the full
        cascade rationale.
        """
        jump = self.continuity_max_jump_px

        if len(merged) == 0:
            return None, None

        if len(merged) == 1:
            cx = merged[0][0]
            # Ambiguous: is this our own boundary or the far one? Prefer
            # continuity with whichever we last confidently saw.
            if self._last_own_cx is not None and is_plausible(cx, self._last_own_cx, jump):
                return cx, None
            if self._last_far_cx is not None and is_plausible(cx, self._last_far_cx, jump):
                return None, cx
            # No continuity to lean on (startup, or a long gap) -- guess
            # from position relative to the divider, or the ROI midline if
            # the divider isn't visible either.
            reference_x = divider_cx if divider_cx is not None else roi_width / 2.0
            contour_side = 'left' if cx < reference_x else 'right'
            return (cx, None) if contour_side == own_side else (None, cx)

        # len(merged) == 2 (caller already capped it at the two largest)
        left_cx, right_cx = merged[0][0], merged[1][0]

        plausible_pair = True
        if divider_cx is not None and not (left_cx < divider_cx < right_cx):
            # The divider should sit between the two boundaries -- if it
            # doesn't, the left/right assignment is not trustworthy this
            # frame (e.g. boundaries visually crossing on a tight curve).
            plausible_pair = False
        if plausible_pair and self._last_own_cx is not None:
            expected_own_cx = left_cx if own_side == 'left' else right_cx
            if not is_plausible(expected_own_cx, self._last_own_cx, jump):
                plausible_pair = False

        if not plausible_pair and self._last_own_cx is not None:
            # Trust continuity over raw left/right position: whichever
            # contour is closer to the last confidently-known own-side
            # position wins the "own" label.
            if abs(left_cx - self._last_own_cx) <= abs(right_cx - self._last_own_cx):
                return left_cx, right_cx
            return right_cx, left_cx

        # Either the pair looked plausible, or it didn't but there's no
        # continuity history to fall back on -- trust raw left/right
        # position, it's the best information available this frame.
        return (left_cx, right_cx) if own_side == 'left' else (right_cx, left_cx)

    def _find_boundaries(self, mask, divider_cx, own_side, roi_width):
        candidates = find_contours_above_area(mask, self.min_area_fraction)
        candidates = [c for c in candidates
                      if contour_shape_ok(c[3], self.white_min_aspect_ratio, self.white_min_solidity)]

        min_separation_px = self.min_separation_fraction_of_half_width * self._half_width_ema
        merged = self._merge_close_contours(candidates, min_separation_px)

        if len(merged) > 2:
            # Keep only the two largest by area; treat the rest as noise.
            merged = sorted(merged, key=lambda c: c[2], reverse=True)[:2]
            merged.sort(key=lambda c: c[0])

        own_cx, far_cx = self._classify_boundaries(merged, divider_cx, own_side, roi_width)

        # Final plausibility gate + continuity bookkeeping (defense in
        # depth on top of _classify_boundaries' own continuity logic).
        if own_cx is not None:
            if is_plausible(own_cx, self._last_own_cx, self.continuity_max_jump_px):
                self._last_own_cx = own_cx
            else:
                own_cx = None
        if far_cx is not None:
            if is_plausible(far_cx, self._last_far_cx, self.continuity_max_jump_px):
                self._last_far_cx = far_cx
            else:
                far_cx = None

        return own_cx, far_cx

    # ------------------------------------------------------------------
    # Target computation -- the single-visible-boundary cascade
    # ------------------------------------------------------------------
    def _maybe_update_half_width(self, measured_half_width):
        """Only update the learned half-lane-width while driving close to
        straight -- image-space lane width foreshortens under perspective
        on a curve, so updating during a turn would bias the estimate low
        exactly when the fallback tiers need it most."""
        if abs(self._last_steering) >= self.ema_update_steer_threshold:
            return
        alpha = self.half_width_ema_alpha
        self._half_width_ema = alpha * measured_half_width + (1 - alpha) * self._half_width_ema
        low = self.half_width_seed * (1 - self.half_width_clamp_band)
        high = self.half_width_seed * (1 + self.half_width_clamp_band)
        self._half_width_ema = max(low, min(high, self._half_width_ema))

    def _compute_target(self, own_cx, divider_cx):
        """
        Returns the lane-center target_x, or None if neither the own
        boundary nor the divider was found this frame (hand off to
        gap-hold). own_sign is +1 for LEFT (own boundary sits to the LEFT
        of the divider/target: D - hw = target, target + hw = own) and -1
        for RIGHT (mirrored) -- see the module docstring's sign-convention
        note and lane_follower.md.
        """
        own_sign = 1.0 if self.lane_select == LaneMode.LEFT else -1.0

        if own_cx is not None and divider_cx is not None:
            # Best tier: direct geometric midpoint of the two known edges.
            # This is the ONLY tier allowed to update the learned
            # half-width, since it's the only one with two independently-
            # observed edges to measure a width from.
            target_x = (own_cx + divider_cx) / 2.0
            self._maybe_update_half_width(abs(divider_cx - own_cx))
            return target_x
        if divider_cx is not None:
            # Degraded A: own boundary missing, steer off the divider.
            return divider_cx - own_sign * self._half_width_ema
        if own_cx is not None:
            # Degraded B: divider missing, steer off the own boundary.
            return own_cx + own_sign * self._half_width_ema
        # Lost: deliberately do NOT chain far_boundary -> track_center ->
        # lane_center -- that compounds two independent estimates instead
        # of anchoring to one directly-observed edge. Hand off to gap-hold.
        return None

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
        own_side = 'left' if self.lane_select == LaneMode.LEFT else 'right'

        # Stage 1: crop to the region of interest (fraction-based).
        roi, roi_y_top_px = crop_roi_fraction(cam_img, self.roi_y_top_frac, self.roi_y_bottom_frac)
        trapezoid = self._get_trapezoid_mask(roi.shape, width) if self.trapezoid_enabled else None

        # Stage 2a: divider (greenish-blue) mask.
        divider_raw = hsv_mask(roi, self.divider_color_low, self.divider_color_high)
        if self.use_lab_gate:
            divider_raw = self._apply_lab_gate(roi, divider_raw)
        divider_masked = cv2.bitwise_and(divider_raw, trapezoid) if trapezoid is not None else divider_raw
        divider_clean = clean_mask(divider_masked, self.divider_morph_kernel)

        # Stage 2b: white boundary mask.
        white_raw = hsv_mask(roi, self.white_color_low, self.white_color_high)
        white_masked = cv2.bitwise_and(white_raw, trapezoid) if trapezoid is not None else white_raw
        white_clean = clean_mask(white_masked, self.white_morph_kernel)

        # Stage 3: contours -> shape filter -> plausibility gate.
        divider_cx = self._find_divider(divider_clean)
        own_cx, far_cx = self._find_boundaries(white_clean, divider_cx, own_side, width)

        # Stage 4: single-visible-boundary cascade -> lane-center target.
        target_x = self._compute_target(own_cx, divider_cx)

        # Stage 5: same PD steering controller as line-following, with the
        # measured/target roles swapped (see module docstring). The lane
        # center we just computed (target_x) is the "detected feature";
        # frame-center (width/2.0) is where we want it to appear -- so
        # target_x is normalized_error's measured_x argument, and
        # width/2.0 is its target_x argument. Getting this backwards
        # silently inverts every steering command in this mode.
        if target_x is not None:
            error = normalized_error(target_x, width / 2.0, width)
            self.steering = self._pd.steer(error)
            self.throttle = self._gap.on_detection(self.throttle_constant)
        else:
            self._pd.reset_derivative()
            self.throttle = self._gap.on_miss(self.throttle_constant)

        self._last_steering = self.steering

        cv_img = cam_img
        if self.overlay_image:
            cv_img = self._draw_overlay(
                cam_img, roi_y_top_px, roi.shape[0], width,
                divider_raw, divider_clean, white_raw, white_clean,
                divider_cx, own_cx, far_cx, target_x)

        return self.steering, self.throttle, cv_img

    # ------------------------------------------------------------------
    # Debug overlay
    # ------------------------------------------------------------------
    def _mask_strip(self, mask, height, label, color):
        """Resize a binary mask to a fixed-height horizontal strip, tint it
        the given RGB color where the mask is set, and label it -- used to
        show the raw vs. filtered masks under the main camera view so HSV
        bounds/shape thresholds can be re-tuned by eye on the real track."""
        resized = cv2.resize(mask, (mask.shape[1], height), interpolation=cv2.INTER_NEAREST)
        strip = np.zeros((height, resized.shape[1], 3), dtype=np.uint8)
        lit = resized > 0
        for i, c in enumerate(color):
            strip[:, :, i][lit] = c
        cv2.putText(strip, label, (5, height - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        return strip

    def _draw_overlay(self, cam_img, roi_y_top_px, roi_h, width,
                       divider_raw, divider_clean, white_raw, white_clean,
                       divider_cx, own_cx, far_cx, target_x):
        img = np.copy(cam_img)
        roi_y_bottom_px = roi_y_top_px + roi_h
        roi_mid_y = roi_y_top_px + roi_h // 2
        cv2.rectangle(img, (0, roi_y_top_px), (width - 1, roi_y_bottom_px - 1), (255, 0, 0), 1)

        if divider_cx is not None:
            cv2.drawMarker(img, (int(divider_cx), roi_mid_y), (0, 255, 255),
                            markerType=cv2.MARKER_CROSS, markerSize=10, thickness=2)
        if own_cx is not None:
            cv2.drawMarker(img, (int(own_cx), roi_mid_y), (0, 255, 0),
                            markerType=cv2.MARKER_TRIANGLE_UP, markerSize=10, thickness=2)
        if far_cx is not None:
            cv2.drawMarker(img, (int(far_cx), roi_mid_y), (0, 128, 255),
                            markerType=cv2.MARKER_TRIANGLE_UP, markerSize=10, thickness=2)
        if target_x is not None:
            cv2.drawMarker(img, (int(target_x), roi_mid_y), (255, 0, 255),
                            markerType=cv2.MARKER_STAR, markerSize=14, thickness=2)

        display_str = [
            f"LANE:{self.lane_select.value.upper()}",
            f"STATE:{self._gap.state}",
            f"STEERING:{self.steering:.2f}",
            f"THROTTLE:{self.throttle:.2f}",
            f"HALF_WIDTH:{self._half_width_ema:.1f}px",
        ]
        y = 10
        for s in display_str:
            cv2.putText(img, s, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
            y += 10

        if not self.debug_show_masks:
            return img

        strip_h = 40
        strips = [
            self._mask_strip(divider_raw, strip_h, "RAW DIVIDER", (0, 200, 200)),
            self._mask_strip(divider_clean, strip_h, "FILTERED DIVIDER", (0, 255, 255)),
            self._mask_strip(white_raw, strip_h, "RAW WHITE", (150, 150, 150)),
            self._mask_strip(white_clean, strip_h, "FILTERED WHITE", (255, 255, 255)),
        ]
        mask_panel = np.vstack(strips)
        if mask_panel.shape[1] != img.shape[1]:
            mask_panel = cv2.resize(mask_panel, (img.shape[1], mask_panel.shape[0]),
                                     interpolation=cv2.INTER_NEAREST)
        return np.vstack([img, mask_panel])
