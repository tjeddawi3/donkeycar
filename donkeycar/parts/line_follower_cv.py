import logging

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tunable defaults.
#
# Every value below can be overridden per-environment by setting the same
# NAME in myconfig.py -- this Part reads `cfg.NAME` if present and falls
# back to the DEFAULT_* value here otherwise, so it runs out of the box with
# zero config changes and every knob is still reachable without touching
# this file.
#
# Moving from DonkeySim to the real car will mostly mean re-tuning the
# "detection" group below (lighting/tape differ); "control" and the rest
# should mostly transfer since the steering error is normalized to image
# width rather than raw pixels.
# ---------------------------------------------------------------------------

# --- Region of interest -----------------------------------------------------
DEFAULT_ROI_TOP_FRAC = 0.5        # ignore the top 50% of the frame (sky/background)

# --- Detection ---------------------------------------------------------------
DEFAULT_MASK_MODE = "HSV"         # "HSV" (recommended) or "OTSU" (experimental,
                                   # see line_follower_cv.md for why HSV is the
                                   # default on a track with two tape colors)

# HSV range for the YELLOW center-line tape. OpenCV hue is 0-179.
# The saturation floor (2nd number of each tuple) is the important knob: it's
# what keeps this mask from also matching low-saturation white edge tape.
DEFAULT_HSV_LOW = (20, 100, 100)
DEFAULT_HSV_HIGH = (35, 255, 255)

DEFAULT_OTSU_INVERT = False       # flip if the line is darker than the ground
DEFAULT_APPLY_CLAHE = False       # brightness-normalize (glare) before HSV threshold
DEFAULT_CLAHE_CLIP_LIMIT = 2.0

# --- Morphology ---------------------------------------------------------------
DEFAULT_MORPH_KERNEL_SIZE = 5     # px, elliptical kernel for open/close cleanup

# --- Contour filtering ---------------------------------------------------------
DEFAULT_MIN_CONTOUR_AREA = 30          # px^2, cheaply rejects tiny noise specks
DEFAULT_MAX_CONTOUR_AREA = 100000      # px^2, rejects "whole floor got masked"
DEFAULT_CONFIDENCE_THRESHOLD = 0.01    # min (contour_area / roi_area) to trust it

# --- Control ---------------------------------------------------------------
DEFAULT_TARGET_PIXEL = None       # None => IMAGE_W / 2 (line centered under camera)
DEFAULT_STEERING_KP = 0.6         # start here; increase if slow to correct,
                                   # decrease if oscillating
DEFAULT_STEERING_KD = 0.0         # off by default; raise only to damp oscillation
DEFAULT_STEERING_SIGN = 1         # flip to -1 if steering direction is inverted
DEFAULT_MAX_STEERING_DELTA = 0.4  # max steering change allowed per frame
DEFAULT_STEERING_TRIM = 0.0       # constant offset, e.g. for an off-center camera

# --- Throttle ---------------------------------------------------------------
DEFAULT_THROTTLE_CONSTANT = 0.2   # fixed cruise throttle; only steering reacts

# --- Line-lost / search behavior ---------------------------------------------
DEFAULT_LINE_LOST_GRACE_FRAMES = 5      # hold last steering through brief gaps
DEFAULT_SEARCH_STEERING_AMPLITUDE = 0.5
DEFAULT_SEARCH_SWEEP_FRAMES = 30        # frames per full sweep cycle
DEFAULT_SEARCH_TIMEOUT_FRAMES = 150     # give up and stop after this many
                                         # additional frames with no line

# --- Debug -------------------------------------------------------------------
DEFAULT_OVERLAY_DEBUG = True      # draw ROI/mask/centroid/state on cv/image_array


class LineFollowerCV:
    '''
    Classical-CV line follower.

    Pipeline: crop to the ground ahead of the car -> threshold for the
    line's color (or brightness) -> clean up the mask -> find the line's
    contour and its centroid -> steer proportionally to how far that
    centroid is from the image center, at a constant throttle.

    Degrades gracefully when the line isn't found: holds the last steering
    briefly (dashed-tape gaps), then sweeps steering to search for it, then
    stops for good if it's been missing too long. See line_follower_cv.md
    for the full design rationale and tuning guide.

    Constructor takes (pid, cfg) so this is a drop-in replacement for
    donkeycar.parts.line_follower.LineFollower in
    donkeycar/templates/cv_control.py's add_cv_controller(): point
    CV_CONTROLLER_MODULE / CV_CONTROLLER_CLASS at this module/class in
    myconfig.py and nothing else needs to change. `pid` is accepted only
    for interface compatibility -- this class implements its own simple
    proportional(+derivative) control below rather than using simple_pid.
    '''

    # Recovery state machine
    TRACKING = "TRACKING"   # line detected, normal control
    GRACE = "GRACE"         # line briefly missing, holding last steering
    SEARCH = "SEARCH"       # missing past grace period, sweeping to find it
    STOPPED = "STOPPED"     # missing past search timeout, gave up

    def __init__(self, pid, cfg):
        # --- ROI ---
        self.roi_top_frac = getattr(cfg, 'ROI_TOP_FRAC', DEFAULT_ROI_TOP_FRAC)

        # --- Detection ---
        self.mask_mode = getattr(cfg, 'MASK_MODE', DEFAULT_MASK_MODE)
        self.hsv_low = np.asarray(getattr(cfg, 'HSV_LOW', DEFAULT_HSV_LOW))
        self.hsv_high = np.asarray(getattr(cfg, 'HSV_HIGH', DEFAULT_HSV_HIGH))
        self.otsu_invert = getattr(cfg, 'OTSU_INVERT', DEFAULT_OTSU_INVERT)
        self.apply_clahe = getattr(cfg, 'APPLY_CLAHE', DEFAULT_APPLY_CLAHE)
        self.clahe = cv2.createCLAHE(
            clipLimit=getattr(cfg, 'CLAHE_CLIP_LIMIT', DEFAULT_CLAHE_CLIP_LIMIT),
            tileGridSize=(8, 8))

        # --- Morphology ---
        k = getattr(cfg, 'MORPH_KERNEL_SIZE', DEFAULT_MORPH_KERNEL_SIZE)
        self.morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

        # --- Contour filtering ---
        self.min_contour_area = getattr(cfg, 'MIN_CONTOUR_AREA', DEFAULT_MIN_CONTOUR_AREA)
        self.max_contour_area = getattr(cfg, 'MAX_CONTOUR_AREA', DEFAULT_MAX_CONTOUR_AREA)
        self.confidence_threshold = getattr(cfg, 'CONFIDENCE_THRESHOLD', DEFAULT_CONFIDENCE_THRESHOLD)

        # --- Control ---
        self.target_pixel = getattr(cfg, 'TARGET_PIXEL', DEFAULT_TARGET_PIXEL)
        self.steering_kp = getattr(cfg, 'STEERING_KP', DEFAULT_STEERING_KP)
        self.steering_kd = getattr(cfg, 'STEERING_KD', DEFAULT_STEERING_KD)
        self.steering_sign = getattr(cfg, 'STEERING_SIGN', DEFAULT_STEERING_SIGN)
        self.max_steering_delta = getattr(cfg, 'MAX_STEERING_DELTA', DEFAULT_MAX_STEERING_DELTA)
        self.steering_trim = getattr(cfg, 'STEERING_TRIM', DEFAULT_STEERING_TRIM)
        self.dt = 1.0 / getattr(cfg, 'DRIVE_LOOP_HZ', 20)

        # --- Throttle ---
        self.throttle_constant = getattr(cfg, 'THROTTLE_CONSTANT', DEFAULT_THROTTLE_CONSTANT)

        # --- Line-lost / search ---
        self.line_lost_grace_frames = getattr(cfg, 'LINE_LOST_GRACE_FRAMES', DEFAULT_LINE_LOST_GRACE_FRAMES)
        self.search_steering_amplitude = getattr(cfg, 'SEARCH_STEERING_AMPLITUDE', DEFAULT_SEARCH_STEERING_AMPLITUDE)
        self.search_sweep_frames = getattr(cfg, 'SEARCH_SWEEP_FRAMES', DEFAULT_SEARCH_SWEEP_FRAMES)
        self.search_timeout_frames = getattr(cfg, 'SEARCH_TIMEOUT_FRAMES', DEFAULT_SEARCH_TIMEOUT_FRAMES)

        # --- Debug ---
        self.overlay_debug = getattr(cfg, 'OVERLAY_DEBUG', DEFAULT_OVERLAY_DEBUG)

        # --- Runtime state ---
        self.state = self.TRACKING
        self.last_cx = None            # last known line x position, full-frame coords
        self.last_steering = 0.0
        self.prev_error_norm = None     # None => derivative term skipped this frame
        self.frames_since_detection = 0
        self.search_frame_counter = 0

    # ------------------------------------------------------------------
    # Vision
    # ------------------------------------------------------------------
    def _make_mask(self, roi_rgb):
        '''
        Turn an RGB region-of-interest into a binary mask of "line" pixels
        (255 = line, 0 = not line).
        '''
        if self.mask_mode == "OTSU":
            # Brightness-only threshold. Color-agnostic, but on a track with
            # two tape colors it can't distinguish the yellow center line
            # from the white edge tape -- kept as an experimental/fallback
            # mode, not the default. See line_follower_cv.md.
            gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
            thresh_type = cv2.THRESH_BINARY_INV if self.otsu_invert else cv2.THRESH_BINARY
            _, mask = cv2.threshold(gray, 0, 255, thresh_type + cv2.THRESH_OTSU)
            return mask

        # Default: HSV color threshold. Hue+saturation separate yellow from
        # white tape reliably; brightness alone would not.
        hsv = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2HSV)
        if self.apply_clahe:
            # Normalize local brightness (glare/shadows) on the Value channel
            # only, so hue/saturation -- and thus yellow-vs-white -- are
            # preserved instead of collapsing to a brightness-only decision.
            h, s, v = cv2.split(hsv)
            v = self.clahe.apply(v)
            hsv = cv2.merge((h, s, v))
        return cv2.inRange(hsv, self.hsv_low, self.hsv_high)

    def _clean_mask(self, mask):
        # OPEN removes small noise specks; CLOSE fills small gaps in the
        # line (e.g. a glare streak or a gap between dashed tape bits).
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.morph_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.morph_kernel)
        return mask

    def _find_line(self, mask):
        '''
        Find the best line contour in `mask`.
        Returns (cx, cy, area) in mask-local coordinates, or None if nothing
        passed the area/confidence filters.
        '''
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_contour_area or area > self.max_contour_area:
                continue
            M = cv2.moments(c)
            if M['m00'] == 0:
                continue
            cx = M['m10'] / M['m00']
            cy = M['m01'] / M['m00']
            candidates.append((cx, cy, area))

        if not candidates:
            return None

        if self.last_cx is not None:
            # Fork / multi-blob handling: stay with whichever blob is
            # closest to where the line was last seen, rather than jumping
            # to the largest one. This is what keeps the car committed to
            # the branch/segment it was already following at a fork instead
            # of zig-zagging between two yellow bits.
            best = min(candidates, key=lambda cand: abs(cand[0] - self.last_cx))
        else:
            # No history yet (first frame ever) -- the largest blob is the
            # most reasonable guess.
            best = max(candidates, key=lambda cand: cand[2])

        cx, cy, area = best
        roi_area = mask.shape[0] * mask.shape[1]
        confidence = area / roi_area
        if confidence < self.confidence_threshold:
            return None

        return cx, cy, area

    # ------------------------------------------------------------------
    # Control
    # ------------------------------------------------------------------
    def _steer_towards(self, cx, image_w):
        target = self.target_pixel if self.target_pixel is not None else image_w / 2.0
        error = cx - target
        # Normalize so the gain doesn't need retuning if resolution changes
        # between sim and the real camera.
        error_norm = error / (image_w / 2.0)

        derivative = 0.0
        if self.prev_error_norm is not None:
            derivative = (error_norm - self.prev_error_norm) / self.dt
        self.prev_error_norm = error_norm

        raw_steering = self.steering_sign * (
            self.steering_kp * error_norm + self.steering_kd * derivative
        ) + self.steering_trim
        raw_steering = float(np.clip(raw_steering, -1.0, 1.0))
        return self._rate_limit(raw_steering)

    def _rate_limit(self, target_steering):
        delta = target_steering - self.last_steering
        delta = float(np.clip(delta, -self.max_steering_delta, self.max_steering_delta))
        steering = self.last_steering + delta
        return float(np.clip(steering, -1.0, 1.0))

    def _search_steering(self):
        # Sinusoidal sweep so the car scans steadily left-right while
        # stopped, looking for the line to reappear.
        phase = self.search_frame_counter / float(self.search_sweep_frames)
        return self.search_steering_amplitude * float(np.sin(2.0 * np.pi * phase))

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def run(self, cam_img):
        '''
        input: cam_img, an RGB numpy array
        output: steering, throttle, and the (possibly annotated) image
        '''
        if cam_img is None:
            return 0.0, 0.0, cam_img

        image_h, image_w = cam_img.shape[:2]
        roi_y0 = int(image_h * self.roi_top_frac)
        roi = cam_img[roi_y0:, :, :]

        mask = self._make_mask(roi)
        mask = self._clean_mask(mask)
        found = self._find_line(mask)

        cx = cy = None
        if found is not None:
            cx, cy, _area = found
            self.state = self.TRACKING
            self.frames_since_detection = 0
            self.search_frame_counter = 0
            steering = self._steer_towards(cx, image_w)
            throttle = self.throttle_constant
            self.last_cx = cx
            self.last_steering = steering
        else:
            self.frames_since_detection += 1
            # Reset the derivative baseline while not tracking, so the D
            # term doesn't spike from comparing against a stale error once
            # the line is reacquired.
            self.prev_error_norm = None

            if self.frames_since_detection <= self.line_lost_grace_frames:
                self.state = self.GRACE
                steering = self.last_steering
                throttle = self.throttle_constant
            elif self.frames_since_detection <= (
                self.line_lost_grace_frames + self.search_timeout_frames
            ):
                self.state = self.SEARCH
                self.search_frame_counter += 1
                steering = self._search_steering()
                self.last_steering = steering
                throttle = 0.0
            else:
                self.state = self.STOPPED
                steering = 0.0
                self.last_steering = 0.0
                throttle = 0.0

        if self.overlay_debug:
            cam_img = self._draw_overlay(cam_img, mask, roi_y0, cx, cy, steering, throttle)

        return steering, throttle, cam_img

    # ------------------------------------------------------------------
    # Debug overlay
    # ------------------------------------------------------------------
    def _draw_overlay(self, cam_img, mask, roi_y0, cx, cy, steering, throttle):
        img = np.copy(cam_img)
        image_h, image_w = img.shape[:2]

        # Tint the ROI with the mask (green channel) so you can see exactly
        # what the detector is, and isn't, picking up.
        mask_rgb = np.zeros_like(img[roi_y0:, :, :])
        mask_rgb[:, :, 1] = mask
        img[roi_y0:, :, :] = cv2.addWeighted(img[roi_y0:, :, :], 0.6, mask_rgb, 0.4, 0)
        cv2.rectangle(img, (0, roi_y0), (image_w - 1, image_h - 1), (255, 0, 0), 1)

        if cx is not None:
            cv2.drawMarker(img, (int(cx), int(roi_y0 + cy)), (0, 0, 255),
                            markerType=cv2.MARKER_CROSS, markerSize=12, thickness=2)

        for i, text in enumerate((
            f"STATE:{self.state}",
            f"STEER:{steering:.2f} THR:{throttle:.2f}",
        )):
            cv2.putText(img, text, (5, 12 + i * 12), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4, (0, 0, 0), 1)

        return img

    def shutdown(self):
        pass
