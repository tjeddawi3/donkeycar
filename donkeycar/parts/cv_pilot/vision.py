"""
Shared vision helpers for the cv_pilot strategies.

Everything in this module is a PURE function or a small state machine over
numpy arrays — no hardware, no threads, no DonkeyCar imports.  That keeps it
unit-testable on any machine with just `cv2` and `numpy`.

COLOR-SPACE WARNING (read this before touching any mask):
    Frames from OakDRgbCamera are RGB (the camera sets RGB order on-device).
    OpenCV's default is BGR, so every HSV conversion in this package MUST use
    cv2.COLOR_RGB2HSV — using COLOR_BGR2HSV on an RGB frame silently swaps
    red and blue and the teal mask will match the wrong colors.
"""

import cv2
import numpy as np


# ----------------------------------------------------------------------------
# ROI cropping
# ----------------------------------------------------------------------------

def crop_roi(img, top_frac, bottom_frac, left_frac, right_frac):
    """Crop a rectangular region of interest expressed as FRACTIONS of the
    frame size (so the same settings work at any resolution).

    Returns (roi, (x0, y0, x1, y1)) where the bounds are pixel coordinates
    in the original frame — the overlay drawing uses them to show the ROI box
    and to map ROI-local detections back onto the full frame.
    """
    h, w = img.shape[:2]
    y0, y1 = int(h * top_frac), int(h * bottom_frac)
    x0, x1 = int(w * left_frac), int(w * right_frac)
    # Guarantee at least a 1-pixel-tall/wide crop so downstream math never
    # sees an empty array, even with degenerate settings.
    y1 = max(y1, y0 + 1)
    x1 = max(x1, x0 + 1)
    return img[y0:y1, x0:x1], (x0, y0, x1, y1)


# ----------------------------------------------------------------------------
# Color masking and cleanup
# ----------------------------------------------------------------------------

def mask_hsv(hsv, low, high):
    """Binary mask of pixels inside an HSV box: low <= (H,S,V) <= high.

    `hsv` must already be an HSV image (see the color-space warning above).
    Returns a uint8 mask, 255 where the color matches, 0 elsewhere.
    """
    return cv2.inRange(hsv, np.array(low, dtype=np.uint8),
                       np.array(high, dtype=np.uint8))


def clean_mask(mask, kernel_px):
    """Morphological cleanup: OPEN then CLOSE with an elliptical kernel.

    - OPEN (erode then dilate) deletes speckles smaller than the kernel —
      this is what kills leaf-texture noise that survives the color mask.
    - CLOSE (dilate then erode) fills small holes inside a blob, healing a
      tape segment that the mask matched only patchily.
    """
    if kernel_px <= 1:
        return mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_px, kernel_px))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


# ----------------------------------------------------------------------------
# Blob (contour) filtering
# ----------------------------------------------------------------------------

def filter_contours(mask, min_area_frac, max_area_frac, max_aspect):
    """Find blobs in a binary mask and keep only tape-shaped ones.

    Rejection rules (each catches a different kind of foliage leak):
      * area < min_area_frac * ROI area   -> speckle / distant leaves
      * area > max_area_frac * ROI area   -> a huge blob (a bush) is not tape
      * bounding box wider than `max_aspect` times its height -> a horizontal
        smear along the ROI top edge is vegetation, not tape seen ahead

    Returns the surviving contours (possibly an empty list).
    """
    roi_area = mask.shape[0] * mask.shape[1]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    kept = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area_frac * roi_area:
            continue
        if area > max_area_frac * roi_area:
            continue
        _, _, bw, bh = cv2.boundingRect(c)
        if bh > 0 and (bw / bh) > max_aspect:
            continue
        kept.append(c)
    return kept


def largest_centroid(contours):
    """Centroid (cx, cy) of the largest contour, or None if the list is empty.

    The centroid comes from image moments: m10/m00 is the average x of all
    pixels inside the contour — i.e. where the tape is, horizontally.
    """
    if not contours:
        return None
    biggest = max(contours, key=cv2.contourArea)
    m = cv2.moments(biggest)
    if m['m00'] <= 0:
        return None
    return (m['m10'] / m['m00'], m['m01'] / m['m00'])


# ----------------------------------------------------------------------------
# Offset math
# ----------------------------------------------------------------------------

def normalized_offset(x, width):
    """Map a horizontal pixel position to [-1, +1] around the image center.

    -1 = far left edge, 0 = dead center, +1 = far right edge.  This is the
    single number the steering controller works with, and it is resolution-
    independent (426 px wide or 4056 px wide gives the same offset).
    """
    half = width / 2.0
    return (x - half) / half


# ----------------------------------------------------------------------------
# Column histogram (stage 2: locating thin white boundary tape)
# ----------------------------------------------------------------------------

def smoothed_column_histogram(mask, smooth_px):
    """Sum each column of a binary mask, then box-smooth the resulting curve.

    For thin, possibly broken boundary tape this is more stable than contour
    centroids: even a partially occluded line still piles up mass in its
    columns.  Returns a float array of length mask-width (units: pixels of
    mask coverage per column, smoothed).
    """
    col_sum = (mask > 0).sum(axis=0).astype(np.float32)
    if smooth_px > 1:
        kernel = np.ones(smooth_px, dtype=np.float32) / smooth_px
        col_sum = np.convolve(col_sum, kernel, mode='same')
    return col_sum


def histogram_peak(hist, x_start, x_end, min_mass):
    """Position of the strongest column in hist[x_start:x_end], or None if
    its (smoothed) mass is below `min_mass`.  Used per half-ROI to find the
    left and right white boundaries independently."""
    x_start = max(0, int(x_start))
    x_end = min(len(hist), int(x_end))
    if x_end <= x_start:
        return None
    window = hist[x_start:x_end]
    peak = int(np.argmax(window))
    if window[peak] < min_mass:
        return None
    return x_start + peak


# ----------------------------------------------------------------------------
# Steering controller
# ----------------------------------------------------------------------------

class PDController:
    """Proportional(-derivative) steering from a normalized offset.

        steering = clamp(kp * offset + kd * (offset - previous_offset), -1, 1)

    The P term steers toward the target; the small D term damps the
    correction as the offset shrinks, reducing side-to-side weaving.
    Set kd=0 for a pure proportional controller.
    """

    def __init__(self, kp, kd=0.0, out_min=-1.0, out_max=1.0):
        self.kp = kp
        self.kd = kd
        self.out_min = out_min
        self.out_max = out_max
        self._prev_offset = None

    def step(self, offset):
        d = 0.0
        if self._prev_offset is not None:
            d = offset - self._prev_offset
        self._prev_offset = offset
        steering = self.kp * offset + self.kd * d
        return max(self.out_min, min(self.out_max, steering))

    def reset(self):
        """Forget the previous offset (call when the strategy is swapped in,
        so a stale derivative doesn't kick the steering)."""
        self._prev_offset = None


# ----------------------------------------------------------------------------
# Gap handling
# ----------------------------------------------------------------------------

class GapHold:
    """State machine for the intermittent center tape.

    The tape is discontinuous BY DESIGN, so "nothing detected this frame" is
    normal driving, not an error.  Behavior:

      TRACKING  - a detection this frame: pass steering/throttle through and
                  remember them.
      HOLDING   - no detection for <= hold_frames: keep driving with the
                  remembered steering/throttle (coast through the gap).
      STOPPING  - still nothing: ramp throttle linearly to 0 over
                  decay_frames while holding steering.
      STOPPED   - throttle 0, steering held.  Any new detection instantly
                  returns to TRACKING.
    """

    def __init__(self, hold_frames, decay_frames):
        self.hold_frames = hold_frames
        self.decay_frames = decay_frames
        self._missed = 0
        self._held_steering = 0.0
        self._held_throttle = 0.0

    def update(self, detected, steering=None, throttle=None):
        """Feed one frame's result. Returns (steering, throttle, state)."""
        if detected:
            self._missed = 0
            self._held_steering = steering
            self._held_throttle = throttle
            return steering, throttle, 'TRACKING'

        self._missed += 1
        if self._missed <= self.hold_frames:
            return self._held_steering, self._held_throttle, 'HOLDING'

        past_hold = self._missed - self.hold_frames
        if past_hold <= self.decay_frames and self.decay_frames > 0:
            # Linear ramp: full held throttle -> 0 across decay_frames.
            scale = 1.0 - past_hold / float(self.decay_frames)
            return self._held_steering, self._held_throttle * scale, 'STOPPING'

        return self._held_steering, 0.0, 'STOPPED'

    def reset(self):
        self._missed = 0
        self._held_steering = 0.0
        self._held_throttle = 0.0


# ----------------------------------------------------------------------------
# Frame-to-frame plausibility
# ----------------------------------------------------------------------------

class PlausibilityGate:
    """Reject detections that jump implausibly far from the last accepted one.

    A real tape line moves smoothly across consecutive frames; a bush at the
    frame edge that suddenly wins the mask produces a large jump.  Such a
    jump is rejected (treated as "no detection", which the GapHold absorbs)
    — but only for `reject_frames` in a row, after which we accept whatever
    is there so the pipeline can re-acquire after a genuinely large change.
    """

    def __init__(self, max_jump, reject_frames):
        self.max_jump = max_jump
        self.reject_frames = reject_frames
        self._last_accepted = None
        self._rejections = 0

    def update(self, offset):
        """Feed a raw offset (or None). Returns the accepted offset or None."""
        if offset is None:
            # Nothing detected: not a rejection, just a gap.
            return None
        if (self._last_accepted is not None
                and abs(offset - self._last_accepted) > self.max_jump
                and self._rejections < self.reject_frames):
            self._rejections += 1
            return None
        self._rejections = 0
        self._last_accepted = offset
        return offset

    def reset(self):
        self._last_accepted = None
        self._rejections = 0
