"""
Driving strategies for the cv_pilot.

A strategy turns one camera frame into (steering, throttle, overlay_image)
via the common interface:

    strategy.process(frame_rgb, lane) -> (steering, throttle, overlay_rgb)

`StrategyBase.process()` is a TEMPLATE METHOD: it owns the pipeline skeleton
that both stages share —

    1. crop the ROI            (fractional bounds; excludes horizon foliage)
    2. convert ROI to HSV      (COLOR_RGB2HSV — frames are RGB!)
    3. _detect_offset(...)     <- the ONLY step subclasses implement
    4. plausibility gate       (reject teleporting detections)
    5. gap-hold state machine  (intermittent tape is normal, not an error)
    6. PD steering controller  (offset -> steering), constant throttle
    7. draw the debug overlay

Stage 1 subclass: LineFollowStrategy  (follow the teal center tape)
Stage 2 subclass: LaneFollowStrategy  (white boundaries + teal divider;
                  currently a safe stub that follows the center tape until
                  stage 2 is implemented)
"""

import cv2
import numpy as np

from donkeycar.parts.cv_pilot import vision


class StrategyBase:
    """Shared pipeline skeleton. Subclasses implement _detect_offset()."""

    name = 'base'
    # Extra text shown in the overlay HUD (used by the stage-2 stub to make
    # clear it is not the real lane follower yet).
    hud_note = ''

    def __init__(self, settings):
        self.settings = settings
        self.controller = vision.PDController(kp=settings.CV_STEERING_KP,
                                              kd=settings.CV_STEERING_KD)
        self.gap_hold = vision.GapHold(settings.CV_GAP_HOLD_FRAMES,
                                       settings.CV_GAP_DECAY_FRAMES)
        self.gate = vision.PlausibilityGate(settings.CV_MAX_OFFSET_JUMP,
                                            settings.CV_PLAUSIBILITY_REJECT_FRAMES)

    def reset(self):
        """Clear controller / gap / gate state.  CVPilot calls this when this
        strategy is swapped in, so no stale state kicks the steering."""
        self.controller.reset()
        self.gap_hold.reset()
        self.gate.reset()

    # ------------------------------------------------------------------
    # The subclass hook
    # ------------------------------------------------------------------
    def _detect_offset(self, roi_rgb, roi_hsv, lane):
        """Find the steering target in the ROI.

        Returns (offset, debug):
          offset - horizontal position of the target in [-1, +1] around the
                   ROI center, or None if nothing trustworthy was found
                   (a tape gap — the caller's gap-hold absorbs it).
          debug  - dict for the overlay, may contain:
                   'mask' (binary ROI mask), 'target' ((x, y) in ROI pixels)
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # The shared pipeline
    # ------------------------------------------------------------------
    def process(self, frame_rgb, lane='center'):
        """Run the full pipeline on one RGB frame.

        Returns (steering, throttle, overlay_rgb).  Never raises on a valid
        image; steering/throttle are always floats in [-1, 1] / [0, 1].
        """
        s = self.settings

        # 1. ROI crop: only look at the road surface directly ahead.
        roi, roi_bounds = vision.crop_roi(frame_rgb,
                                          s.CV_ROI_TOP_FRAC, s.CV_ROI_BOTTOM_FRAC,
                                          s.CV_ROI_LEFT_FRAC, s.CV_ROI_RIGHT_FRAC)

        # 2. HSV conversion.  The frame is RGB (set on the camera itself),
        #    so this MUST be COLOR_RGB2HSV, not BGR2HSV.
        roi_hsv = cv2.cvtColor(roi, cv2.COLOR_RGB2HSV)

        # 3. Strategy-specific detection.
        raw_offset, debug = self._detect_offset(roi, roi_hsv, lane)

        # 4. Plausibility: a real line can't teleport between frames.
        offset = self.gate.update(raw_offset)

        # 5 + 6. Controller on detection; gap-hold otherwise.
        if offset is not None:
            steering = self.controller.step(offset)
            throttle = s.CV_THROTTLE
            steering, throttle, state = self.gap_hold.update(True, steering, throttle)
        else:
            steering, throttle, state = self.gap_hold.update(False)

        # 7. Debug overlay for the web UIs.
        overlay = self._draw_overlay(frame_rgb, roi_bounds, debug, lane,
                                     offset, steering, throttle, state)
        return steering, throttle, overlay

    # ------------------------------------------------------------------
    # Overlay drawing (shared)
    # ------------------------------------------------------------------
    def _draw_overlay(self, frame_rgb, roi_bounds, debug, lane,
                      offset, steering, throttle, state):
        """Annotated copy of the frame: ROI box, mask tint, target dot, HUD."""
        overlay = frame_rgb.copy()
        x0, y0, x1, y1 = roi_bounds

        # ROI rectangle (yellow).
        cv2.rectangle(overlay, (x0, y0), (x1 - 1, y1 - 1), (255, 255, 0), 1)

        # Tint the detection mask magenta inside the ROI so a human can see
        # exactly which pixels the color threshold matched.
        mask = debug.get('mask') if debug else None
        if mask is not None:
            roi_view = overlay[y0:y1, x0:x1]
            tinted = roi_view.copy()
            tinted[mask > 0] = (255, 0, 255)
            overlay[y0:y1, x0:x1] = cv2.addWeighted(roi_view, 0.5, tinted, 0.5, 0)

        # Vertical line at frame center = where offset 0 is.
        cx_frame = overlay.shape[1] // 2
        cv2.line(overlay, (cx_frame, y0), (cx_frame, y1 - 1), (255, 255, 255), 1)

        # Detected target point (green dot), mapped from ROI to frame coords.
        target = debug.get('target') if debug else None
        if target is not None:
            tx, ty = int(target[0]) + x0, int(target[1]) + y0
            cv2.circle(overlay, (tx, ty), 5, (0, 255, 0), -1)

        # HUD text: strategy | lane | state | numbers.
        off_txt = f'{offset:+.2f}' if offset is not None else ' -- '
        hud = (f'{self.name.upper()} | {lane.upper()} | {state} | '
               f'off={off_txt} str={steering:+.2f} thr={throttle:.2f}')
        cv2.putText(overlay, hud, (4, 14), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (255, 255, 0), 1, cv2.LINE_AA)
        if self.hud_note:
            cv2.putText(overlay, self.hud_note, (4, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38, (0, 165, 255), 1, cv2.LINE_AA)
        return overlay


class LineFollowStrategy(StrategyBase):
    """STAGE 1: follow the (intermittent) greenish-blue center tape.

    Detection = teal HSV mask -> morphological cleanup -> tape-shaped blob
    filter -> centroid of the largest blob -> normalized horizontal offset.
    The `lane` argument is accepted (shared interface) but ignored: stage 1
    always behaves as CENTER.
    """

    name = 'line'

    def _detect_offset(self, roi_rgb, roi_hsv, lane):
        s = self.settings

        # Teal tape mask: hue band separates tape from foliage green, the
        # saturation floor rejects washed-out foliage and all whites.
        mask = vision.mask_hsv(roi_hsv, s.CV_LINE_HSV_LOW, s.CV_LINE_HSV_HIGH)
        mask = vision.clean_mask(mask, s.CV_MORPH_KERNEL_PX)

        # Keep only tape-shaped blobs (area + aspect filters kill foliage).
        contours = vision.filter_contours(mask,
                                          s.CV_MIN_CONTOUR_AREA_FRAC,
                                          s.CV_MAX_CONTOUR_AREA_FRAC,
                                          s.CV_MAX_ASPECT)
        centroid = vision.largest_centroid(contours)

        debug = {'mask': mask}
        if centroid is None:
            return None, debug          # tape gap — normal, gap-hold handles it

        debug['target'] = centroid
        offset = vision.normalized_offset(centroid[0], mask.shape[1])
        return offset, debug


class LaneFollowStrategy(LineFollowStrategy):
    """STAGE 2 PLACEHOLDER — safe stub until lane following is implemented.

    The web page can already toggle to LANE mode in stage 1; to keep that
    safe, this stub inherits the stage-1 center-tape behavior and says so on
    the overlay.  Stage 2 replaces this class with the real implementation:
    white-boundary detection (column histogram), teal divider, lane-center
    target with LEFT/RIGHT shift, and the single-visible-boundary fallback
    chain — reusing the StrategyBase skeleton unchanged.
    """

    name = 'lane'
    hud_note = 'stage 2 pending: following center tape'
