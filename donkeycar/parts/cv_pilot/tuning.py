"""
##############################################################################
#  CV PILOT — ALL TUNABLE CONSTANTS LIVE HERE (and only here)
##############################################################################

Every threshold used by the vision pipeline is a named field of CVSettings.
The values below are the DEFAULTS; to tune the car you override any of them
in your car app's `myconfig.py` using the SAME UPPERCASE NAME, e.g.:

    CV_ROI_TOP_FRAC = 0.55
    CV_LINE_HSV_LOW = (85, 90, 60)

`CVSettings.from_cfg(cfg)` picks up any override present in the config and
falls back to the default here — so the car always boots even if myconfig.py
omits some (or all) of these keys.

There are NO magic numbers anywhere else in the pipeline: if you want to
change behavior on the track, this file tells you the knob's name and what
it does, and myconfig.py is where you turn it.
"""

from dataclasses import dataclass, fields


@dataclass
class CVSettings:
    # ------------------------------------------------------------------
    # ROI (region of interest) — fractions of the frame, NOT pixels.
    # The crop keeps rows [TOP_FRAC*H : BOTTOM_FRAC*H] and columns
    # [LEFT_FRAC*W : RIGHT_FRAC*W].  A tight lower-frame ROI is the #1
    # defense against horizon foliage.       TUNING PRIORITY: TOP = HIGH
    # ------------------------------------------------------------------
    CV_ROI_TOP_FRAC: float = 0.60      # 0.60 = keep the bottom 40% of the frame
    CV_ROI_BOTTOM_FRAC: float = 1.00
    CV_ROI_LEFT_FRAC: float = 0.00
    CV_ROI_RIGHT_FRAC: float = 1.00

    # ------------------------------------------------------------------
    # Color masks (OpenCV HSV: H in 0..179, S and V in 0..255).
    # Teal/greenish-blue tape sits around H 85-100 (pure cyan = 90).
    # Foliage green is H ~35-75 and LOW SATURATION outdoors; white tape
    # is low saturation at any hue.  So the S >= 80 floor rejects both
    # washed-out foliage and white, and the hue band does the rest.
    # If grass leaks into the mask, RAISE the low hue (80 -> 85) first.
    #                                        TUNING PRIORITY: HIGH
    # ------------------------------------------------------------------
    CV_LINE_HSV_LOW: tuple = (80, 80, 60)     # (H, S, V) lower bound, teal tape
    CV_LINE_HSV_HIGH: tuple = (105, 255, 255)  # (H, S, V) upper bound, teal tape

    # White boundary tape (stage 2): any hue, LOW saturation, HIGH value.
    CV_WHITE_HSV_LOW: tuple = (0, 0, 180)
    CV_WHITE_HSV_HIGH: tuple = (179, 60, 255)

    # ------------------------------------------------------------------
    # Mask cleanup & blob filtering
    # ------------------------------------------------------------------
    CV_MORPH_KERNEL_PX: int = 5          # open/close kernel diameter (speckle removal)
    CV_MIN_CONTOUR_AREA_FRAC: float = 0.0015  # min blob area as fraction of ROI area
    CV_MAX_CONTOUR_AREA_FRAC: float = 0.25    # bigger than this = not tape
    CV_MAX_ASPECT: float = 6.0           # reject blobs wider than 6x their height
                                         # (a wide smear across the ROI = vegetation)

    # ------------------------------------------------------------------
    # Steering controller: steering = clamp(KP*offset + KD*d(offset), -1, 1)
    # offset is the target's horizontal distance from frame center in [-1, 1].
    #                                        TUNING PRIORITY: KP = HIGH
    # ------------------------------------------------------------------
    CV_STEERING_KP: float = 1.5
    CV_STEERING_KD: float = 0.2          # per-frame damping; 0.0 disables

    # Constant throttle while tracking.      TUNING PRIORITY: HIGH
    CV_THROTTLE: float = 0.18

    # ------------------------------------------------------------------
    # Gap handling — the center tape is INTERMITTENT by design, so losing
    # it briefly is normal, never an error.  On no-detection we hold the
    # last steering for HOLD frames, then ramp throttle to 0 over DECAY
    # frames (steering still held), then stop.  At 20 Hz, 15 frames=0.75s.
    # ------------------------------------------------------------------
    CV_GAP_HOLD_FRAMES: int = 15
    CV_GAP_DECAY_FRAMES: int = 10

    # ------------------------------------------------------------------
    # Frame-to-frame plausibility — a real tape line cannot teleport.
    # A detection whose offset jumps more than MAX_JUMP from the last
    # accepted one is rejected (treated as "no detection"), for at most
    # REJECT_FRAMES in a row; after that we accept unconditionally so the
    # pipeline can re-acquire after a genuine large change.
    # ------------------------------------------------------------------
    CV_MAX_OFFSET_JUMP: float = 0.5
    CV_PLAUSIBILITY_REJECT_FRAMES: int = 5

    # ------------------------------------------------------------------
    # Safety: if the newest camera frame is older than this, the camera
    # thread has died or stalled — output zero steering/throttle rather
    # than steering on a frozen image.
    # ------------------------------------------------------------------
    CV_STALE_FRAME_SEC: float = 0.5

    # ------------------------------------------------------------------
    # Stage 2 (lane following) constants
    # ------------------------------------------------------------------
    CV_HIST_SMOOTH_PX: int = 15          # column-histogram box smoothing width
    CV_MIN_BOUNDARY_MASS_FRAC: float = 0.002  # min white mass to accept a boundary peak
    CV_LANE_WIDTH_FRAC: float = 0.35     # seed: lane width / ROI width  (PRIORITY: HIGH
                                         # until the EMA auto-calibration takes over)
    CV_LANE_WIDTH_EMA_ALPHA: float = 0.05     # auto-calibration rate
    CV_LOW_CONF_MAX_FRAMES: int = 10     # max frames to trust the far-side-boundary
                                         # fallback before treating it as no detection

    @classmethod
    def from_cfg(cls, cfg):
        """Build settings from a DonkeyCar config object.

        Any field present on cfg (i.e. set in myconfig.py / config.py with
        the same uppercase name) overrides the default declared above.
        """
        overrides = {}
        for f in fields(cls):
            overrides[f.name] = getattr(cfg, f.name, f.default)
        return cls(**overrides)
