"""
CVPilot -- the top-level DonkeyCar Part wired via CV_CONTROLLER_CLASS
(donkeycar/templates/cfg_cv_control.py). Dispatches each frame to one of
two interchangeable strategies based on a runtime MODE toggle:
  - LineFollowStrategy (donkeycar/parts/center_line_follower.py): Stage 1's
    original behavior, unchanged.
  - LaneFollowStrategy (donkeycar/parts/lane_follower.py): Stage 2's new
    lane-center-following behavior, selectable LEFT/RIGHT via a LANE
    toggle (only meaningful in LANE_FOLLOW mode).

Both toggles are driven by donkeycar/parts/lane_toggle_server.py (a small
Flask web page) through the normal declared inputs/outputs mechanism --
see CV_CONTROLLER_INPUTS in cfg_cv_control.py and lane_follower.md's
"how mode/lane state flows from button click to steering output" section.

Constructor stays (pid, cfg) -- this is what lets CVPilot drop straight
into add_cv_controller()'s existing, unmodified call signature in
donkeycar/templates/cv_control.py, the same way CenterLineFollower did
before this refactor.
"""

import logging
import time
from enum import Enum

import cv2

from donkeycar.parts.center_line_follower import LineFollowStrategy
from donkeycar.parts.lane_follower import LaneFollowStrategy
from donkeycar.parts.cv_lane_utils import LaneMode

logger = logging.getLogger(__name__)

DEFAULT_THROTTLE_LOST_MIN = 0.0
DEFAULT_MODE_TRANSITION_RAMP_SEC = 0.3
DEFAULT_OVERLAY_IMAGE = True


class CVMode(str, Enum):
    """Which strategy is currently driving -- orthogonal to LaneMode
    (LEFT/RIGHT), which is *which lane* when in LANE_FOLLOW."""
    LINE_FOLLOW = "line_follow"
    LANE_FOLLOW = "lane_follow"


class CVPilot:
    """
    Dispatcher Part. Owns one LineFollowStrategy and one LaneFollowStrategy
    instance and forwards each frame to whichever is active based on
    self.mode. See the module docstring for why the constructor shape is
    (pid, cfg).
    """

    def __init__(self, pid, cfg, mode=CVMode.LINE_FOLLOW, lane_select=LaneMode.LEFT):
        self._pid = pid  # unused; kept only for add_cv_controller()'s fixed (pid, cfg) call signature

        self.line_strategy = LineFollowStrategy(cfg)
        self.lane_strategy = LaneFollowStrategy(cfg)
        self.lane_strategy.set_lane_select(LaneMode(lane_select))
        self.mode = CVMode(mode)

        # Fail-safe floor used only if a strategy's process() raises --
        # independent from either strategy's own *_THROTTLE_LOST_MIN (used
        # by their internal gap-hold machinery), since this guards a
        # different failure: a CV exception, not a missed detection.
        self.throttle_lost_min = getattr(cfg, 'CV_PILOT_THROTTLE_LOST_MIN', DEFAULT_THROTTLE_LOST_MIN)
        self.mode_transition_ramp_sec = getattr(
            cfg, 'CV_PILOT_MODE_TRANSITION_RAMP_SEC', DEFAULT_MODE_TRANSITION_RAMP_SEC)
        self.overlay_image = getattr(cfg, 'OVERLAY_IMAGE', DEFAULT_OVERLAY_IMAGE)

        self.steering = 0.0
        self.throttle = 0.0
        self._transition_start_time = None
        self._transition_start_steering = 0.0

    def run(self, cam_img, mode=None, lane_select=None):
        """
        inputs (positional, per CV_CONTROLLER_INPUTS order):
          cam_img: RGB numpy frame.
          mode: optional CVMode (or its string value) from the toggle
                server's 'lane/mode' memory key.
          lane_select: optional LaneMode (or string) from 'lane/select'.
        """
        if cam_img is None:
            return self.steering, self.throttle, cam_img

        if mode is not None:
            self._set_mode(CVMode(mode))
        if lane_select is not None and LaneMode(lane_select) != LaneMode.CENTER:
            self.lane_strategy.set_lane_select(LaneMode(lane_select))

        active = self.line_strategy if self.mode == CVMode.LINE_FOLLOW else self.lane_strategy
        try:
            new_steering, self.throttle, cv_img = active.process(cam_img)
        except Exception:
            # A CV bug should never crash the vehicle loop or leave a
            # stale nonzero throttle commanded -- fail safe and keep
            # driving the loop, but log loudly so the bug is discoverable.
            logger.exception("CVPilot: strategy.process() raised, failing safe")
            new_steering, self.throttle, cv_img = 0.0, self.throttle_lost_min, cam_img

        self.steering = self._apply_transition_ramp(new_steering)

        if self.overlay_image:
            cv_img = self._draw_mode_banner(cv_img)

        return self.steering, self.throttle, cv_img

    def _set_mode(self, new_mode):
        if new_mode == self.mode:
            return
        logger.info(f"CVPilot: mode {self.mode.value} -> {new_mode.value}")
        # Begin a short blend from the last commanded steering toward
        # whatever the newly active strategy computes -- switching from
        # frame-center (line-following's target) to an offset lane-center
        # (lane-following's target) is a real step change, not just a
        # derivative discontinuity, and snapping it instantly is jarring.
        self._transition_start_time = time.time()
        self._transition_start_steering = self.steering
        self.mode = new_mode
        # Reset BOTH strategies on every transition, not just the entering
        # one -- the exiting strategy's last_seen_time would otherwise go
        # stale while parked, and resetting both costs nothing (they're
        # just idle floats/timestamps).
        self.line_strategy.reset()
        self.lane_strategy.reset()

    def _apply_transition_ramp(self, new_steering):
        if self._transition_start_time is None or self.mode_transition_ramp_sec <= 0:
            return new_steering
        elapsed = time.time() - self._transition_start_time
        if elapsed >= self.mode_transition_ramp_sec:
            self._transition_start_time = None
            return new_steering
        t = elapsed / self.mode_transition_ramp_sec
        return (1 - t) * self._transition_start_steering + t * new_steering

    def _draw_mode_banner(self, cv_img):
        """One extra line burned onto whatever the active strategy already
        overlaid, so the MJPEG feed always shows which mode/lane is
        currently driving."""
        if cv_img is None:
            return cv_img
        label = f"MODE:{self.mode.value.upper()}"
        if self.mode == CVMode.LANE_FOLLOW:
            label += f" ({self.lane_strategy.lane_select.value.upper()})"
        cv2.putText(cv_img, label, (10, cv_img.shape[0] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)
        return cv_img
