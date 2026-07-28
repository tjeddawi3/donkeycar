"""
CVPilot — the DonkeyCar part that fills the standard autopilot slot.

Wiring (see README.md for the exact manage.py edit):

    V.add(CVPilot(cfg, frame_buffer=cv_frame_buffer),
          inputs=['cam/image_array', 'cam/timestamp', 'cv/strategy', 'cv/lane'],
          outputs=['pilot/angle', 'pilot/throttle', 'cv/image_array'],
          run_condition='run_pilot')

SAFETY CONTRACT (this is the part the vehicle loop calls, so it must never
take the loop down — donkeycar's Vehicle.update_parts() has no try/except,
meaning ANY exception raised here kills the whole car):

  * __init__ may raise (that's the fail-loud startup check, before driving).
  * run() NEVER raises: the entire body is wrapped, and any internal error
    returns (0.0, 0.0, error_overlay) — a safe stop, not a crash.
  * run() NEVER returns None (donkeycar's Memory would silently keep stale
    values); it always returns a full 3-tuple.
  * A frozen camera (thread died, cable pulled) is detected via the frame
    timestamp and also produces a safe stop instead of steering on a stale
    image forever.
"""

import logging
import time

import cv2
import numpy as np

from donkeycar.parts.cv_pilot.tuning import CVSettings
from donkeycar.parts.cv_pilot.strategies import LineFollowStrategy, LaneFollowStrategy

logger = logging.getLogger(__name__)


class CVPilot:
    def __init__(self, cfg, frame_buffer=None):
        """
        cfg          - the DonkeyCar config object (myconfig.py overrides
                       are read here via CVSettings.from_cfg).
        frame_buffer - optional SharedFrameBuffer; when given, the pilot
                       writes its annotated overlay + state string there so
                       the Flask page can display them.
        """
        self.settings = CVSettings.from_cfg(cfg)
        self.frame_buffer = frame_buffer
        self.strategies = {
            'line': LineFollowStrategy(self.settings),
            'lane': LaneFollowStrategy(self.settings),
        }
        self.active_name = None
        # Remember the last frame shape so error overlays match the stream
        # size even when the current frame is unusable.
        self._last_shape = (240, 426, 3)
        self._last_log_ts = 0.0
        logger.info('CVPilot ready (strategies: %s)', list(self.strategies))

    def run(self, cam_img, cam_ts, strategy_name, lane):
        """One vehicle-loop tick. Returns (pilot_angle, pilot_throttle, overlay)."""
        try:
            # --- camera sanity -------------------------------------------------
            if cam_img is None:
                return self._safe_stop('NO CAMERA FRAME')
            self._last_shape = cam_img.shape

            # Staleness: cam_ts is time.monotonic() of the newest frame.  If it
            # stops advancing the camera thread is dead — do not steer on a
            # frozen image.  (cam_ts may be None if a non-cv_pilot camera part
            # is in use; then we skip the check rather than refuse to drive.)
            if cam_ts is not None and \
                    (time.monotonic() - cam_ts) > self.settings.CV_STALE_FRAME_SEC:
                return self._safe_stop('STALE FRAME - camera stalled?')

            # --- strategy selection (from the Flask page toggles) -------------
            name = strategy_name if strategy_name in self.strategies else 'line'
            strategy = self.strategies[name]
            if name != self.active_name:
                # Fresh controller/gap/gate state so the incoming strategy
                # doesn't act on the outgoing one's history.
                strategy.reset()
                self.active_name = name

            lane = lane if lane in ('left', 'center', 'right') else 'center'

            # --- the actual vision pipeline -----------------------------------
            steering, throttle, overlay = strategy.process(cam_img, lane)

            self._publish(overlay, f'{name}/{lane}')
            return float(steering), float(throttle), overlay

        except Exception:
            # Never let an exception reach the vehicle loop: log it (rate
            # limited so a persistent fault can't flood the console at 20 Hz)
            # and output a safe stop.
            now = time.monotonic()
            if now - self._last_log_ts > 1.0:
                self._last_log_ts = now
                logger.exception('CVPilot.run failed; outputting safe stop')
            return self._safe_stop('CV ERROR - see log')

    # ----------------------------------------------------------------------
    def _safe_stop(self, reason):
        """(0, 0) output plus a status overlay explaining why."""
        overlay = np.zeros(self._last_shape, dtype=np.uint8)
        cv2.putText(overlay, reason, (10, self._last_shape[0] // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
        self._publish(overlay, f'stopped: {reason}')
        return 0.0, 0.0, overlay

    def _publish(self, overlay, state):
        """Push overlay + state to the shared buffer for the Flask page."""
        if self.frame_buffer is not None:
            try:
                self.frame_buffer.set_overlay(overlay, time.monotonic())
                self.frame_buffer.set_pilot_state(state)
            except Exception:
                # The stream is cosmetic; never let it affect driving.
                pass

    def shutdown(self):
        pass
