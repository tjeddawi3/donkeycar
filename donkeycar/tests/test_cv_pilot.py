"""
Unit tests for donkeycar.parts.cv_pilot — no hardware required.

These run on any machine with numpy + opencv (no depthai, no flask): they
exercise the pure vision helpers, the line-following strategy on synthetic
frames, the gap-hold / plausibility state machines, and CVPilot's
never-crash safety contract.

Synthetic frames are RGB (like the real camera output).  Colors:
  TEAL_RGB  ~ HSV(92, 218, 210)  -> inside the teal tape band
  GRASS_RGB ~ HSV(52, 170, 120)  -> foliage green, outside the hue band
"""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from donkeycar.parts.cv_pilot import vision
from donkeycar.parts.cv_pilot.tuning import CVSettings
from donkeycar.parts.cv_pilot.strategies import (LineFollowStrategy,
                                                 LaneFollowStrategy)
from donkeycar.parts.cv_pilot.pilot import CVPilot

W, H = 426, 240
TEAL_RGB = (30, 200, 210)
GRASS_RGB = (60, 120, 40)


def make_frame(stripe_x=None, stripe_w=14, color=TEAL_RGB):
    """Grey RGB frame with an optional full-height vertical stripe."""
    frame = np.full((H, W, 3), 90, dtype=np.uint8)
    if stripe_x is not None:
        x0 = max(0, stripe_x - stripe_w // 2)
        frame[:, x0:x0 + stripe_w] = color
    return frame


def settings(**overrides):
    return CVSettings.from_cfg(SimpleNamespace(**overrides))


# ---------------------------------------------------------------------------
# tuning.py
# ---------------------------------------------------------------------------

def test_settings_defaults_and_overrides():
    s = CVSettings.from_cfg(object())          # cfg with nothing set
    assert s.CV_STEERING_KP == 1.5
    assert s.CV_LINE_HSV_LOW == (80, 80, 60)

    s = settings(CV_STEERING_KP=2.5, CV_GAP_HOLD_FRAMES=3)
    assert s.CV_STEERING_KP == 2.5
    assert s.CV_GAP_HOLD_FRAMES == 3
    assert s.CV_THROTTLE == 0.18               # untouched default


# ---------------------------------------------------------------------------
# vision.py pure helpers
# ---------------------------------------------------------------------------

def test_crop_roi_fractions():
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    roi, (x0, y0, x1, y1) = vision.crop_roi(img, 0.6, 1.0, 0.0, 1.0)
    assert (y0, y1, x0, x1) == (60, 100, 0, 200)
    assert roi.shape == (40, 200, 3)


def test_normalized_offset():
    assert vision.normalized_offset(213, 426) == 0.0
    assert vision.normalized_offset(426, 426) == 1.0
    assert vision.normalized_offset(0, 426) == -1.0


def test_pd_controller_clamps():
    pd = vision.PDController(kp=10.0)
    assert pd.step(0.5) == 1.0
    assert pd.step(-0.9) == -1.0


def test_pd_controller_derivative_damps():
    pd = vision.PDController(kp=1.0, kd=1.0)
    pd.step(0.4)
    # Offset shrinking 0.4 -> 0.2: D term (-0.2) opposes the P term (0.2).
    assert pd.step(0.2) == pytest.approx(0.0)


def test_gap_hold_state_machine():
    gh = vision.GapHold(hold_frames=2, decay_frames=2)
    assert gh.update(True, 0.5, 0.2) == (0.5, 0.2, 'TRACKING')
    assert gh.update(False) == (0.5, 0.2, 'HOLDING')
    assert gh.update(False) == (0.5, 0.2, 'HOLDING')
    s, t, state = gh.update(False)             # decay frame 1 of 2
    assert (s, state) == (0.5, 'STOPPING') and t == pytest.approx(0.1)
    s, t, state = gh.update(False)             # decay frame 2 of 2
    assert (state, t) == ('STOPPING', pytest.approx(0.0))
    assert gh.update(False) == (0.5, 0.0, 'STOPPED')
    # Recovery is instant.
    assert gh.update(True, -0.1, 0.2) == (-0.1, 0.2, 'TRACKING')


def test_plausibility_gate_rejects_jumps_then_reacquires():
    gate = vision.PlausibilityGate(max_jump=0.5, reject_frames=2)
    assert gate.update(0.0) == 0.0
    assert gate.update(0.9) is None            # implausible jump, rejection 1
    assert gate.update(0.9) is None            # rejection 2
    assert gate.update(0.9) == 0.9             # budget spent -> re-acquire
    assert gate.update(None) is None           # a gap is not a rejection
    assert gate.update(0.85) == 0.85


def test_column_histogram_finds_two_bars():
    mask = np.zeros((50, 200), dtype=np.uint8)
    mask[:, 20:26] = 255
    mask[:, 170:176] = 255
    hist = vision.smoothed_column_histogram(mask, smooth_px=5)
    left = vision.histogram_peak(hist, 0, 100, min_mass=1.0)
    right = vision.histogram_peak(hist, 100, 200, min_mass=1.0)
    assert left is not None and 18 <= left <= 28
    assert right is not None and 168 <= right <= 178
    # An empty window reports no boundary rather than a bogus peak.
    assert vision.histogram_peak(hist, 50, 150, min_mass=1.0) is None


# ---------------------------------------------------------------------------
# LineFollowStrategy on synthetic frames
# ---------------------------------------------------------------------------

def test_line_strategy_steers_toward_stripe():
    strat = LineFollowStrategy(settings())
    # Stripe right of center -> positive offset -> steer right (positive).
    steering, throttle, overlay = strat.process(make_frame(stripe_x=320))
    assert steering > 0.2
    assert throttle == pytest.approx(0.18)
    assert overlay.shape == (H, W, 3)

    # Stripe left of center -> steer left, roughly mirrored.
    strat = LineFollowStrategy(settings())
    steering_l, _, _ = strat.process(make_frame(stripe_x=106))
    assert steering_l < -0.2


def test_line_strategy_centered_stripe_small_steering():
    strat = LineFollowStrategy(settings())
    steering, _, _ = strat.process(make_frame(stripe_x=W // 2))
    assert abs(steering) < 0.1


def test_line_strategy_gap_hold_then_stop():
    strat = LineFollowStrategy(settings(CV_GAP_HOLD_FRAMES=3,
                                        CV_GAP_DECAY_FRAMES=2))
    tracked_steering, tracked_throttle, _ = strat.process(make_frame(stripe_x=320))
    blank = make_frame(None)

    # Hold phase: steering and throttle stay exactly as tracked.
    for _ in range(3):
        s, t, _ = strat.process(blank)
        assert s == pytest.approx(tracked_steering)
        assert t == pytest.approx(tracked_throttle)

    # Decay phase: throttle ramps down while steering is still held.
    s, t, _ = strat.process(blank)
    assert s == pytest.approx(tracked_steering)
    assert t == pytest.approx(tracked_throttle * 0.5)
    _, t, _ = strat.process(blank)
    assert t == pytest.approx(0.0)

    # Stopped, then instant recovery when the tape reappears.
    _, t, _ = strat.process(blank)
    assert t == 0.0
    s, t, _ = strat.process(make_frame(stripe_x=320))
    assert t == pytest.approx(tracked_throttle)
    assert s == pytest.approx(tracked_steering)


def test_foliage_green_is_rejected_by_hue():
    # A saturated grass-green stripe must NOT be detected as tape.
    strat = LineFollowStrategy(settings())
    s, t, _ = strat.process(make_frame(stripe_x=320, color=GRASS_RGB))
    assert (s, t) == (0.0, 0.0)                # nothing ever tracked -> stopped/held at 0


def test_teal_speckle_is_rejected_by_area():
    # Tiny scattered teal dots (leaf-glint sized) fail the min-area filter.
    frame = np.full((H, W, 3), 90, dtype=np.uint8)
    rng = np.random.default_rng(42)
    ys = rng.integers(int(H * 0.62), H - 1, size=40)
    xs = rng.integers(0, W - 1, size=40)
    for y, x in zip(ys, xs):
        frame[y:y + 1, x:x + 1] = TEAL_RGB
    strat = LineFollowStrategy(settings())
    s, t, _ = strat.process(frame)
    assert (s, t) == (0.0, 0.0)


def test_lane_stub_is_safe_and_named():
    # Stage-1 stub: LANE mode must behave like center-tape following.
    strat = LaneFollowStrategy(settings())
    assert strat.name == 'lane'
    steering, throttle, overlay = strat.process(make_frame(stripe_x=320),
                                                lane='right')
    assert steering > 0.2 and throttle == pytest.approx(0.18)
    assert overlay.shape == (H, W, 3)


# ---------------------------------------------------------------------------
# CVPilot safety contract
# ---------------------------------------------------------------------------

def test_cvpilot_none_frame_is_safe_stop():
    pilot = CVPilot(object())
    angle, throttle, overlay = pilot.run(None, None, 'line', 'center')
    assert (angle, throttle) == (0.0, 0.0)
    assert isinstance(overlay, np.ndarray)


def test_cvpilot_never_raises_on_garbage_input():
    pilot = CVPilot(object())
    # A string is not an image; run() must swallow the error, not raise.
    angle, throttle, overlay = pilot.run('not an image', time.monotonic(),
                                         'line', 'center')
    assert (angle, throttle) == (0.0, 0.0)
    assert isinstance(overlay, np.ndarray)


def test_cvpilot_stale_frame_is_safe_stop():
    pilot = CVPilot(object())
    angle, throttle, _ = pilot.run(make_frame(stripe_x=320),
                                   time.monotonic() - 10.0, 'line', 'center')
    assert (angle, throttle) == (0.0, 0.0)


def test_cvpilot_drives_on_fresh_frame():
    pilot = CVPilot(object())
    angle, throttle, overlay = pilot.run(make_frame(stripe_x=320),
                                         time.monotonic(), 'line', 'center')
    assert angle > 0.2
    assert throttle == pytest.approx(0.18)
    assert overlay.shape == (H, W, 3)


def test_cvpilot_defaults_unknown_strategy_and_lane():
    # Before the web part's first tick the memory keys are None — the pilot
    # must default to line/center, not crash.
    pilot = CVPilot(object())
    angle, throttle, _ = pilot.run(make_frame(stripe_x=320),
                                   time.monotonic(), None, None)
    assert angle > 0.2 and throttle == pytest.approx(0.18)


def test_cvpilot_missing_timestamp_still_drives():
    # Non-cv_pilot cameras don't output 'cam/timestamp'; the pilot skips the
    # staleness check rather than refusing to drive.
    pilot = CVPilot(object())
    angle, throttle, _ = pilot.run(make_frame(stripe_x=320), None,
                                   'line', 'center')
    assert angle > 0.2 and throttle == pytest.approx(0.18)
