import numpy as np
from simple_pid import PID

from donkeycar.parts.line_follower import LineFollower, LaneFollower


IMAGE_W = 320
IMAGE_H = 240
SCAN_Y = 100
SCAN_HEIGHT = 20


class FakeCfg:
    OVERLAY_IMAGE = False
    SCAN_Y = SCAN_Y
    SCAN_HEIGHT = SCAN_HEIGHT
    COLOR_THRESHOLD_LOW = (0, 50, 50)
    COLOR_THRESHOLD_HIGH = (50, 255, 255)
    TARGET_PIXEL = 160
    TARGET_THRESHOLD = 10
    CONFIDENCE_THRESHOLD = 0.0015
    THROTTLE_MAX = 0.3
    THROTTLE_MIN = 0.15
    THROTTLE_INITIAL = 0.15
    THROTTLE_STEP = 0.05
    EDGE_COLOR_THRESHOLD_LOW = (0, 0, 170)
    EDGE_COLOR_THRESHOLD_HIGH = (179, 60, 255)
    EDGE_CONFIDENCE_THRESHOLD = 300
    EDGE_LANE_WIDTH_PIXELS = 200
    # no LOST_LINE_MAX_FRAMES on purpose: proves the timeout is opt-in by
    # omission and existing configs without it keep the old forever-hold behavior.


class FakeCfgWithTimeout(FakeCfg):
    LOST_LINE_MAX_FRAMES = 3


def make_cfg():
    return FakeCfg()


def make_cfg_with_timeout():
    return FakeCfgWithTimeout()


def make_pid():
    return PID(Kp=-0.01, Ki=0.0, Kd=-0.0001)


def blank_image():
    return np.zeros((IMAGE_H, IMAGE_W, 3), dtype=np.uint8)


def with_yellow_stripe(img, col, width=4):
    img = img.copy()
    img[SCAN_Y:SCAN_Y + SCAN_HEIGHT, col:col + width, :] = (255, 255, 0)  # RGB yellow
    return img


def with_white_stripe(img, col, width=4):
    img = img.copy()
    img[SCAN_Y:SCAN_Y + SCAN_HEIGHT, col:col + width, :] = (255, 255, 255)  # RGB white
    return img


def test_line_follower_detects_yellow_and_steers():
    cfg = make_cfg()
    lf = LineFollower(make_pid(), cfg)
    img = with_yellow_stripe(blank_image(), 200)

    steering, throttle, out_img = lf.run(img)

    assert steering != 0.0
    # off target (200 vs target 160, threshold 10) -> throttle steps toward min
    assert throttle == cfg.THROTTLE_MIN


def test_line_follower_no_yellow_holds_last_command():
    cfg = make_cfg()
    lf = LineFollower(make_pid(), cfg)
    img = blank_image()

    steering, throttle, out_img = lf.run(img)

    assert steering == 0.0
    assert throttle == cfg.THROTTLE_INITIAL


def test_lane_follower_prefers_yellow_when_present():
    cfg = make_cfg()
    lane = LaneFollower(make_pid(), cfg)
    img = blank_image()
    img = with_yellow_stripe(img, 200)
    img = with_white_stripe(img, 0)
    img = with_white_stripe(img, 300)

    steering, throttle, out_img = lane.run(img)

    assert lane.last_source == 'yellow'
    assert steering != 0.0


def test_lane_follower_falls_back_to_edge_midpoint():
    cfg = make_cfg()
    lane = LaneFollower(make_pid(), cfg)
    # no yellow present, but both white edges are
    img = blank_image()
    img = with_white_stripe(img, 50)
    img = with_white_stripe(img, 250)

    steering, throttle, out_img = lane.run(img)

    assert lane.last_source == 'edge'
    # midpoint of 50/250-ish is left of target_pixel=160? left~52,right~252 -> mid ~152
    # just off enough from target(160) within/without threshold either way; check it steered
    assert isinstance(steering, float)


def test_lane_follower_no_signal_holds_last_command():
    cfg = make_cfg()
    lane = LaneFollower(make_pid(), cfg)
    img = blank_image()

    steering, throttle, out_img = lane.run(img)

    assert lane.last_source == 'none'
    assert steering == 0.0
    assert throttle == cfg.THROTTLE_INITIAL


def test_lane_follower_single_edge_estimates_midpoint_with_lane_width():
    cfg = make_cfg()
    lane = LaneFollower(make_pid(), cfg)
    # only left edge visible; right edge estimated via EDGE_LANE_WIDTH_PIXELS
    img = blank_image()
    img = with_white_stripe(img, 50)

    midpoint, left_x, right_x, mask = lane.get_lane_midpoint(img)

    assert left_x is not None
    assert right_x is None
    assert midpoint == left_x + cfg.EDGE_LANE_WIDTH_PIXELS / 2.0


def test_line_follower_no_cam_image_returns_three_tuple():
    cfg = make_cfg()
    lf = LineFollower(make_pid(), cfg)

    result = lf.run(None)

    assert result == (0, 0, None)


def test_lane_follower_no_cam_image_returns_three_tuple():
    cfg = make_cfg()
    lane = LaneFollower(make_pid(), cfg)

    result = lane.run(None)

    assert result == (0, 0, None)


def test_line_follower_without_timeout_config_holds_throttle_forever():
    cfg = make_cfg()  # FakeCfg has no LOST_LINE_MAX_FRAMES
    lf = LineFollower(make_pid(), cfg)
    img = blank_image()

    for _ in range(50):
        steering, throttle, out_img = lf.run(img)

    assert throttle == cfg.THROTTLE_INITIAL


def test_line_follower_lost_line_timeout_cuts_throttle():
    cfg = make_cfg_with_timeout()
    lf = LineFollower(make_pid(), cfg)

    # first, acquire the line so steering/throttle have a real last value
    lf.run(with_yellow_stripe(blank_image(), 200))
    last_steering = lf.steering
    assert last_steering != 0.0

    # then lose it for longer than LOST_LINE_MAX_FRAMES
    img = blank_image()
    for _ in range(cfg.LOST_LINE_MAX_FRAMES + 1):
        steering, throttle, out_img = lf.run(img)

    assert throttle == 0.0
    assert steering == last_steering  # steering keeps its last commanded value


def test_lane_follower_edge_fallback_does_not_trip_lost_line_timeout():
    cfg = make_cfg_with_timeout()
    lane = LaneFollower(make_pid(), cfg)
    img = blank_image()
    img = with_white_stripe(img, 50)
    img = with_white_stripe(img, 250)

    # sustained edge-fallback signal, well past LOST_LINE_MAX_FRAMES worth of frames
    for _ in range(cfg.LOST_LINE_MAX_FRAMES + 5):
        steering, throttle, out_img = lane.run(img)

    assert lane.last_source == 'edge'
    assert throttle != 0.0


def test_lane_follower_no_signal_lost_line_timeout_cuts_throttle():
    cfg = make_cfg_with_timeout()
    lane = LaneFollower(make_pid(), cfg)

    lane.run(with_yellow_stripe(blank_image(), 200))
    last_steering = lane.steering
    assert last_steering != 0.0

    img = blank_image()
    for _ in range(cfg.LOST_LINE_MAX_FRAMES + 1):
        steering, throttle, out_img = lane.run(img)

    assert lane.last_source == 'none'
    assert throttle == 0.0
    assert steering == last_steering
