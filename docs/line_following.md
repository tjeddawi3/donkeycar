# Stage 1 Mission: Line Following

Classical computer-vision line following — the first mission in the
progression `line following -> lane following -> two-way road navigation with
obstacle avoidance`. Runs as a genuine part of the DonkeyCar vehicle loop
(`manage.py`), not a standalone script that bypasses it, so it shares the
same camera, drivetrain, joystick, recording, and safety infrastructure as
every other mission on this car.

## Architecture

Three parts, wired in `manage.py`'s `elif model_type == 'line_follow':`
branch (see `mycar/parts/line_follower.py`):

```
cam/image_array -> LineFollower -> line/x_norm, line/found
line/x_norm     -> PSteeringController -> pilot/angle
line/found      -> LineFollowThrottle  -> pilot/throttle
```

- **`LineFollower`** (vision only): crops a bottom horizontal band of the
  frame, thresholds it to a binary mask (by color or by brightness, see
  below), finds the largest contour, and reports its centroid as
  `line/x_norm` (-1 = far left, 0 = centered, +1 = far right) plus
  `line/found` (bool). This is the only part later missions need to
  replace — Stage 2 (lane following) swaps in a detector that finds two
  lane edges instead of one line, but still emits the same `line/x_norm` /
  `line/found` contract.

  Two detection modes, `LINE_DETECT_MODE`:
  - **`HSV_COLOR`** (default, used for this car's dashed yellow line):
    thresholds hue/saturation/value against `LINE_HSV_LOWER`/`LINE_HSV_UPPER`.
    Needed because yellow tape/paint often isn't reliably darker or lighter
    than the floor — brightness alone can't separate them, but color can.
  - **`GRAYSCALE`**: thresholds brightness against `LINE_THRESHOLD` /
    `LINE_IS_DARK`. Keep this around for a plain dark- or light-colored line
    with no distinct hue to key off.

  **Dashed lines**: a single missed-detection frame doesn't immediately mean
  the line is gone — it's usually just a gap between dashes. `LineFollower`
  holds the last known `line/x_norm` (still reporting `line/found=True`) for
  up to `LINE_DASH_HOLD_FRAMES` consecutive missed frames. Only once a gap
  outlasts that window does it report `line/found=False`, at which point
  `LineFollowThrottle`'s separate `LINE_LOST_FRAMES_STOP` counter starts
  toward cutting throttle. Without this, steering would snap toward
  "straight" (x_norm=0) at every dash gap instead of holding the last curve.
- **`PSteeringController`** (control): `steering = clip(KP * x_norm, -1, 1)`.
  Generic on purpose — nothing about it is line-specific, so lane following
  and later missions reuse it unchanged.
- **`LineFollowThrottle`** (safety-gated speed): drives at a constant
  throttle while the line is visible, cuts to zero after
  `LINE_LOST_FRAMES_STOP` consecutive missed detections.

`pilot/angle` and `pilot/throttle` are the exact same output keys DonkeyCar's
neural-net pilot (`kl`) writes to, so the line follower is a drop-in
alternative pilot. That means DonkeyCar's existing mode arbitration
(`DriveMode`, `manage.py:637`) works with zero extra code:

| Mode (F710 Start button cycles) | Steering | Throttle |
|---|---|---|
| `user` | human (sticks) | human (sticks) |
| `local_angle` | **line follower** | human |
| `local` | **line follower** | **line follower** |

The F710's **A button** is already wired to `emergency_stop()`
(`donkeycar/parts/controller.py:964`), which snaps back to `user` mode and
zeroes throttle instantly, regardless of current mode.

## Running it

From `/home/pi/mycar`:

```
python3 manage.py drive --js --type=line_follow
```

No `--model` flag — there's no trained model in this mission, so the
`if model_path:` branch in `manage.py` is skipped entirely and the
`line_follow` branch runs instead.

## Safety procedure for physical testing

1. Start the car — it boots in `user` mode (fully manual).
2. Place the car on the line, drive it manually first to confirm the F710
   sticks and VESC are behaving normally.
3. Press **Start** once to enter `local_angle` — the line follower now
   controls steering only; you still control throttle and can stop instantly
   by releasing the throttle stick. **Always test a new tuning here first.**
4. If steering behavior looks correct and stable, press **Start** again for
   `local` (full autonomous steering + throttle at `LINE_FOLLOW_THROTTLE`).
5. Press **A** at any time for an immediate E-stop back to `user` mode with
   throttle zeroed.

## Configuration (`myconfig.py`)

| Key | Meaning | Tuning notes |
|---|---|---|
| `LINE_FOLLOW_ROI_TOP` / `LINE_FOLLOW_ROI_BOTTOM` | Fraction of frame height (0=top, 1=bottom) defining the horizontal band scanned for the line | Keep it a strip near the bottom of the frame (close to the car) — too high up and turns get anticipated too early / the line can leave the frame width before the car reaches it |
| `LINE_DETECT_MODE` | `"HSV_COLOR"` or `"GRAYSCALE"` | Use `HSV_COLOR` for the current yellow line; switch to `GRAYSCALE` only if testing on a plain dark/light line instead |
| `LINE_HSV_LOWER` / `LINE_HSV_UPPER` | HSV bounds for the color mask (`HSV_COLOR` mode) | Use the FPV stream (`USE_FPV = True`, then `http://<hostname>.local:8887`) under actual track lighting; widen/narrow the hue range (first tuple value) if the mask is missing parts of the line or picking up background clutter. OpenCV hue range is 0-179 |
| `LINE_IS_DARK` / `LINE_THRESHOLD` | Brightness cutoff (`GRAYSCALE` mode only) | Not used while `LINE_DETECT_MODE = "HSV_COLOR"` |
| `LINE_MIN_CONTOUR_AREA` | Minimum pixel area to count as "line found" | Raise if noise/shadows are being picked up as false positives; lower if a thin/distant line is being missed |
| `LINE_DASH_HOLD_FRAMES` | Frames to hold the last known line position across a gap between dashes | Raise if the car steers toward straight during dash gaps (line not being held long enough); lower if it's slow to react to a real loss of the line |
| `LINE_STEERING_KP` | Proportional gain on the normalized offset | Start low (~1.0) and increase until the car tracks the line responsively without oscillating side to side |
| `LINE_FOLLOW_THROTTLE` | Constant throttle while the line is visible | Keep well under `VESC_MAX_SPEED_PERCENT` (currently `.35`) until steering is proven stable |
| `LINE_LOST_FRAMES_STOP` | Consecutive *genuinely* missed frames (after the dash-hold window expires) before throttle is forced to 0 | Lower = stops sooner when the line is truly lost (safer); higher = tolerates a longer real gap without stopping |

## Iteration history

See `../CHANGELOG.md` at the repo root for what changed across iterations and
what physical-test feedback drove each change.
