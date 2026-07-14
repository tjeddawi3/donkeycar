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
  frame, thresholds it to a binary mask, finds the largest contour, and
  reports its centroid as `line/x_norm` (-1 = far left, 0 = centered,
  +1 = far right) plus `line/found` (bool). This is the only part later
  missions need to replace — Stage 2 (lane following) swaps in a detector
  that finds two lane edges instead of one line, but still emits the same
  `line/x_norm` / `line/found` contract.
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
| `LINE_IS_DARK` | `True` = dark line on a light floor, `False` = light line on a dark floor | Set based on your actual track surface/tape combo |
| `LINE_THRESHOLD` | 0-255 grayscale cutoff | Use the FPV stream (`USE_FPV = True`, then `http://<hostname>.local:8887`) to see the raw camera feed under actual track lighting and pick a value that cleanly separates line from floor. Re-tune if you test under different lighting |
| `LINE_MIN_CONTOUR_AREA` | Minimum pixel area to count as "line found" | Raise if noise/shadows are being picked up as false positives; lower if a thin/distant line is being missed |
| `LINE_STEERING_KP` | Proportional gain on the normalized offset | Start low (~1.0) and increase until the car tracks the line responsively without oscillating side to side |
| `LINE_FOLLOW_THROTTLE` | Constant throttle while the line is visible | Keep well under `VESC_MAX_SPEED_PERCENT` (currently `.35`) until steering is proven stable |
| `LINE_LOST_FRAMES_STOP` | Consecutive missed-detection frames before throttle is forced to 0 | Lower = stops sooner when the line is lost (safer); higher = tolerates brief gaps/glare in the line without stopping |

## Iteration history

See `../CHANGELOG.md` at the repo root for what changed across iterations and
what physical-test feedback drove each change.
