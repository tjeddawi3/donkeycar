# Line and Lane Following (Computer Vision Autopilot)

This is a classical computer-vision autopilot — no neural network, no training data. It watches for a painted line (or a lane's white edges) with OpenCV and steers to keep it centered. Two classes are available:

- `LineFollower` — follows a single yellow center line.
- `LaneFollower` — everything `LineFollower` does, plus white left/right lane-edge detection as a fallback for when the yellow line drops out (e.g. a dashed-line gap).

The code lives in `donkeycar/parts/line_follower.py`. All tunable constants live in `donkeycar/templates/cfg_cv_control.py`. There is no `manage.py` in this template — the entry point is `donkeycar/templates/cv_control.py`, run as `python cv_control.py drive`.

## How it works: the CV pipeline

Every frame goes through the same stages (see `LineFollower.get_i_color`):

1. **Frame** — `cam/image_array`, an RGB numpy array from the camera part. If `CAMERA_CROP_TOP` is set, `cv_control.py` crops this to the bottom `IMAGE_H - CAMERA_CROP_TOP` rows immediately after capture, before anything else (CV controller, web UI preview, tub recording) sees it. This isn't a resize — changing `IMAGE_W`/`IMAGE_H` only changes what size the camera scales its full field of view down to (see `PiCamera`/`Webcam` in `donkeycar/parts/camera.py`); `CAMERA_CROP_TOP` uses the existing `ImgCrop` part (`donkeycar/parts/image.py`) to actually discard rows, since the sky/background above where the scan slice ever looks is never used for detection.
2. **Horizontal slice** — only the rows `SCAN_Y` to `SCAN_Y + SCAN_HEIGHT` of the (possibly cropped) frame are looked at, not the whole frame. This is a fixed lookahead distance in front of the car, and it's cheap: converting and masking one thin strip is far less work per frame than the full image, which matters on a Raspberry Pi with no GPU.
3. **HSV mask** — the slice is converted from RGB to HSV and thresholded with `cv2.inRange(img_hsv, COLOR_THRESHOLD_LOW, COLOR_THRESHOLD_HIGH)`. HSV is used instead of RGB because hue stays roughly stable as brightness changes, so a shadow falling across the line is less likely to break detection than it would with an RGB threshold.
4. **Position estimate** — the mask is summed column-by-column (`np.sum(mask, axis=0)`) and `np.argmax` picks the column with the most matching pixels. This is a deliberately simpler, cheaper alternative to `cv2.findContours`/moments: no contour list to build, no polygon math, just one array reduction. For a single line under one scan slice it gives the same answer a centroid calculation would, for a fraction of the cost.
5. **Confidence check** — the winning column's pixel count is compared against `CONFIDENCE_THRESHOLD`. This is a raw pixel-count threshold, not strictly a fraction of the slice as its comment says (see `SCAN_HEIGHT`/`IMAGE_W` — the comment describes the intent, but the value compared is `hist[max_yellow]`, an unnormalized sum). If it's too low, there's no reliable line in this frame.

`LaneFollower.get_edges` runs the same steps on a *different* HSV range (`EDGE_COLOR_THRESHOLD_LOW/HIGH`, tuned for white/light-gray), but splits the slice into left and right halves first and finds the strongest column in each half independently — the "position estimate" is one number, but the "edges estimate" is two.

## Control law

Steering comes from `simple_pid.PID(Kp=PID_P, Ki=PID_I, Kd=PID_D)`, with `setpoint = TARGET_PIXEL` and `input = max_yellow` (the pixel column found above). The PID library computes the error internally (`setpoint - input`) and returns a steering value from it — this is standard proportional control on the line's horizontal pixel offset, plus small integral/derivative terms.

**Sign convention** — `PID_P` defaults to a *negative* value (`-0.01`). This trips people up: with a positive gain, an error that says "line is to the right" would produce a steering command that also means "turn right" in image-coordinate terms, but depending on how your drivetrain's steering sign is wired, that can mean *away* from the line instead of toward it. The concrete, actionable version: **if your car steers away from the line instead of toward it, flip the sign of `PID_P`** (and `PID_D`) rather than trying to re-derive the sign from first principles.

- `PID_I` defaults to `0` — on a track there's no reason to expect a persistent steady-state offset, so there's nothing for an integral term to correct.
- `PID_D` is small and negative, to damp oscillation around the target rather than letting the car wobble back and forth across the line.
- Both `P` and `D` can be tuned live while driving via `INC_PID_P_BTN`/`DEC_PID_P_BTN` and `INC_PID_D_BTN`/`DEC_PID_D_BTN` (joystick buttons or web UI buttons `web/w1`-`w5`).
- `TARGET_THRESHOLD` is separate from the PID — it's a deadband used only by the throttle controller (next section), not by steering.

## Adaptive throttle (already answers "should it slow into turns")

`_step_throttle(pixel)` ramps `self.throttle` by `THROTTLE_STEP` per frame: toward `THROTTLE_MAX` when the detected pixel is within `TARGET_THRESHOLD` of `TARGET_PIXEL` (car is going straight), toward `THROTTLE_MIN` otherwise (car is off-target and probably about to turn). There is no separate "constant throttle" mode — this incremental ramp already gives smooth, bounded speed changes without a sudden throttle jump, which is the practical meaning of "safe" for a beginner's first runs. If you want it closer to constant, set `THROTTLE_MIN` and `THROTTLE_MAX` to the same value.

## Lane-edge fallback (`LaneFollower`)

`LaneFollower` evaluates, in order, every frame: (1) the yellow line, if its confidence clears `CONFIDENCE_THRESHOLD` — primary; (2) the midpoint between the two detected white edges, if yellow isn't usable — fallback, estimated from a single edge plus `EDGE_LANE_WIDTH_PIXELS` if only one side is visible; (3) hold the last commanded steering/throttle if neither is usable. Both signals drive the exact same PID controller and `target_pixel` setpoint — there's no separate steering law for edges. Switch to it by setting `CV_CONTROLLER_CLASS = "LaneFollower"` in your config instead of `"LineFollower"`.

## Failure modes

Stated plainly, including what's genuinely *not* handled:

- **Brief line loss** (a dash gap, a moment of glare, a shadow) — steering and throttle simply hold their last commanded values for that frame. No special code, no penalty.
- **Sustained line loss** — if no usable signal (line, or in `LaneFollower`, either edge) is seen for `LOST_LINE_MAX_FRAMES` consecutive frames, throttle is force-cut to `0` as a safety cutoff; steering keeps its last value rather than snapping to center. This exists specifically so the car doesn't coast forever at whatever throttle it happened to have if the line never comes back. Once the line is reacquired, throttle resumes climbing from `0` via the normal `_step_throttle` ramp — a cold-start ramp-up, not an instant return to the previous speed. Set `LOST_LINE_MAX_FRAMES` to `None` or `0` to disable this and hold throttle indefinitely instead (the original behavior).
- **No camera frame at all** (`cam_img is None`) — steering and throttle are immediately `0`; this is treated as more severe than "no line found in a valid frame."
- **Glare** — *not specially handled.* The only lever is widening or narrowing `COLOR_THRESHOLD_LOW/HIGH` (or the `EDGE_*` equivalents) to tolerate the washed-out or blown-out pixels glare produces. There's no dedicated glare-detection step.
- **Forks / branching lines** — *not handled.* `np.argmax` assumes one dominant peak in the histogram. At a fork, the histogram can have two comparable peaks, and which one wins is unstable frame to frame. If your track has forks, this pipeline isn't the right tool without changes.
- **Sharp curves** — *not handled by the algorithm itself.* Because the scan slice sits at a fixed `SCAN_Y`, a sharp enough curve can put the line entirely outside the slice before the car has time to react. The only current mitigations are tuning `SCAN_Y` (closer/farther lookahead) and keeping `THROTTLE_MAX` conservative — there's no curve-aware lookahead or multi-row sampling.

## Tunable parameters: sim vs. real

All of the following are top-level constants in `donkeycar/templates/cfg_cv_control.py`. Everything here is meant to be re-tuned, not treated as a fixed default — expect to change most of it when moving from DonkeySim to a physical car.

| Constant | What it controls | Why it differs sim vs. real |
|---|---|---|
| `CV_CONTROLLER_CLASS` | Which class `add_cv_controller()` loads (`"LineFollower"` or `"LaneFollower"`) | Not lighting-related — pick based on whether your real track has usable white edges. |
| `CAMERA_CROP_TOP` | Rows discarded off the top of every frame (`cv_control.py`, via `ImgCrop`) | Camera mount height/tilt differs between sim and a real chassis, so how much of the frame is "sky" above the track will differ. Re-measure rather than reusing sim's value; `SCAN_Y` is relative to the *cropped* frame, so change both together. |
| `SCAN_Y`, `SCAN_HEIGHT` | Which row band of the (cropped) frame is scanned | Camera mount angle/height differs between sim and a real chassis, so the row where the line/lane appears will differ too. |
| `COLOR_THRESHOLD_LOW/HIGH` | Yellow HSV range | Sim's line color is flat and evenly lit; real paint/tape under real lighting (shadows, glare, color temperature) usually needs a wider range. Expect to re-run this from scratch on the physical car. |
| `EDGE_COLOR_THRESHOLD_LOW/HIGH` | White/gray HSV range (`LaneFollower`) | Same reasoning as above — real "white" edges are rarely as clean as a rendered one. |
| `TARGET_PIXEL` | Steering PID setpoint | Camera framing (FOV, mount offset) differs between sim and real, shifting where the centered line actually sits in the image. Leave `None` to auto-calibrate from the first frame, or set explicitly once you know your camera's centerline. |
| `TARGET_THRESHOLD` | Throttle deadband | Wider on a noisier real camera/track to avoid throttle chatter; tighter in sim where detection is more stable. |
| `CONFIDENCE_THRESHOLD` | Minimum pixel-count to trust a detection | Real sensors are noisier — you may need to lower this, or you'll see constant "No line detected" logs. |
| `EDGE_CONFIDENCE_THRESHOLD` | Same, for each white edge (`LaneFollower`) | Same reasoning. |
| `EDGE_LANE_WIDTH_PIXELS` | Estimated lane width in pixels at `SCAN_Y`, used when only one edge is visible | Depends on physical lane width and camera FOV/mount — measure it on your actual track/car, don't reuse sim's value. |
| `THROTTLE_MAX`, `THROTTLE_MIN`, `THROTTLE_INITIAL`, `THROTTLE_STEP` | Adaptive throttle range and ramp rate | Sim-safe speeds are usually too fast for a real car's first runs — start real-world testing with much lower `THROTTLE_MAX`. |
| `LOST_LINE_MAX_FRAMES` | Frames of no signal before throttle is force-cut to 0 | Lower for real-world testing (fail safe sooner); can be relaxed once you trust the tuning. Set to `None`/`0` to disable entirely. |
| `PID_P`, `PID_I`, `PID_D` (+ `*_DELTA`) | Steering control law gains | Re-tune per car — the correct sign and magnitude depend on drivetrain steering sign and physical response, not on sim vs. real specifically, but sim is the safe place to find the right sign before testing on hardware. |
| `OVERLAY_IMAGE` | Draw the detection mask/labels on the camera feed in the web UI | Leave `True` while tuning either environment; doesn't affect what's recorded to data. |

## Running it

1. Scaffold a car app if you haven't: `donkey createcar --path ~/mycar --template cv_control`. This copies `cv_control.py` to `~/mycar/manage.py` and `cfg_cv_control.py` to `~/mycar/config.py`, and creates `~/mycar/myconfig.py` for your overrides — despite this template's source file not being called `manage.py`, the generated car app's copy of it is.
2. From `~/mycar`: `python manage.py drive [--myconfig=myconfig.py]` (or, working directly in this repo, `python cv_control.py drive` from `donkeycar/templates/`).
3. Open the printed web UI URL (typically `http://localhost:8887`) and switch drive mode away from `"user"` — the CV controller (`run_pilot`) only runs once you do. Set `WEB_INIT_MODE` in `myconfig.py` to start directly in that mode instead of toggling it each run.

**Sim**: in `myconfig.py`, set `DONKEY_GYM = True`, `DONKEY_SIM_PATH` to your downloaded simulator binary (or `"remote"` if you'll launch the sim app yourself first), and `DONKEY_GYM_ENV_NAME`/`SIM_HOST` as needed. See the [simulator docs](https://docs.donkeycar.com/guide/deep_learning/simulator/) for setup. One gotcha: `gym_donkeycar` defaults to rendering the camera at 120×160, not `IMAGE_H`×`IMAGE_W` — `GYM_CONF["cam_resolution"]` in `cfg_cv_control.py` forces it to match the real camera's configured resolution instead, so `CAMERA_CROP_TOP`/`SCAN_Y`/`TARGET_PIXEL` don't need a separate set of values just for sim.

**Real car**: set `DONKEY_GYM = False` and a real `CAMERA_TYPE` (e.g. `PICAM`, `WEBCAM`). Same command, same code path — only the config differs.

## File/class map

- `donkeycar/parts/line_follower.py` — `LineFollower`, `LaneFollower`.
- `donkeycar/templates/cfg_cv_control.py` — every tunable above.
- `donkeycar/templates/cv_control.py` — `drive()`, `add_cv_controller()` (the dynamic loader that reads `CV_CONTROLLER_CLASS` and wires the chosen Part into the vehicle loop).
- `donkeycar/tests/test_line_follower.py` — unit tests; also useful as runnable usage examples of both classes outside the full vehicle loop.
