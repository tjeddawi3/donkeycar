# Running Line Following (Stage 1) and Lane Following (Stage 2)

A single, consolidated step-by-step checklist for getting `CVPilot` driving
the physical car, covering both strategies. For pipeline design, HSV/
control-law theory, and the full tunable-parameter reference, see
[`center_line_follower.md`](center_line_follower.md) (Stage 1) and
[`lane_follower.md`](lane_follower.md) (Stage 2) — this page is the
operational checklist only, self-contained (every command below is given
in full).

## Which one do you want to run?

- **Stage 1 — line following**: steers to the center greenish-blue divider
  tape at a constant throttle. No web toggle needed beyond the normal
  drive UI.
- **Stage 2 — line + lane following**: adds the ability to switch, from a
  second live web page, between line-following and lane-following (steer
  to the center of the LEFT or RIGHT lane using the white boundary tapes
  plus the divider).

Both run through the same dispatcher Part, `CVPilot` — Stage 2 doesn't
replace Stage 1, it's Stage 1 plus a second strategy plus a toggle page.
**If you're setting this up for the first time, do Stage 1 first**,
confirm the car drives correctly, then layer Stage 2's extra config and
toggle page on top — it's a few more lines in `myconfig.py`, not a redo.
Steps below are marked **[Both]**, **[Stage 1 only]**, or **[Stage 2
only]** (Stage 2's steps assume Stage 1 already works).

## 0. One-time hardware and dependency setup **[Both]**

1. Plug the OAK-D into the Pi via USB-C.
2. Add the udev rule so the Pi can access the device without root:
   ```bash
   echo 'SUBSYSTEM=="usb", ATTRS{idVendor}=="03e7", MODE="0666"' | sudo tee /etc/udev/rules.d/80-movidius.rules
   sudo udevadm control --reload-rules && sudo udevadm trigger
   ```
   Skipping this shows up later as `RuntimeError: No DepthAI (Oak-D-Lite)
   device (camera) found!` even with the camera physically connected.
3. Install the DepthAI Python library (not installed automatically with
   donkeycar):
   ```bash
   pip install depthai
   ```
4. Stage 2 only needs one more dependency, Flask, already added to
   donkeycar's `install_requires` — nothing extra to install by hand
   unless you're on an old editable checkout, in which case `pip install
   flask`.

## 1. Create the car project **[Both]**

```bash
donkey createcar --template cv_control --path ~/mycar
cd ~/mycar
```
(If you already have a `~/mycar`, just `cd` into it and skip to step 2.)

## 2. Configure myconfig.py

### 2a. Camera **[Both]**

```python
CAMERA_TYPE = "OAKD"
IMAGE_W = 426
IMAGE_H = 240
OAKD_RGB = True
OAKD_DEPTH = True   # leave True -- a separate pre-existing bug in oak_d.py's
                     # _poll() crashes at runtime if this is False while RGB
                     # is enabled, even though this pipeline doesn't use depth
```

### 2b. Stage 1 only — line following

```python
CV_CONTROLLER_MODULE = "donkeycar.parts.cv_pilot"
CV_CONTROLLER_CLASS = "CVPilot"
# CV_CONTROLLER_INPUTS can stay the default (['cam/image_array']) --
# CVPilot defaults to LINE_FOLLOW mode with no toggle page needed.

# PID_P / PID_I / PID_D must stay defined even though CVPilot's strategies
# ignore them -- cv_control.py constructs a PID from them unconditionally
# before the CV controller is even selected. The stock commented-out
# values already in myconfig.py are fine as-is; just don't delete them.

# Starter tunables (re-tune once you've captured a real frame, see step 7):
CENTER_LINE_COLOR_LOW = (75, 80, 40)
CENTER_LINE_COLOR_HIGH = (105, 255, 255)
CENTER_LINE_THROTTLE = 0.15   # start low; see step 8
OVERLAY_IMAGE = True
```

### 2c. Stage 2 — add line + lane following on top of 2b

```python
# Same CV_CONTROLLER_MODULE/CLASS as above, but CV_CONTROLLER_INPUTS must
# grow to 3 entries -- CVPilot only reads lane/mode and lane/select if
# they're declared here:
CV_CONTROLLER_INPUTS = ['cam/image_array', 'lane/mode', 'lane/select']

# Starts the MODE/LANE toggle web page (see step 6):
LANE_TOGGLE_WEB_ENABLED = True
LANE_TOGGLE_WEB_PORT = 8891   # default; change only if it collides with something else on your machine

# Starter tunables (re-tune against real footage, see step 7 -- the white
# thresholds especially, they've never been validated against real
# footage at all):
LANE_FOLLOW_WHITE_COLOR_LOW = (0, 0, 180)
LANE_FOLLOW_WHITE_COLOR_HIGH = (179, 60, 255)
LANE_FOLLOW_HALF_WIDTH_SEED = 60   # CERTAINLY WRONG for your track -- hand-measure, see step 7
LANE_FOLLOW_THROTTLE = 0.15
```

**Footgun to avoid:** `LANE_TOGGLE_WEB_ENABLED = True` alone does nothing
useful without also setting `CV_CONTROLLER_INPUTS` (above) and
`CV_CONTROLLER_CLASS = "CVPilot"` — if either is missing, the toggle page
still loads and its buttons still respond, but `CVPilot` never sees the
button state, so the car keeps doing whatever it was already doing
regardless of what the page shows. `cv_control.py` logs a `WARNING` at
startup if it detects this misconfiguration — check your console output
if the toggle buttons don't seem to do anything.

## 3. First hardware smoke test **[Both]**

Confirm the camera itself works and produces genuinely RGB frames before
wiring it into a full drive test.

**If the Pi has a display attached (or you're on VNC/X11 forwarding):**
```bash
python "$(python -c 'import donkeycar.parts.oak_d as m; print(m.__file__)')" --rgb
```
Press `q` or Escape to close it. If it opens and shows a live, correctly
colored picture, the camera is working.

**If the Pi is headless (no display — the common case):** save this as
`~/mycar/oak_test.py`:
```python
import cv2
from donkeycar.parts.oak_d import OakD

cam = OakD(width=426, height=240, enable_rgb=True, enable_depth=True)
color_image, _depth_image = cam.run()
print("shape:", color_image.shape, "dtype:", color_image.dtype)

# cv2.imwrite always assumes BGR input, so convert before saving -- if the
# saved file's colors look CORRECT, the camera is genuinely RGB as expected.
cv2.imwrite("/tmp/oak_test.jpg", cv2.cvtColor(color_image, cv2.COLOR_RGB2BGR))
print("saved /tmp/oak_test.jpg -- copy it off the Pi and check the colors")
cam.shutdown()
```
```bash
python ~/mycar/oak_test.py
```
Copy `/tmp/oak_test.jpg` off the Pi (`scp pi@<host>:/tmp/oak_test.jpg .`)
and open it. Point the camera at something with an obvious color (red or
blue) first so the check is easy to read.

## 4. Start the car **[Both]**

```bash
cd ~/mycar
python manage.py drive
```
Watch for `You can now go to <your hostname>.local:8887 to drive your
car.` (the main drive UI, port 8887 by default). Using a physical
joystick instead? `python manage.py drive --js`.

## 5. Activate CVPilot in the main web UI **[Both]**

1. On another device on the same network, open
   `http://<hostname-or-ip>.local:8887/drive` (use the Pi's IP if `.local`
   mDNS doesn't resolve).
2. Find the **Mode** dropdown:

   | Mode | Dropdown label | Steering | Throttle |
   |---|---|---|---|
   | `user` | (U)ser | you | you |
   | `local_angle` | Auto (S)teer | **CVPilot** | you |
   | `local` | Full (A)uto | **CVPilot** | **CVPilot** |

   **CVPilot's constant throttle only actually drives the car in "Full
   Auto."** "Auto Steer" computes steering but leaves throttle to you —
   safer for a first check. This dropdown is unrelated to CVPilot's own
   line/lane MODE toggle (Stage 2, step 6) — this one picks
   user-vs-autopilot control, same as any other DonkeyCar template.
3. Keyboard shortcuts (click the page first for focus): `u` = User,
   `s` = Auto Steer, `a` = Full Auto, `m` = cycle modes, `r` = start/stop
   recording.
4. In Auto Steer or Full Auto, the live camera pane shows the active
   strategy's debug overlay (`OVERLAY_IMAGE = True`): ROI box, color mask
   tint, tracked-feature markers, and `STATE`/`STEERING`/`THROTTLE` text.
   Confirm the mask is actually tracking the tape before trusting it.

## 6. Stage 2 only — open the MODE/LANE toggle page

1. On another device on the same network, open
   `http://<hostname-or-ip>.local:8891/` (same network reachability
   requirements as step 5's port 8887).
2. It defaults to **LINE FOLLOWING**. Click **LANE FOLLOWING** to switch;
   the **LEFT LANE**/**RIGHT LANE** buttons enable once you do. The page's
   text readout (`mode: ... | lane: ...`) and button highlighting always
   reflect current state, polled every second.
3. The same page also streams the live camera feed (with debug overlay,
   if `OVERLAY_IMAGE = True`) via MJPEG, so you can watch tracking while
   toggling.
4. State changes take effect on the next vehicle-loop tick after a button
   press (well under 100ms at typical loop rates) — a brief lag is
   expected, not a bug.

## 7. Re-tune thresholds against real footage

Starter values in step 2 are illustrative only, not tuned for your actual
tape/lighting — expect to redo this on the real car for both stages.

1. Get a real frame to tune against: the `/tmp/oak_test.jpg` from step 3,
   or record a few seconds live (press `r` in the web UI to start/stop
   recording while driving over the track) and grab the newest file from
   `~/mycar/data/<tub_name>/images/`.
2. Run the interactive picker against it:
   ```bash
   python scripts/hsv_picker.py --file /tmp/oak_test.jpg
   ```
   Click-drag a rectangle over a region to auto-sample its HSV range, or
   adjust the H/S/V trackbars directly. Press `p` to print the current
   low/high values, `q` to print and quit, Escape to reset.
3. **Stage 1** — sample the teal divider tape, copy the printed values
   into `myconfig.py`:
   ```python
   CENTER_LINE_COLOR_LOW = (h_low, s_low, v_low)
   CENTER_LINE_COLOR_HIGH = (h_high, s_high, v_high)
   ```
4. **Stage 2** — additionally sample the white boundary tape *and*
   deliberately sample background foliage (not just the tape) so you can
   see what to exclude:
   ```python
   LANE_FOLLOW_WHITE_COLOR_LOW = (h_low, s_low, v_low)
   LANE_FOLLOW_WHITE_COLOR_HIGH = (h_high, s_high, v_high)
   ```
   Then hand-measure `LANE_FOLLOW_HALF_WIDTH_SEED`: pause on a captured
   frame and count pixels between the divider and one boundary on a
   straight section of your track, at roughly the ROI's vertical position.
   While actively re-tuning, set `LANE_FOLLOW_DEBUG_MASKS = True` too — it
   adds raw-vs-filtered mask strips under the main overlay so you can see
   exactly what the background-rejection filters are removing.
5. Restart `manage.py drive` and check the overlay (step 5.4) again —
   repeat until the mask(s) cleanly cover the tape and nothing else.

## 8. Recommended first-drive sequence

### Stage 1

1. `CENTER_LINE_THROTTLE` low (e.g. `0.15` or lower).
2. `python manage.py drive`, open the web UI.
3. Switch to **Auto Steer** (`s`). Manually drive forward slowly over the
   tape and confirm the overlay tracks it and steering looks correct —
   throttle is still yours, safe to repeat.
4. Once steering looks right, switch to **Full Auto** (`a`) at the same
   low throttle. Be ready to switch back to `u` (User) instantly.
5. If it tracks well, raise `CENTER_LINE_THROTTLE` a little, restart, and
   repeat from step 3. Don't jump straight to a high throttle value.

### Stage 2 (only after Stage 1 is confirmed working)

1. Same low-throttle setup, but start in **LINE FOLLOWING** mode (step 6)
   to confirm the base pipeline still works on this car/mount.
2. Switch to **LANE FOLLOWING** on the toggle page, still at low throttle
   and Auto Steer first — watch the overlay for correct divider/boundary
   detection and a plausible target marker before trusting steering.
3. Once steering looks right in Auto Steer, switch to Full Auto at the
   same low throttle.
4. Try LEFT and RIGHT lane selection separately; confirm the car visibly
   biases toward the correct side of the divider in each.
5. Raise throttle gradually, same discipline as Stage 1 step 5.

## Quick reference

| | Stage 1 | Stage 2 |
|---|---|---|
| `CV_CONTROLLER_MODULE`/`CLASS` | `donkeycar.parts.cv_pilot` / `CVPilot` | same |
| `CV_CONTROLLER_INPUTS` | `['cam/image_array']` (default) | `['cam/image_array', 'lane/mode', 'lane/select']` |
| Main drive UI | `http://<host>.local:8887/drive` | same |
| MODE/LANE toggle page | n/a | `http://<host>.local:8891/` (needs `LANE_TOGGLE_WEB_PORT`) |
| Enable flag | n/a | `LANE_TOGGLE_WEB_ENABLED = True` |
| Debug overlay | `OVERLAY_IMAGE = True` | same, plus `LANE_FOLLOW_DEBUG_MASKS = True` while re-tuning |
| Least-validated tunable | `CENTER_LINE_COLOR_LOW/HIGH` (already working, just retune per-track) | `LANE_FOLLOW_WHITE_COLOR_LOW/HIGH` (never validated at all — retune first) |
