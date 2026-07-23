# LaneFollowStrategy (Stage 2)

Steers down the center of one lane of a two-lane track: two **white**
boundary tapes mark the outer edges of the track, and a discontinuous
**greenish-blue/teal** tape runs down the middle, dividing it into a LEFT
lane and a RIGHT lane. This strategy tracks whichever lane is currently
selected, toggled at runtime from a small local web page.

Code: [`lane_follower.py`](lane_follower.py), class `LaneFollowStrategy`.
Dispatcher: [`cv_pilot.py`](cv_pilot.py), class `CVPilot`. Web toggle:
[`lane_toggle_server.py`](lane_toggle_server.py), class `LaneToggleServer`.
Shared building blocks: [`cv_lane_utils.py`](cv_lane_utils.py).

The track sits in an outdoor-style scene with background clutter (shrubs,
trees, grass) around and above the drivable surface. Green foliage is a
real false-positive risk for the divider mask (same hue family as the
tape), and sky/pavement glare is a real false-positive risk for the white
mask — this doc's [Background/foliage rejection](#backgroundfoliage-rejection)
section covers the four layers of defense against that, since it shapes a
lot of this pipeline's design.

## (a) What changed from Stage 1, and why

Stage 1 (`center_line_follower.md`) shipped a single working strategy,
`CenterLineFollower`, with an explicit but inert `LaneMode` seam for a
future lane-following stage. Adding that stage as a second, fully separate
Part would have meant either running two competing CV pipelines every
tick, or duplicating the ROI/mask/centroid/gap-hold code Stage 1 already
had working. Instead:

- The vision/control building blocks (`crop_roi_pixels`/`crop_roi_fraction`,
  `hsv_mask`, `clean_mask`, contour helpers, the gap-hold state machine,
  the PD steering controller, plus the new background-rejection helpers)
  moved into a shared module, `cv_lane_utils.py`.
- `CenterLineFollower` (a DonkeyCar Part) became `LineFollowStrategy` (a
  plain class implementing `process(frame) -> (steering, throttle,
  debug_img)`) — same pipeline, same behavior, verified unchanged.
- `LaneFollowStrategy` (this doc) implements the same interface for
  lane-following.
- A new dispatcher Part, `CVPilot`, owns one instance of each strategy and
  forwards every frame to whichever is active, based on a runtime MODE
  toggle. `CVPilot` is what's wired via `CV_CONTROLLER_CLASS` now —
  neither strategy is directly reachable from `myconfig.py` on its own.

This is why the two `.md` files are split the way they are:
`center_line_follower.md` still fully describes Stage 1's pipeline (which
didn't change), and this doc covers everything new.

## (b) Pipeline

```
frame (RGB, 426x240 from the OAK-D)
  -> crop to ROI, as FRACTIONS of frame size (ROI_Y_TOP_FRAC..ROI_Y_BOTTOM_FRAC)
  -> build/reuse a trapezoidal geometric mask (narrow at top row, wide at bottom row)
  -> HSV convert                                    (cv2.COLOR_RGB2HSV)
       -> divider mask: cv2.inRange(DIVIDER_COLOR_LOW, DIVIDER_COLOR_HIGH)
       -> white mask:   cv2.inRange(WHITE_COLOR_LOW, WHITE_COLOR_HIGH)
  -> AND each mask with the trapezoid mask            (background rejection)
  -> morphological OPEN then CLOSE on each mask        (denoise, bridge gaps)
  -> cv2.findContours on each -> reject non-tape-shaped contours
       (aspect ratio + solidity -- rejects compact/irregular foliage blobs)
  -> reject implausible contours (frame-to-frame continuity gate)
  -> classify surviving white contours -> (own_boundary, far_boundary)
  -> single-visible-boundary cascade -> lane-center target_x
  -> normalized_error(target_x, width/2.0, width) -> same PD steering controller
  -> throttle = constant while a target was found; gap-hold otherwise
```

### ROI: fractions, not pixels

Unlike `LineFollowStrategy`'s ROI (kept pixel-based, unchanged from Stage
1), this ROI is specified as fractions of frame height
(`LANE_FOLLOW_ROI_Y_TOP_FRAC`/`_BOTTOM_FRAC`, default `0.55`/`0.90`) —
resolution-independent, so the same config works whether the frame comes
from DonkeySim or the OAK-D at a different preview size.

### Two masks, not one

Line-following only ever needed one mask (the divider). Lane-following
needs two: the divider (reusing the same HSV *values* as
`CENTER_LINE_COLOR_LOW/HIGH`, but as an **independent** config knob,
`LANE_FOLLOW_DIVIDER_COLOR_LOW/HIGH` — the two ROIs may see the divider at
different apparent width/lighting) and the white boundary tape
(`LANE_FOLLOW_WHITE_COLOR_LOW/HIGH`, default `(0,0,180)`-`(179,60,255)`:
white is low-saturation/high-value, unlike the divider's high saturation,
so hue is left unconstrained). **The white thresholds are the least
validated constant in this entire feature** — they've never been run
against sim or real footage; retune them first using
`scripts/hsv_picker.py`, and specifically sample background foliage
pixels (not just the tape) so you can see what to exclude, not just what
to include.

### Classifying white contours: own boundary vs. far boundary

The key insight driving this whole section: computing the *active* lane's
center only ever strictly needs **two** features — the divider, and the
**one** white boundary on the active lane's own side (LEFT lane's own
boundary is the left white line; RIGHT lane's is the right white line).
The *far* boundary (the other lane's edge) is never actually needed for
the target itself — only as a plausibility check. So "only one boundary
visible" isn't really one failure mode, it's a matter of *which* boundary
you can see.

Classification (`_classify_boundaries` in `lane_follower.py`), given up to
two surviving white contours:

1. **Merge first.** Two contours closer together (in x) than
   `LANE_FOLLOW_MIN_SEPARATION_FRACTION_OF_HALF_WIDTH * <learned half-lane-width>`
   are merged into one area-weighted centroid — a single boundary split
   into two blobs by shadow/glare, not a real left+right pair.
2. **Zero contours** → nothing this frame.
3. **One contour** → ambiguous (own-side or far-side?). Prefer continuity
   with whichever we last confidently saw (`_last_own_cx`/`_last_far_cx`);
   if there's no continuity history yet, guess from position relative to
   the divider (or the ROI midline, if the divider is missing too).
4. **Two contours** → leftmost/rightmost by position, but **gated**: if
   the divider is also visible, it must sit *between* the two boundaries,
   or the assignment isn't trusted this frame (this catches boundaries
   visually crossing/converging on a tight curve). When the gate fails,
   fall back to continuity: whichever contour is closer to the last known
   own-side position wins the "own" label.
5. **More than two** → keep only the two largest by area (treat the rest
   as noise), then apply step 4.

## (b) The single-visible-boundary cascade

Given `own_boundary` (this frame's own-side white contour, or `None`) and
`divider` (this frame's divider contour, or `None`), the lane-center
target is computed as a priority cascade, not a single fallback:

| Tier | Condition | Target | Notes |
|---|---|---|---|
| **Best** | own boundary + divider both visible | `(own + divider) / 2.0` | Direct geometric midpoint. **The only tier allowed to update the learned half-lane-width estimate** — see below. |
| **Degraded A** | divider only | `divider ∓ half_width` | Sign depends on lane (LEFT: subtract; RIGHT: add) |
| **Degraded B** | own boundary only | `own ± half_width` | Mirrors Degraded A -- not more or less reliable than it, just anchored to the other known edge |
| **Lost** | neither | *(none this frame)* | Hand off to gap-hold (`HOLD → DEGRADED → STOPPED`), same as Stage 1. Deliberately does **not** chain `far_boundary → track_center → lane_center` -- that compounds two independent estimates instead of anchoring to one directly-observed edge. |

**The half-lane-width estimate (`half_width_ema`)** is an exponential
moving average, seeded by `LANE_FOLLOW_HALF_WIDTH_SEED` (a value you must
hand-measure on your track — see [Sim-to-real tunables](#sim-to-real-tunables)).
It only updates on Best-tier frames, and *only* while driving close to
straight (`abs(last_steering) < LANE_FOLLOW_EMA_UPDATE_STEER_THRESHOLD`,
default `0.15`) — updating during a curve would bias the estimate low,
since image-space lane width foreshortens under perspective as the car
turns, contaminating the estimate exactly when the fallback tiers need it
most. The estimate is clamped to ±40% of the seed
(`LANE_FOLLOW_HALF_WIDTH_CLAMP_BAND`) so one bad frame can't yank it to a
wildly wrong value, and the EMA's alpha is deliberately low (`0.08`) since
lane width is a near-constant physical property that should barely move
frame to frame — "learn slowly, trust the seed mostly." **If your track is
very curvy, don't be surprised if the estimate barely moves** — that's
expected, not a bug; it's only supposed to update on straight sections.

## Control law

Same shared `PDSteeringController` as Stage 1
(`steering = clamp(Kp*smoothed_error + Kd*d(smoothed_error))`), with its
own gains: `LANE_FOLLOW_STEER_KP` (default `0.5`, gentler than
line-following's `0.8`, since `target_x` here is a derived/noisier
quantity composed from up to two detections plus an estimate),
`LANE_FOLLOW_STEER_KD` (`0`, off by default), and
`LANE_FOLLOW_ERROR_SMOOTHING_ALPHA` (`0.4`, slightly more smoothing than
line-following's `0.5`).

**Sign convention** — read this if you ever touch `_compute_target` or the
`normalized_error` call in `process()`: line-following steers a
*detected* centroid toward a *fixed* target (frame-center); lane-following
steers the vehicle's *fixed* centerline (frame-center) toward a
*computed* target (the lane center). The lane-center is the "detected
feature" here, so it plays `normalized_error`'s `measured_x` role, and
frame-center plays its `target_x` role:
`normalized_error(lane_center, width/2.0, width)` — **not**
`normalized_error(width/2.0, lane_center, width)`, which silently inverts
every steering command in this mode. (This exact bug was caught by a
synthetic-frame sign check during implementation and fixed before this
strategy ever ran on a wheel — if you're modifying this code, re-run that
kind of check before trusting it on the car.)

## Gap tolerance and no-boundary handling

Same `GapHoldStateMachine` as Stage 1, same three states beyond tracking
(`HOLD → DEGRADED → STOPPED`), but with its **own** timers
(`LANE_FOLLOW_HOLD_TIME_SEC`/`LANE_FOLLOW_LOST_TIME_SEC`, both default to
Stage 1's `0.5`/`2.0` but are independently tuneable) — a gap here
(glare/shadow/wear on a continuous boundary) is a different physical event
than Stage 1's deliberately-dashed center tape, and shouldn't be assumed
to need the same tolerance. While `HOLD`, steering is held exactly
unchanged (no jerk); past `LOST_TIME_SEC`, throttle is pinned at
`LANE_FOLLOW_THROTTLE_LOST_MIN` (default `0.0`) and steering stays held —
there is no active search/recovery maneuver, same deliberate scope
boundary as Stage 1.

## Background/foliage rejection

Four independent, named-config-constant layers, since no single one is
provably safe against every plant/glare condition in the field:

1. **Geometry — trapezoidal ROI.** A forward-facing, downward-angled
   camera projects the drivable surface as a trapezoid (wide near the car,
   narrow toward the horizon). A plain rectangular crop still includes
   background off to the sides of the track at every row. A trapezoid mask
   (`LANE_FOLLOW_TRAPEZOID_ENABLED`, default `True`; half-widths as
   fractions of frame width, `LANE_FOLLOW_ROI_TOP_HALF_WIDTH_FRAC`/
   `_BOTTOM_HALF_WIDTH_FRAC`) is ANDed onto each color mask *before*
   morphological cleanup — so a CLOSE operation never gets the chance to
   fuse a background blob sitting at the trapezoid's edge into a real
   detection. The same utility (`build_trapezoid_mask` in
   `cv_lane_utils.py`) is available to `LineFollowStrategy` too
   (`CENTER_LINE_TRAPEZOID_ENABLED`), off by default there to preserve its
   already-validated behavior exactly.
2. **Color — HSV first, LAB as an escape hatch.** Hue alone can't reliably
   separate the teal divider from foliage green (dappled outdoor lighting
   shifts both); the existing saturation floor helps but bright sunlit
   leaves can still read high-saturation. HSV (tightened hue/sat/value
   bands) stays the primary gate — see [Tuning the HSV thresholds](#tunable-parameters).
   `LANE_FOLLOW_USE_LAB_GATE` (default `False`) adds an optional secondary
   AND gate in LAB color space (a*/b* chrominance only) for the divider
   mask, if HSV+shape+geometry alone prove insufficient in the field.
3. **Shape — aspect ratio + solidity.** Tape is elongated and smooth;
   foliage clumps are compact and full of small gaps between leaves.
   `contour_shape_ok()` rejects any contour whose bounding-rectangle
   long/short side ratio is below `*_MIN_ASPECT_RATIO` (default `2.0`) or
   whose `area / convex-hull area` (solidity) is below `*_MIN_SOLIDITY`
   (default `0.7`), separately configurable for the white and divider
   masks.
4. **Temporal — frame-to-frame plausibility.** Before accepting any
   detection (divider or either white boundary), its position is compared
   against the last confidently-accepted position for that same feature
   (`is_plausible()`, gated by `LANE_FOLLOW_CONTINUITY_MAX_JUMP_PX`/
   `_DIVIDER_CONTINUITY_MAX_JUMP_PX`, default `40` px) — a stray blob that
   passes every other filter will still typically land far from where the
   real feature was last seen.

**In debug mode** (`LANE_FOLLOW_DEBUG_MASKS = True`), the overlay image
grows taller to show four labeled strips under the main view: the raw
divider mask, the filtered (post-trapezoid/shape) divider mask, the raw
white mask, and the filtered white mask — so you can see exactly what the
background-rejection layers removed, which is the fastest way to re-tune
HSV/shape thresholds against real footage. `OVERLAY_IMAGE = True` alone
(without `LANE_FOLLOW_DEBUG_MASKS`) still shows the annotated camera view
(ROI box, divider/own/far/target markers, state/steering/throttle text)
without the extra mask strips, for normal driving.

## (e) State flow: button click → steering output

```
browser click "LANE FOLLOWING"
  -> fetch POST /api/mode {"mode": "lane_follow"}   (LaneToggleServer, Flask thread)
  -> LaneToggleServer.mode = CVMode.LANE_FOLLOW      (under a lock)
  -> [next vehicle-loop tick]
  -> LaneToggleServer.run_threaded(cv_img) returns ('lane_follow', <current lane>)
  -> Vehicle.update_parts() writes V.mem['lane/mode'] / V.mem['lane/select']
     (the normal outputs=[...] mechanism -- LaneToggleServer never
     touches V.mem directly, it has no knowledge of V/Vehicle at all)
  -> [same tick, later in the part list]
  -> CVPilot.run(cam_img, mode='lane_follow', lane_select=<...>)
     reads those as its 2nd/3rd positional inputs (CV_CONTROLLER_INPUTS)
  -> CVPilot._set_mode(LANE_FOLLOW): resets both strategies' gap-hold/PD
     state, starts a short steering blend (CV_PILOT_MODE_TRANSITION_RAMP_SEC)
  -> CVPilot dispatches to LaneFollowStrategy.process(cam_img)
  -> steering, throttle returned as CVPilot's own outputs
     (pilot/steering, pilot/throttle -- same as Stage 1, unchanged)
  -> DriveMode part (complete.py) merges pilot vs. user steering/throttle
     based on the web UI's user-mode dropdown, same as always
```

State changes take effect on the *next* vehicle-loop tick after the POST
(bounded by `1 / DRIVE_LOOP_HZ`, typically ~50ms at 20Hz) — a one-frame
lag is expected, not a bug.

## Web interface

`LaneToggleServer` (Flask) serves a small page with MODE (line/lane) and
LANE (left/right) buttons plus a live MJPEG feed of whatever `CVPilot`
already produced this tick (including its debug overlay, when enabled).

**Camera ownership:** `LaneToggleServer` never touches the DepthAI device
and never opens a second device handle or queue consumer. The DonkeyCar
camera Part (`OakD`) remains the sole reader of the DepthAI output queue.
`LaneToggleServer` is strictly downstream — it only displays whatever
frame the main vehicle loop hands it each tick via `run_threaded(cv_img)`,
the same pattern the built-in `donkeycar.parts.web_controller.web.WebFpv`
class already uses for its own MJPEG feed.

**Thread safety:** the shared frame buffer (`img_arr`) is a single
reference swap, atomic under the GIL — no lock needed, same reasoning
`WebFpv` already relies on. `mode`/`lane_select` go through a small lock
since both a Flask request thread (button POSTs) and the vehicle-loop
thread touch them. The vehicle loop never blocks on this Part:
`run_threaded()` only ever does two cheap attribute reads/writes, never
touches the network — the actual HTTP/MJPEG work happens entirely inside
Flask's own request-handler threads, in the Part's own background thread
(`update()`), completely separate from the vehicle loop's thread.

**Routes:** `GET /` (the toggle page), `GET /video` (MJPEG stream),
`POST /api/mode` / `POST /api/lane` (toggle buttons — LANE only accepts
`left`/`right`; the buttons are disabled client-side whenever MODE isn't
`lane_follow`), `GET /api/state` (current mode/lane, polled by the page
every second so a second open tab stays in sync).

## (c) Running it

### In DonkeySim

1. Set `DONKEY_GYM = True` (and the gym env fields) as usual, plus:
   ```python
   CV_CONTROLLER_MODULE = "donkeycar.parts.cv_pilot"
   CV_CONTROLLER_CLASS = "CVPilot"
   CV_CONTROLLER_INPUTS = ['cam/image_array', 'lane/mode', 'lane/select']
   LANE_TOGGLE_WEB_ENABLED = True
   LANE_TOGGLE_WEB_PORT = 8891   # default; change only if it collides with something else on your machine
   ```
2. `python manage.py drive`, open the web UI (`http://localhost:8887/drive`
   or your gym host's equivalent), switch to autopilot mode.
3. Open `http://localhost:8891/` in another tab (or another device on the
   same network, using the host's address instead of `localhost`) — this
   is the MODE/LANE toggle page. It defaults to `LINE FOLLOWING`; click
   `LANE FOLLOWING` to switch, then `LEFT LANE`/`RIGHT LANE` to pick a
   lane.
4. **Caveat, same as Stage 1's but sharper here:** no stock DonkeySim track
   is confirmed to have this track's white-boundary/teal-divider visual
   design, and **white-boundary detection in particular has never been
   validated in sim at all** (unlike the divider detection, inherited from
   already-working Stage 1 code). Confirm your sim track actually renders
   something white-tape-like the mask can pick up before trusting any
   lane-following results from it — if it doesn't, this is a blocking
   prerequisite (a custom track/scene), not a tuning task.

### On the physical car (OAK-D)

Follow `center_line_follower_run_steps.md` steps 0-4 unchanged (hardware
setup, udev rule, `depthai` install, project creation, OAK-D smoke test,
starting `manage.py drive`) — none of that changed for Stage 2. Then:

1. In `myconfig.py`, same as the sim config above
   (`CV_CONTROLLER_MODULE`/`CLASS`/`INPUTS`, `LANE_TOGGLE_WEB_ENABLED`).
2. Open `http://<hostname-or-ip>.local:8891/` on another device on the
   same network (same network reachability requirements as the main web
   UI on port 8887).
3. Re-tune `LANE_FOLLOW_WHITE_COLOR_LOW/HIGH` and `LANE_FOLLOW_HALF_WIDTH_SEED`
   against real footage before trusting lane-following on the real track —
   see [Sim-to-real tunables](#sim-to-real-tunables) below.
4. Recommended first-drive sequence, mirroring Stage 1's: start in
   `LINE FOLLOWING` mode at low throttle to confirm the base pipeline
   still works on this car/mount, then switch to `LANE FOLLOWING` at the
   same low throttle and low speed, watching the debug overlay
   (`OVERLAY_IMAGE = True`, and `LANE_FOLLOW_DEBUG_MASKS = True` while
   actively re-tuning) before raising throttle.

## (d) Sim-to-real tunables

Ranked by how much they're expected to need retuning when moving from
DonkeySim to the physical car:

| Parameter | Why it's sensitive |
|---|---|
| `LANE_FOLLOW_WHITE_COLOR_LOW/HIGH` | **Most sensitive of all.** Never validated against either sim or real footage — this is genuinely new detection, unlike the divider thresholds (inherited working code). Retune first, with `scripts/hsv_picker.py` against real outdoor footage, specifically sampling background foliage too. |
| `LANE_FOLLOW_HALF_WIDTH_SEED` | A physical hand-measurement of half the lane width in pixels, specific to your track's tape spacing and camera mount. No safe universal default — the shipped placeholder (`60`) is expected to be wrong for your track. |
| `LANE_FOLLOW_ROI_TOP_HALF_WIDTH_FRAC`/`_BOTTOM_HALF_WIDTH_FRAC` | The trapezoid geometry depends on camera mount height/angle/FOV, which differs between sim and the real OAK-D. |
| `LANE_FOLLOW_DIVIDER_COLOR_LOW/HIGH` | Starts equal to `CENTER_LINE_COLOR_LOW/HIGH` (already sim/real-validated from Stage 1), but is an independent knob since the lane-following ROI may see the divider under different lighting/apparent width. |
| `LANE_FOLLOW_WHITE_MIN_ASPECT_RATIO/_MIN_SOLIDITY`, `*_MORPH_KERNEL` | Real foliage's exact shape/texture (vs. whatever sim renders as background, if anything) determines how tight these need to be. |
| `LANE_FOLLOW_STEER_KP/KD` | Servo response and tire grip differ between sim physics and the real car, same as Stage 1's `CENTER_LINE_STEER_KP/KD`. |
| `LANE_FOLLOW_THROTTLE` | Always retune per-vehicle; start much lower on the real car than in sim. |

## Tunable parameters

Every constant has a `DEFAULT_*` at the top of `lane_follower.py`
(`cv_pilot.py` for the `CV_PILOT_*` ones, `lane_toggle_server.py` for the
web server ones), and can be overridden by the same-named constant in
`myconfig.py` — a commented reference copy of all of them lives in
`donkeycar/templates/cfg_cv_control.py`, right after Stage 1's
`CENTER_LINE_*` block. See the [Sim-to-real tunables](#sim-to-real-tunables)
table above for which ones matter most when moving off sim; see
[Background/foliage rejection](#backgroundfoliage-rejection) for the
`*_MIN_ASPECT_RATIO`/`_MIN_SOLIDITY`/`_CONTINUITY_MAX_JUMP_PX`/
`TRAPEZOID_*` group specifically.

| Group | Parameters |
|---|---|
| ROI | `ROI_Y_TOP_FRAC`, `ROI_Y_BOTTOM_FRAC` |
| Divider detection | `DIVIDER_COLOR_LOW/HIGH`, `DIVIDER_MORPH_KERNEL`, `DIVIDER_MIN_ASPECT_RATIO`, `DIVIDER_MIN_SOLIDITY`, `DIVIDER_CONTINUITY_MAX_JUMP_PX` |
| White detection | `WHITE_COLOR_LOW/HIGH`, `WHITE_MORPH_KERNEL`, `WHITE_MIN_ASPECT_RATIO`, `WHITE_MIN_SOLIDITY`, `CONTINUITY_MAX_JUMP_PX`, `MIN_SEPARATION_FRACTION_OF_HALF_WIDTH` |
| Contour area | `MIN_AREA_FRACTION` (shared by both masks) |
| Trapezoid ROI | `TRAPEZOID_ENABLED`, `ROI_TOP_HALF_WIDTH_FRAC`, `ROI_BOTTOM_HALF_WIDTH_FRAC` |
| LAB escape hatch | `USE_LAB_GATE`, `DIVIDER_LAB_A_LOW/HIGH`, `DIVIDER_LAB_B_LOW/HIGH` |
| Half-width estimator | `HALF_WIDTH_SEED`, `HALF_WIDTH_EMA_ALPHA`, `HALF_WIDTH_CLAMP_BAND`, `EMA_UPDATE_STEER_THRESHOLD` |
| Steering | `STEER_KP`, `STEER_KD`, `ERROR_SMOOTHING_ALPHA` |
| Throttle | `THROTTLE`, `THROTTLE_LOST_MIN` |
| Gap timing | `HOLD_TIME_SEC`, `LOST_TIME_SEC` |
| Debug | `DEBUG_MASKS` (this file's own; `OVERLAY_IMAGE` is shared/unprefixed, same as Stage 1) |
| CVPilot dispatcher | `CV_PILOT_THROTTLE_LOST_MIN`, `CV_PILOT_MODE_TRANSITION_RAMP_SEC` |
| Web toggle server | `LANE_TOGGLE_WEB_ENABLED`, `LANE_TOGGLE_WEB_PORT` |

(All except the last two rows are prefixed `LANE_FOLLOW_` in `myconfig.py`,
e.g. `LANE_FOLLOW_WHITE_COLOR_LOW`.)
