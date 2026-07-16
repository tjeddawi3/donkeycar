# LineFollowerCV

A classical computer-vision line follower for DonkeyCar: no neural net, just
OpenCV color thresholding + contour detection + a proportional steering
controller. Built for a track where the **edges are white tape** and the
**center is marked with intermittent bits of yellow tape** — the goal is to
track the yellow center markers.

Code: [`line_follower_cv.py`](line_follower_cv.py), class `LineFollowerCV`.

## Pipeline

```
frame (RGB)
  -> crop to bottom ROI_TOP_FRAC..100% of rows      (ground ahead of the car)
  -> HSV convert [+ optional CLAHE on V for glare]  ("Mask generation")
  -> cv2.inRange(HSV_LOW, HSV_HIGH)                 (yellow mask)
  -> morphological OPEN then CLOSE                  (denoise, bridge gaps)
  -> cv2.findContours, filter by area
  -> pick the contour closest to last frame's position (fork handling)
  -> centroid (cv2.moments) -> normalized horizontal error
  -> steering = clamp(Kp*error + Kd*d(error)/dt), rate-limited
  -> throttle = constant
```

### Why HSV, not Otsu, is the default

The track has **two** tape colors in frame (white edges, yellow center).
Yellow and white are trivially separable by **hue + saturation** — yellow
has real saturation, white is desaturated regardless of hue — but they are
generally *not* separable by brightness alone, since both are likely lighter
than the ground. So:

- `MASK_MODE = "HSV"` (default) is the one that actually works on this
  track. The saturation floor in `HSV_LOW` is the specific knob keeping the
  mask off the white edge tape — if the car starts tracking the edge
  instead of the center, raise that number first.
- `MASK_MODE = "OTSU"` (grayscale + Otsu's threshold) is included because it
  was one of the requested techniques, but it's **experimental** here: it
  can't tell yellow from white, so it's only useful for quick troubleshooting
  or a single-tape-color track, not as a default or an automatic glare
  fallback.
- Glare is instead handled by `APPLY_CLAHE`, which normalizes local
  brightness on the HSV *Value* channel only, before thresholding — this
  keeps hue/saturation (and thus yellow-vs-white discrimination) intact
  instead of collapsing to a brightness-only decision the way an Otsu
  fallback would.

### Control law

`steering = clamp(STEERING_SIGN * (Kp*error_norm + Kd*d(error_norm)/dt))`,
then rate-limited by `MAX_STEERING_DELTA` per frame.

- Error is normalized to the image half-width (`error_norm` in roughly
  `[-1, 1]`), so `Kp` doesn't need to be re-derived if resolution changes
  between sim and the real camera — only the color thresholds do.
- `Kp` (`STEERING_KP`, default `0.6`): "line at the edge of frame → ~60%
  steering" is the tuning anchor. Raise it if the car drifts far before
  correcting; lower it if it oscillates.
- `Kd` (`STEERING_KD`, default `0`, off): only turn this on if `Kp` alone
  starts to overshoot/oscillate.
- No integral term — there's no meaningful steady-state bias to accumulate
  correction for here, and it's one more thing to detune. A persistent
  one-sided drift (off-center camera, steering trim) is fixed directly via
  `TARGET_PIXEL` / `STEERING_TRIM` instead.
- Throttle is **strictly constant** (`THROTTLE_CONSTANT`) — only steering
  reacts to the line. See the sharp-curves row below for the tradeoff this
  implies.

## Failure modes and how the code degrades

| Situation | Behavior |
|---|---|
| **Line briefly missing** (dashed-tape gap, momentary occlusion) | Holds the last steering command at constant throttle for `LINE_LOST_GRACE_FRAMES` frames (`GRACE` state). |
| **Line missing longer** | After the grace period, throttle drops to 0 and steering sweeps sinusoidally (`±SEARCH_STEERING_AMPLITUDE`, period `SEARCH_SWEEP_FRAMES`) looking for the line (`SEARCH` state), for up to `SEARCH_TIMEOUT_FRAMES`. |
| **Line never comes back** | Stops for good (`STOPPED`: steering and throttle both 0) — requires manual restart. |
| **Glare / lighting variation** | Morphological CLOSE bridges small mask gaps from a glare streak. `APPLY_CLAHE` normalizes brightness before thresholding so yellow stays distinguishable from white edge tape and ground even under uneven light. |
| **Sharp curves** | `MAX_STEERING_DELTA` smooths the correction so a single noisy reading can't jerk the wheel. Because throttle is fixed by design, a very sharp curve at a high `THROTTLE_CONSTANT` can still outrun the steering response — the fix is a lower constant throttle for that track, not a looser clamp. |
| **Forks / multiple yellow blobs in frame** | The contour closest to the previous frame's tracked position is chosen, not the largest — keeps the car committed to the branch/segment it was already on instead of zig-zagging between two blobs. This Part has no semantic notion of "which branch to take"; true fork decision-making is out of scope. |

## Tunable parameters

Every constant below has a `DEFAULT_*` at the top of `line_follower_cv.py`
and can be overridden by setting the same name in `myconfig.py` — the class
reads `getattr(cfg, 'NAME', DEFAULT_NAME)`, so it runs out of the box and
every knob is still reachable without touching the Part's code.

| Group | Parameters | Sim → real notes |
|---|---|---|
| ROI | `ROI_TOP_FRAC` | Should transfer if camera mount angle is similar. |
| Detection | `MASK_MODE`, `HSV_LOW`, `HSV_HIGH`, `OTSU_INVERT`, `APPLY_CLAHE`, `CLAHE_CLIP_LIMIT` | **Retune first.** Lighting and the exact yellow tint will differ; re-pick `HSV_LOW`/`HSV_HIGH` for the real camera. |
| Morphology | `MORPH_KERNEL_SIZE` | Usually transfers; bump up if the real camera is noisier. |
| Contour filtering | `MIN_CONTOUR_AREA`, `MAX_CONTOUR_AREA`, `CONFIDENCE_THRESHOLD` | Re-check if the real camera's resolution differs from sim's. |
| Control | `TARGET_PIXEL`, `STEERING_KP`, `STEERING_KD`, `STEERING_SIGN`, `MAX_STEERING_DELTA`, `STEERING_TRIM` | `error_norm` is resolution-independent so `STEERING_KP` should mostly transfer; **check `STEERING_SIGN`** — real servo wiring can invert the direction convention vs. sim. |
| Throttle | `THROTTLE_CONSTANT` | Start much lower on the real car than in sim. |
| Line-lost / search | `LINE_LOST_GRACE_FRAMES`, `SEARCH_STEERING_AMPLITUDE`, `SEARCH_SWEEP_FRAMES`, `SEARCH_TIMEOUT_FRAMES` | Usually transfers. |
| Debug | `OVERLAY_DEBUG` | Draws the ROI box, mask overlay (green tint), centroid crosshair, and current state onto the output image — view it live via the web UI's pilot-image pane while tuning. |

## Running it

This Part is a drop-in replacement for `donkeycar.parts.line_follower.LineFollower`
in the existing `donkeycar/templates/cv_control.py` template — that template's
`add_cv_controller()` already dynamically imports whatever module/class is
named in config, so **no template or `manage.py` edits are needed**. In your
`myconfig.py`:

```python
CV_CONTROLLER_MODULE = "donkeycar.parts.line_follower_cv"
CV_CONTROLLER_CLASS = "LineFollowerCV"

# then override any tunables from the table above, e.g.:
HSV_LOW = (20, 100, 100)
HSV_HIGH = (35, 255, 255)
THROTTLE_CONSTANT = 0.2
OVERLAY_DEBUG = True
```

### In DonkeySim

1. Set `DONKEY_GYM = True` (and the gym env fields) in `myconfig.py` as usual.
2. `python manage.py drive`, open the web UI, switch to autopilot mode.
3. Watch the pilot-image pane (`OVERLAY_DEBUG = True`) while driving the
   yellow-marked track, and adjust `HSV_LOW`/`HSV_HIGH` until the green mask
   overlay cleanly covers the yellow bits and nothing else.

### On the physical car

1. Real lighting and tape will differ from sim, so `HSV_LOW`/`HSV_HIGH` need
   re-tuning. This repo doesn't ship an interactive slider-based picker, so
   tune iteratively: set `OVERLAY_DEBUG = True`, run `python manage.py
   drive`, and watch the green mask overlay in the web UI's pilot-image
   pane. Widen/narrow the hue range and raise the saturation floor in
   `HSV_LOW` between runs until only the yellow bits light up green and the
   white edge tape and ground stay unmasked.
2. Update `myconfig.py` with the new thresholds, and set `THROTTLE_CONSTANT`
   much lower than in sim for the first test.
3. Double-check `STEERING_SIGN` — flip it if the car steers the wrong way
   before touching any other control constant.
4. Re-run the same drive test, watching the overlay, and only then raise
   throttle.

## Known limitations (by design)

- Throttle is strictly constant — it does not slow down for curves or low
  detection confidence. Compensate by lowering `THROTTLE_CONSTANT` for
  tighter tracks rather than expecting the code to do it.
- No semantic fork/branch decision-making — only "stay consistent with
  where the line was last seen."
- `MASK_MODE = "OTSU"` cannot distinguish the yellow center line from the
  white edge tape on this track; treat it as a troubleshooting mode only.
