# Changelog

Running log of how the autonomous-behavior code evolved on this car, and
what specific feedback drove each change. Kept as reference material for
future iterations and future Claude sessions working on this codebase — not
just a commit log, but the *why* behind each change.

Progression: **line following** (Stage 1, current) -> lane following
(Stage 2) -> two-way road navigation with obstacle avoidance (Stage 3).

Template for new entries:

```
## Iteration N (YYYY-MM-DD)

**Feedback from physical test:** what the user reported.
**Change:** what was actually modified (files/parts/config).
**Why:** the reasoning connecting the feedback to the change — not just
what changed, but why this fix addresses the root cause rather than the
symptom.
```

---

## Iteration 1 (2026-07-13)

**Feedback:** None yet — this is the initial implementation, not yet tested
on the physical car.

**Change:** Added Stage 1 line following:
- `mycar/parts/line_follower.py` — `LineFollower` (vision: ROI crop +
  threshold + contour centroid -> `line/x_norm`, `line/found`),
  `PSteeringController` (proportional control -> `pilot/angle`),
  `LineFollowThrottle` (constant throttle gated by consecutive lost-line
  frames -> `pilot/throttle`).
- `mycar/manage.py` — added an `elif model_type == 'line_follow':` branch
  alongside the existing `if model_path:` (Keras pilot) block, so the line
  follower is a drop-in alternative pilot writing to the same `pilot/angle`
  / `pilot/throttle` keys. No existing code was modified or removed.
- `mycar/myconfig.py` — added `LINE_FOLLOW_*` / `LINE_*` config block.
- `mycar/docs/line_following.md`, `mycar/docs/sensor_integration_guide.md`.
- `git init` on `mycar/` (wasn't a repo before) so future iterations have
  real diffs backing this log.

**Why:** Chose to extend `manage.py` rather than write a standalone script
so the mission automatically inherits DonkeyCar's existing mode arbitration
(`user` / `local_angle` / `local`), F710 mode-toggle and E-stop wiring, and
recording/web-stream infrastructure — all already calibrated on this car —
instead of re-implementing safety logic from scratch. Split the mission into
three small parts (vision / steering / throttle) instead of one monolithic
part specifically so Stage 2 (lane following) can replace just the vision
part while reusing the steering controller unchanged.

**Next:** Run `python3 manage.py drive --js --type=line_follow` on the car,
starting in `local_angle` mode per the safety procedure in
`docs/line_following.md`. Report back: does it detect the line at all
(check `LINE_IS_DARK`/`LINE_THRESHOLD` against actual track lighting first
via the FPV stream), does steering oscillate or lag (tune
`LINE_STEERING_KP`), does it lose the line on curves (check
`LINE_FOLLOW_ROI_TOP`/`BOTTOM` and `LINE_MIN_CONTOUR_AREA`).

## Iteration 2 (2026-07-13)

**Feedback:** Before the first physical test — the track's actual line is a
**dashed yellow** line, not the generic solid dark/light line Iteration 1
assumed.

**Change:**
- `parts/line_follower.py` — `LineFollower` now supports `LINE_DETECT_MODE =
  "HSV_COLOR"` (new default), which thresholds on hue/saturation/value
  (`LINE_HSV_LOWER`/`LINE_HSV_UPPER`) instead of grayscale brightness. The
  old brightness-threshold path is kept as `LINE_DETECT_MODE = "GRAYSCALE"`
  for future non-colored tracks. Also added dash-gap handling: it now holds
  the last known `line/x_norm` (reporting `line/found=True`) for up to
  `LINE_DASH_HOLD_FRAMES` consecutive missed-detection frames before
  reporting a genuine loss.
- `myconfig.py` — added `LINE_DETECT_MODE`, `LINE_HSV_LOWER`,
  `LINE_HSV_UPPER`, `LINE_DASH_HOLD_FRAMES`; repurposed `LINE_IS_DARK`/
  `LINE_THRESHOLD` as `GRAYSCALE`-mode-only.
- `docs/line_following.md` — documented both detect modes and the dash-hold
  behavior.

**Why:** Grayscale intensity thresholding assumes the line differs from the
floor mainly in *brightness*; yellow tape/paint on a light-colored floor
isn't guaranteed to be reliably darker or lighter, so the color itself
(hue) is a more robust discriminator than luminance. Separately, with the
original single-frame logic every gap between dashes would have made
`line/x_norm` snap to `0.0` and `line/found` go `False` for that frame —
`PSteeringController` would steer toward straight on every gap (visible
zig-zag at speed), and enough consecutive gap frames would trip
`LINE_LOST_FRAMES_STOP` and cut throttle entirely on a *correctly*
functioning dashed line. Holding the last known position across a bounded
gap fixes the root cause (single-frame detection has no memory) rather than
just loosening `LINE_MIN_CONTOUR_AREA` or `LINE_LOST_FRAMES_STOP`, which
wouldn't have addressed the steering snap.
