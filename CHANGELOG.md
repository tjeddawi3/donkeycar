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
