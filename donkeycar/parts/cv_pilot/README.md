# CV Pilot — classical-CV line & lane following for DonkeyCar

A two-stage OpenCV autopilot (no neural nets) for a DonkeyCar with a Luxonis
OAK-D camera:

* **Stage 1 — LINE following** (implemented): follow the intermittent
  greenish-blue tape down the center of the track.
* **Stage 2 — LANE following** (designed, plugs in behind the same
  interface): drive inside the chosen lane between the white boundary tape
  and the teal center divider, selectable LEFT/RIGHT from a web page.

Everything is **additive and flag-gated**: with `CV_PILOT_ENABLED = False`
(or absent) your car behaves exactly stock, and the manual-drive path is
untouched even when it's enabled.

---

## Architecture

```
OakDRgbCamera (threaded, SOLE DepthAI consumer)
  │  outputs: cam/image_array (RGB 426x240), cam/timestamp
  │  also writes every raw frame -> SharedFrameBuffer
  ▼
UserPilotCondition (stock)  ── run_pilot ──┐
                                           ▼
CVWebServer (threaded, Flask on :8891)   CVPilot (run_condition='run_pilot')
  outputs: cv/strategy, cv/lane  ──────►   inputs: cam/image_array, cam/timestamp,
  MJPEG stream <- SharedFrameBuffer                cv/strategy, cv/lane
                                           outputs: pilot/angle, pilot/throttle,
                                                    cv/image_array (overlay)
                                           also writes overlay -> SharedFrameBuffer
                                           ▼
                                   DriveMode (stock) -> steering/throttle -> drivetrain
```

* The **camera part is the only DepthAI consumer**. The Flask MJPEG stream
  reads from `SharedFrameBuffer` (a lock-protected latest-frame mailbox) —
  there is no second camera handle anywhere.
* Frames are **RGB end-to-end** (color order set on the OAK-D itself). All
  HSV conversions use `cv2.COLOR_RGB2HSV`. The only RGB→BGR conversion is
  inside the JPEG encoder for the stream.
* Autonomy is engaged with the **stock mode switch** (web UI on :8887 or
  joystick): `local_angle` = CV steers while you throttle (use this first!),
  `local` = CV steers and throttles.

Files:

| File | What it is |
|---|---|
| `camera.py` | `OakDRgbCamera` — minimal RGB-only OAK-D part, fail-loud init |
| `tuning.py` | `CVSettings` — every tunable constant, with defaults and docs |
| `vision.py` | pure OpenCV helpers: ROI, masks, contours, PD controller, gap-hold, plausibility gate |
| `strategies.py` | `StrategyBase` pipeline skeleton + `LineFollowStrategy` (+ stage-2 `LaneFollowStrategy`) |
| `pilot.py` | `CVPilot` — the vehicle part; never raises, safe-stops on any fault |
| `web.py` | `SharedFrameBuffer` + `CVWebServer` — Flask toggle page + MJPEG on :8891 |

---

## Install (on the Pi)

```bash
# 1. this branch of donkeycar, installed editable
cd ~/donkeycar && git checkout LL-Following && pip install -e .

# 2. the two optional runtime deps this feature needs
pip install depthai flask

# 3. a car app, if you don't have one (default 'complete' template)
donkey createcar --path ~/mycar
```

> `CAMERA_TYPE` must **not** be set to `"OAKD"` — the stock OAK-D part has
> startup-crash bugs; this package brings its own camera part and ignores
> `CAMERA_TYPE` entirely when enabled.

## Wiring: three edits to `~/mycar/manage.py`

**Edit 1 — camera.** Find the line `add_camera(V, cfg, camera_type)` in
`drive()` and replace it with:

```python
    if getattr(cfg, 'CV_PILOT_ENABLED', False):
        # CV pilot camera: minimal RGB-only OAK-D part. Sole DepthAI consumer.
        from donkeycar.parts.cv_pilot.camera import OakDRgbCamera
        from donkeycar.parts.cv_pilot.web import SharedFrameBuffer
        cv_frame_buffer = SharedFrameBuffer()
        V.add(OakDRgbCamera(width=cfg.IMAGE_W, height=cfg.IMAGE_H,
                            fps=cfg.CAMERA_FRAMERATE,
                            device_id=getattr(cfg, 'OAKD_ID', None),
                            frame_buffer=cv_frame_buffer),
              inputs=[], outputs=['cam/image_array', 'cam/timestamp'],
              threaded=True)
    else:
        cv_frame_buffer = None
        add_camera(V, cfg, camera_type)
```

**Edit 2 — show the pilot overlay in the stock :8887 web UI.** Find the
`UserPilotCondition` add:

```python
    V.add(UserPilotCondition(show_pilot_image=getattr(cfg, 'SHOW_PILOT_IMAGE', False)),
          inputs=['user/mode', "cam/image_array", "cam/image_array_trans"],
          outputs=['run_user', "run_pilot", "ui/image_array"])
```

and change it to:

```python
    pilot_image_key = 'cv/image_array' if getattr(cfg, 'CV_PILOT_ENABLED', False) \
                      else 'cam/image_array_trans'
    V.add(UserPilotCondition(show_pilot_image=getattr(cfg, 'SHOW_PILOT_IMAGE', False)),
          inputs=['user/mode', 'cam/image_array', pilot_image_key],
          outputs=['run_user', 'run_pilot', 'ui/image_array'])
```

**Edit 3 — the CV parts.** Immediately AFTER the block from Edit 2 (before
the `class LedConditionLogic` definition), insert:

```python
    if getattr(cfg, 'CV_PILOT_ENABLED', False):
        from donkeycar.parts.cv_pilot.web import CVWebServer
        from donkeycar.parts.cv_pilot.pilot import CVPilot
        # Flask page: LINE<->LANE and LEFT<->RIGHT toggles + MJPEG stream.
        # No run_condition: toggles must stay live in manual mode too.
        V.add(CVWebServer(cv_frame_buffer,
                          port=getattr(cfg, 'CV_WEB_PORT', 8891),
                          initial_strategy=getattr(cfg, 'CV_INITIAL_STRATEGY', 'line'),
                          initial_lane=getattr(cfg, 'CV_INITIAL_LANE', 'center')),
              inputs=[], outputs=['cv/strategy', 'cv/lane'], threaded=True)
        # The CV autopilot, in the standard autopilot slot.
        V.add(CVPilot(cfg, frame_buffer=cv_frame_buffer),
              inputs=['cam/image_array', 'cam/timestamp', 'cv/strategy', 'cv/lane'],
              outputs=['pilot/angle', 'pilot/throttle', 'cv/image_array'],
              run_condition='run_pilot')
```

That's all. Run without `--model` so `CVPilot` is the only writer of
`pilot/*`.

## `~/mycar/myconfig.py` block

```python
# ###########################################################################
# ####  CV PILOT (branch LL-Following)  —  see donkeycar/parts/cv_pilot  ####
# ###########################################################################
CV_PILOT_ENABLED = True     # master switch; False = fully stock car
IMAGE_W = 426               # OAK-D preview size (downscaled on the camera VPU
IMAGE_H = 240               #  — the Pi never sees a 12MP frame)
CAMERA_FRAMERATE = 20       # match DRIVE_LOOP_HZ
SHOW_PILOT_IMAGE = True     # show the annotated overlay in the :8887 UI
CV_WEB_PORT = 8891          # the toggle/stream page (8887/8890 are taken)

# --- the vision tunables (defaults live in cv_pilot/tuning.py; uncomment
# --- and change any of them here when tuning on the real track) ---
# CV_ROI_TOP_FRAC = 0.60            # TUNE FIRST: raise/lower the ROI top
# CV_LINE_HSV_LOW = (80, 80, 60)    # teal tape lower (H,S,V); H is 0..179
# CV_LINE_HSV_HIGH = (105, 255, 255)
# CV_STEERING_KP = 1.5              # weaves -> lower; corners too wide -> raise
# CV_STEERING_KD = 0.2
# CV_THROTTLE = 0.18
# CV_GAP_HOLD_FRAMES = 15           # frames to coast through tape gaps (20/s)
# CV_GAP_DECAY_FRAMES = 10
# CV_MORPH_KERNEL_PX = 5
# CV_MIN_CONTOUR_AREA_FRAC = 0.0015
# CV_MAX_CONTOUR_AREA_FRAC = 0.25
# CV_MAX_ASPECT = 6.0
# CV_MAX_OFFSET_JUMP = 0.5
# CV_PLAUSIBILITY_REJECT_FRAMES = 5
# CV_STALE_FRAME_SEC = 0.5
# --- stage 2 (lane following) ---
# CV_WHITE_HSV_LOW = (0, 0, 180)
# CV_WHITE_HSV_HIGH = (179, 60, 255)
# CV_LANE_WIDTH_FRAC = 0.35
# CV_HIST_SMOOTH_PX = 15
# CV_MIN_BOUNDARY_MASS_FRAC = 0.002
# CV_LANE_WIDTH_EMA_ALPHA = 0.05
# CV_LOW_CONF_MAX_FRAMES = 10
```

---

## Driving

1. `cd ~/mycar && python manage.py drive`
2. Open `http://<car-ip>:8887` — the stock UI. Confirm **manual driving
   works** before anything else.
3. Open `http://<car-ip>:8891` — the CV page: live camera stream, current
   MODE/LANE, and the two toggle buttons. (LANE only matters in lane mode;
   the button is dimmed in line mode.)
4. In the :8887 UI switch mode to **`local_angle`**: the CV pilot steers,
   you control throttle. This is the safest way to validate steering.
5. Switch to **`local`** for full autonomy at `CV_THROTTLE`.

### How stage 1 works (beginner tour)

Every camera frame:

1. **ROI crop** — keep only the bottom 40% of the image (fractions, not
   pixels). Grass/shrubs/trees live at the horizon, so this one cheap step
   removes most foliage before any color math happens.
2. **HSV mask** — convert the ROI to HSV and keep pixels in the teal band
   (hue 80–105, saturation ≥ 80). Foliage green has a lower hue and much
   lower saturation outdoors; white tape has almost no saturation — both
   fall outside the box.
3. **Cleanup** — morphological open/close deletes speckle and heals small
   holes in the tape blob.
4. **Blob filter** — contours that are too small (leaf glints), too big
   (a bush), or too wide-and-flat (a vegetation smear) are discarded.
5. **Centroid → offset** — the largest surviving blob's center, mapped to
   [-1, +1] around the frame center.
6. **Plausibility gate** — a detection that teleports (> 0.5 offset jump in
   one frame) is rejected for a few frames; real tape moves smoothly.
7. **Steering** — `clamp(KP·offset + KD·Δoffset)`, constant throttle.
8. **Gap-hold** — the center tape is dashed on purpose, so "no tape this
   frame" is normal: hold the last steering for `CV_GAP_HOLD_FRAMES`, then
   ramp throttle to zero over `CV_GAP_DECAY_FRAMES`. The moment tape
   reappears, tracking resumes instantly. A gap is never an error.

The overlay (both web UIs) shows the ROI box, the matched mask tinted
magenta, the centroid dot, and a HUD line:
`LINE | CENTER | TRACKING | off=+0.12 str=+0.18 thr=0.18`.

### Stage 2 design (implemented next, no rewrite)

`LaneFollowStrategy` replaces its current safe stub (which follows the
center tape) and reuses the whole `StrategyBase` skeleton; only the
detection step differs:

* white mask (any hue, low S, high V) → smoothed **column histogram** →
  strongest column on each side of the divider = the two boundaries;
* teal divider centroid exactly as stage 1;
* lane-center target for the chosen lane, offset fed to the **same**
  controller. LEFT/RIGHT (from the web page) picks which side.

Single-visible-boundary fallback chain (for lane = RIGHT; LEFT mirrors;
`W` = lane width in pixels, auto-calibrated by EMA whenever a divider +
boundary pair is visible):

| # | Visible | Target | Confidence |
|---|---|---|---|
| 1 | divider + right white | midpoint | full |
| 2 | both whites, no divider | midpoint(est. divider, right) | high |
| 3 | right white only | `right_x − W/2` | medium |
| 4 | divider only | `divider_x + W/2` | medium |
| 5 | far-side white only | `left_x + 1.5·W` (≤ 10 frames) | low |
| 6 | nothing | gap-hold | — |

Why case 3 is the primary curve strategy: on a sharp curve the *outer*
boundary is precisely the one that stays in frame, and at a fixed ROI
depth the lane's pixel width is nearly constant, so one boundary + W is a
reliable center estimate. The divider can't be primary because it is
discontinuous by design; holding heading drifts off a tightening curve.

---

## Tuning guide (in this order)

| Knob | Symptom → change |
|---|---|
| `CV_ROI_TOP_FRAC` | foliage/horizon visible in the ROI box → raise (e.g. 0.65); tape lost too early in gaps → lower |
| `CV_LINE_HSV_LOW/HIGH` | grass tinted magenta in the overlay → raise low hue 80→85 and/or low S 80→100; tape not fully tinted → widen the band / lower S floor |
| `CV_STEERING_KP` | weaving side to side → lower; drifting wide in corners → raise |
| `CV_THROTTLE` | start at 0.18 and only raise once steering is solid |
| `CV_GAP_HOLD_FRAMES` | car stops inside tape gaps → raise; car sails past turns during gaps → lower |

Everything else is a second-order knob — see `tuning.py` for what each one
does.

## Failure behavior

| Failure | What the car does |
|---|---|
| Tape gap | hold steering → throttle ramp to 0 → stop; instant recovery |
| Camera thread dies / cable pulled | `cam/timestamp` goes stale → pilot outputs (0, 0) + NO-SIGNAL overlay; manual mode unaffected |
| depthai/flask missing, no device, port taken | **loud error at startup**, before driving (by design — never a hang) |
| Flask thread dies mid-run | toggles freeze at last values; driving continues |
| Any internal CV exception | safe stop + rate-limited log; the vehicle loop never sees the exception |
| Lighting shift | mask degrades → gap-hold stop; retune HSV using the live magenta overlay |

## Bench smoke test (wheels off the ground)

- [ ] `python manage.py drive` starts with no traceback
- [ ] unplug the OAK-D and start → clean RuntimeError within ~10 s, no hang
- [ ] :8887 manual steering/throttle move the wheels
- [ ] :8891 stream is live; MODE and LANE toggles flip and the page shows it
- [ ] point the camera at a teal object, switch to `local_angle` → overlay
      appears, steering tracks the object left/right
- [ ] hide the object → steering holds, throttle decays to 0, HUD shows
      HOLDING → STOPPING → STOPPED, no crash
- [ ] `local` mode: wheels spin at `CV_THROTTLE`; hide object → stop
- [ ] cover the lens mid-run → safe stop within `CV_STALE_FRAME_SEC`,
      loop keeps running

## Tests

```bash
pytest donkeycar/tests/test_cv_pilot.py
```

Twenty hardware-free tests cover the vision helpers, the line strategy on
synthetic frames (including foliage-rejection cases), the gap-hold and
plausibility state machines, and CVPilot's never-crash contract. Before the
stage-2 refactor, a golden-frame regression test (real track frames +
recorded expected steering) will be added to prove line following is
unchanged.
