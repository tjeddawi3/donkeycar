# Wiring a New Sensor into DonkeyCar

A standing reference for adding any new sensor to this car — camera
variants, IMU, lidar, encoders, whatever comes next. Written generically and
kept up to date as new sensors get added in later missions (lane following,
obstacle avoidance). It uses the two sensors already integrated on this car
as worked examples, since their wiring is real code sitting in
`mycar/manage.py` right now, not hypothetical.

## The general pattern

Every sensor (and every actuator) in DonkeyCar follows the same four-step
pattern:

1. **Hardware wiring** — physical connection (I2C, SPI, USB, serial, GPIO).
2. **Driver / Part class** — a Python class with a `run()` (or
   `run_threaded()` for parts that poll on their own thread) method that
   reads the hardware and returns values. Optionally a `shutdown()` method
   for cleanup.
3. **Wiring into the vehicle loop** — one `V.add(part, inputs=[...],
   outputs=[...])` call in `manage.py`, usually behind a `cfg.<X>_TYPE` or
   `cfg.HAVE_<X>` conditional so the sensor can be toggled per-config without
   editing code.
4. **Config flags** — the knobs for that sensor (device path, resolution,
   scale factors, etc.) live in `myconfig.py`, not hardcoded in `manage.py`.

The DonkeyCar `Vehicle` loop (`donkeycar.vehicle.Vehicle`) runs every part
once per tick, in the order they were `V.add()`-ed, passing data between
parts purely through named keys in a shared memory dict (`V.mem`). A part
never calls another part directly — it just declares which input keys it
reads and which output keys it writes, and the framework wires the
dataflow. That's why a new sensor is safe to add: as long as its output key
names don't collide with existing ones, it can't break anything it isn't
explicitly wired to.

**Before wiring a new part into the full vehicle loop, test its driver in
isolation** — a tiny standalone script that instantiates the part and calls
`.run()` in a loop, printing output, with nothing else running. This catches
hardware/driver problems (wrong I2C address, permissions, missing library)
without the complexity of the full car stack.

## Worked example 1: OAK-D Lite camera (already integrated)

- **Hardware**: USB3 (shows up as an Intel Movidius MyriadX device —
  `lsusb` reports `ID 03e7:2485`).
- **Driver / Part**: `donkeycar.parts.oak_d.OakD` (from the `donkeycar`
  package, via the DepthAI SDK).
- **Wired in** `manage.py`'s `add_camera()`, in the `cfg.CAMERA_TYPE ==
  "OAKD"` branch:

  ```python
  from donkeycar.parts.oak_d import OakD
  cam = OakD(enable_rgb=cfg.OAKD_RGB, enable_depth=cfg.OAKD_DEPTH,
             device_id=cfg.OAKD_ID)
  V.add(cam, inputs=[], outputs=['cam/image_array', 'cam/depth_array'],
        threaded=True)
  ```

  `threaded=True` because the camera polls continuously on its own thread
  rather than blocking the main loop each tick.
- **Config** (`myconfig.py`): `CAMERA_TYPE = "OAKD"`, `OAKD_RGB`,
  `OAKD_DEPTH`, `OAKD_ID`, plus generic `IMAGE_W`/`IMAGE_H`/`IMAGE_DEPTH`.
- **Note**: the OAK-D also produces `cam/depth_array` (currently unused,
  `OAKD_DEPTH = False`). That's a ready-made depth source for a future
  obstacle-avoidance mission without adding new hardware.

## Worked example 2: VESC drivetrain (already integrated)

- **Hardware**: serial/USB (`/dev/ttyACM0`), combined motor controller +
  steering servo output with a hall-effect speed sensor.
- **Driver / Part**: `donkeycar.parts.actuator.VESC`.
- **Wired in** `manage.py`'s drivetrain section, `cfg.DRIVE_TRAIN_TYPE ==
  "VESC"` branch:

  ```python
  from donkeycar.parts.actuator import VESC
  vesc = VESC(cfg.VESC_SERIAL_PORT, cfg.VESC_MAX_SPEED_PERCENT,
              cfg.VESC_HAS_SENSOR, cfg.VESC_START_HEARTBEAT,
              cfg.VESC_BAUDRATE, cfg.VESC_TIMEOUT,
              cfg.VESC_STEERING_SCALE, cfg.VESC_STEERING_OFFSET)
  V.add(vesc, inputs=['steering', 'throttle'])
  ```

  This is an **actuator**, not a sensor, but it's the same pattern in
  reverse: it consumes `steering`/`throttle` from the shared memory dict
  instead of producing values.
- **Config**: `DRIVE_TRAIN_TYPE = "VESC"` plus the `VESC_*` block in
  `myconfig.py` (port, baud rate, max speed, steering scale/offset).

## Next sensor: IMU (planned, not yet wired on this car)

DonkeyCar already has first-class IMU support that this car isn't using
yet — the seam is there for whenever sensor fusion becomes relevant
(planned for the lane-following / obstacle-avoidance stages):

- `manage.py` already has an `if cfg.HAVE_IMU:` block (`manage.py:906`) that
  instantiates `donkeycar.parts.imu.Mpu6050` (or similar, depending on the
  physical IMU chip) and adds it with
  `outputs=['imu/acl_x', 'imu/acl_y', 'imu/acl_z', 'imu/gyr_x', 'imu/gyr_y',
  'imu/gyr_z']`.
- There's also a ready-made `imu` model input path in the pilot block
  (`manage.py:377-388`, the `model_type == "imu"` branch) that vectorizes
  those six IMU channels alongside the camera image for model inference —
  useful reference for how to fuse a new sensor's output with the existing
  camera pipeline rather than writing a separate control path.
- To bring this online: wire the physical IMU on I2C (`/dev/i2c-1` is
  available on this Pi), set `HAVE_IMU = True` and the matching IMU-type
  config in `myconfig.py`, then verify the six `imu/*` keys in isolation
  (step "test in isolation" above) before combining them with vision-based
  steering.
- For obstacle avoidance specifically, IMU data (esp. gyro yaw rate) is
  useful for detecting wheel slip / unexpected heading changes that a
  camera-only or depth-only system might miss — worth revisiting once
  Stage 2 is stable.

## Checklist for adding sensor N+1

1. Confirm hardware is visible at the OS level first (`lsusb`, `ls
   /dev/i2c*`, `ls /dev/video*`, `ls /dev/ttyACM*`, etc. — whatever bus it's
   on) before writing any Python.
2. Find or write the driver/Part class. Check `donkeycar/parts/` first —
   DonkeyCar ships drivers for most common hardware (cameras, IMUs, lidars,
   motor controllers). Only write a new one if nothing fits.
3. Test the part standalone (instantiate + loop `.run()` + print) before
   touching `manage.py`.
4. Add a `cfg.<X>_TYPE` or `cfg.HAVE_<X>` flag in `myconfig.py`, default it
   off/None so it doesn't affect the car until explicitly enabled.
5. Add one `V.add(...)` call in `manage.py` behind that flag, in the section
   matching what kind of part it is (camera-like near `add_camera()`,
   actuator-like near the drivetrain section, generic sensor near the IMU
   block).
6. Document the new config keys in the relevant mission doc under
   `mycar/docs/`, and log the change in `mycar/CHANGELOG.md`.
