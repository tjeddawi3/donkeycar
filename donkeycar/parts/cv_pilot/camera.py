"""
OakDRgbCamera — minimal RGB-only OAK-D camera part for the cv_pilot.

Why not the stock donkeycar/parts/oak_d.py?  As of this branch it crashes on
construction (undefined self.image_w) and reads the depth queue even when
depth is disabled.  This part does exactly one thing instead: a downscaled
RGB preview at a steady framerate.

Key properties:
  * The 12MP sensor is NEVER shipped to the Pi: the OAK-D's on-device VPU
    scales to a small preview (default 426x240) before anything crosses USB.
  * Color order is set to RGB ON THE DEVICE, so frames arrive as RGB numpy
    arrays and downstream code uses cv2.COLOR_RGB2HSV.
  * SOLE DepthAI consumer: this part owns the device and its single output
    queue.  Nothing else may open the camera; the Flask page streams from
    the SharedFrameBuffer this part writes into.
  * Fail-loud init: a missing depthai install, no device, or no first frame
    within `init_timeout_s` raises RuntimeError BEFORE the car starts
    driving.  It never hangs.
  * `depthai` is imported inside __init__ only, so merely importing this
    module can never break `manage.py drive`.

Wiring (see README.md):

    V.add(OakDRgbCamera(width=cfg.IMAGE_W, height=cfg.IMAGE_H,
                        fps=cfg.CAMERA_FRAMERATE,
                        device_id=getattr(cfg, 'OAKD_ID', None),
                        frame_buffer=cv_frame_buffer),
          inputs=[], outputs=['cam/image_array', 'cam/timestamp'], threaded=True)
"""

import logging
import time

logger = logging.getLogger(__name__)


class OakDRgbCamera:
    def __init__(self, width=426, height=240, fps=20, device_id=None,
                 frame_buffer=None, init_timeout_s=10.0):
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_buffer = frame_buffer
        self.running = True
        self.frame = None            # newest RGB frame (height x width x 3, uint8)
        self.ts = None               # time.monotonic() when that frame arrived

        # Lazy import: a missing depthai must produce ONE clear startup error,
        # not an ImportError at module-import time somewhere in manage.py.
        try:
            import depthai as dai
        except ImportError as e:
            raise RuntimeError(
                'depthai is not installed - the OAK-D camera cannot start. '
                'Install it with: pip install depthai') from e
        self._dai = dai

        # ------------------------------------------------------------------
        # Build the DepthAI pipeline (runs on the camera's own VPU).
        # ------------------------------------------------------------------
        pipeline = dai.Pipeline()
        cam = pipeline.create(dai.node.ColorCamera)
        # 1080P sensor mode (binned on-sensor from the 12MP IMX378) — the Pi
        # never sees a full-resolution frame.
        cam.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1080_P)
        # The 'preview' output is scaled on-device to exactly what we ask for.
        cam.setPreviewSize(self.width, self.height)
        # RGB byte order at the source: every consumer downstream can treat
        # frames as RGB (and must convert with COLOR_RGB2HSV, never BGR2HSV).
        cam.setColorOrder(dai.ColorCameraProperties.ColorOrder.RGB)
        cam.setInterleaved(False)
        cam.setFps(self.fps)

        xout = pipeline.create(dai.node.XLinkOut)
        xout.setStreamName('rgb')
        cam.preview.link(xout.input)

        # ------------------------------------------------------------------
        # Connect to the device — fail loud, never hang.
        # ------------------------------------------------------------------
        try:
            if device_id:
                self.device = dai.Device(pipeline, dai.DeviceInfo(device_id))
            else:
                self.device = dai.Device(pipeline)
        except Exception as e:
            raise RuntimeError(
                f'Could not connect to the OAK-D camera ({e}). Check the '
                'USB cable/power and that no other process has the device '
                'open.') from e

        # maxSize=1 + non-blocking: we always read the LATEST frame and let
        # the device drop older ones — no backlog, no lag build-up.
        self.queue = self.device.getOutputQueue(name='rgb', maxSize=1,
                                                blocking=False)

        # Wait (bounded!) for the first frame so a silently-dead camera is a
        # clear startup error instead of a car that "runs" with no vision.
        deadline = time.monotonic() + init_timeout_s
        while self.frame is None:
            self._poll()
            if self.frame is not None:
                break
            if time.monotonic() > deadline:
                self.device.close()
                raise RuntimeError(
                    f'OAK-D produced no frame within {init_timeout_s:.0f}s - '
                    'check the USB3 cable, power supply, and depthai install.')
            time.sleep(0.02)
        logger.info('OakDRgbCamera started: %dx%d RGB @ %d fps',
                    self.width, self.height, self.fps)

    # ----------------------------------------------------------------------
    def _poll(self):
        """Grab the newest frame from the queue, if one is waiting."""
        msg = self.queue.tryGet()
        if msg is None:
            return
        frame = msg.getCvFrame()     # RGB uint8, height x width x 3
        ts = time.monotonic()
        self.frame = frame
        self.ts = ts
        if self.frame_buffer is not None:
            self.frame_buffer.set_raw(frame, ts)

    def update(self):
        """Threaded loop (daemon thread started by the Vehicle)."""
        try:
            while self.running:
                self._poll()
                # Short sleep so we poll a few times per frame period without
                # spinning a Pi core at 100%.
                time.sleep(0.5 / self.fps)
        except Exception:
            # A dying camera thread cannot crash the vehicle loop, but it
            # must be loud in the log — and self.ts stops advancing, which
            # CVPilot's staleness check converts into a safe stop.
            logger.exception('OAK-D camera thread died - frames are frozen; '
                             'CVPilot will output a safe stop')

    def run_threaded(self):
        """Called by the vehicle loop each tick: newest frame + its timestamp."""
        return self.frame, self.ts

    def run(self):
        """Non-threaded fallback (not used in the recommended wiring)."""
        self._poll()
        return self.frame, self.ts

    def shutdown(self):
        self.running = False
        time.sleep(0.1)              # let the update loop exit its sleep
        try:
            self.device.close()
        except Exception:
            pass


if __name__ == '__main__':
    # Standalone bench self-test (run on the Pi with the OAK-D plugged in):
    #   python -m donkeycar.parts.cv_pilot.camera
    # Prints frame shape/dtype and measured fps for ~5 seconds.
    logging.basicConfig(level=logging.INFO)
    cam = OakDRgbCamera()
    print('first frame:', cam.frame.shape, cam.frame.dtype)
    n0, t0 = 0, time.monotonic()
    try:
        while time.monotonic() - t0 < 5.0:
            last_ts = cam.ts
            cam._poll()
            if cam.ts != last_ts:
                n0 += 1
            time.sleep(0.005)
        print(f'received {n0} frames in 5s (~{n0 / 5.0:.1f} fps)')
    finally:
        cam.shutdown()
