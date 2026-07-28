"""
Flask control page + MJPEG stream for the cv_pilot.

Two things live here:

SharedFrameBuffer - a tiny lock-protected mailbox for frames.  The camera
    part (the SOLE DepthAI consumer) writes every raw frame into it; CVPilot
    writes its annotated overlay whenever it runs.  The MJPEG stream reads
    from this buffer only — it NEVER touches DepthAI, so there is no second
    camera consumer anywhere.

CVWebServer - a threaded DonkeyCar part that serves, on its own port
    (default 8891 — 8887 is the stock controller, 8890 is WebFpv):

        GET  /             the control page (self-contained HTML, no CDN)
        GET  /stream       MJPEG live view (overlay when pilot is running,
                           raw camera otherwise, NO SIGNAL when stale)
        GET  /status       JSON: current strategy/lane/pilot state/frame age
        POST /toggle_mode  LINE <-> LANE
        POST /toggle_lane  LEFT <-> RIGHT (only meaningful in LANE mode)

    Each vehicle-loop tick, run_threaded() returns the current (strategy,
    lane) pair into the 'cv/strategy' / 'cv/lane' memory keys that CVPilot
    reads — that is the entire thread-safe handoff (one lock, held for
    microseconds; the vehicle loop can never block on Flask).

    Fail-loud startup: flask is imported and the server socket is BOUND in
    __init__, so a missing install or an occupied port is a clear error
    before the car drives, never a silent hang.
"""

import json
import logging
import threading
import time

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class SharedFrameBuffer:
    """Latest-frame mailbox shared between camera, pilot, and Flask threads.

    Two slots:
      raw     - written by the camera part on every frame
      overlay - written by CVPilot when it runs (pilot mode only)
    get_display() prefers a FRESH overlay and falls back to raw — so the
    stream shows the annotated view while the pilot drives, and the plain
    camera view in manual mode (which is when you aim/tune the camera).
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._raw = None             # (frame_rgb, monotonic_ts)
        self._overlay = None
        self._pilot_state = 'idle'

    def set_raw(self, frame, ts):
        with self._lock:
            self._raw = (frame, ts)

    def set_overlay(self, frame, ts):
        with self._lock:
            self._overlay = (frame, ts)

    def set_pilot_state(self, state):
        with self._lock:
            self._pilot_state = state

    def get_display(self, overlay_max_age_s=0.5):
        """Newest frame to show: fresh overlay if any, else raw.
        Returns (frame_rgb, ts) or (None, None)."""
        now = time.monotonic()
        with self._lock:
            if self._overlay is not None and (now - self._overlay[1]) <= overlay_max_age_s:
                return self._overlay
            if self._raw is not None:
                return self._raw
        return None, None

    def get_pilot_state(self):
        with self._lock:
            return self._pilot_state


_PAGE = """<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CV Pilot</title>
<style>
  body { background:#111; color:#eee; font-family:sans-serif; text-align:center;
         margin:0; padding:1rem; }
  h1 { font-size:1.1rem; margin:.3rem 0 .8rem; color:#8ecae6; }
  img { max-width:100%; border:2px solid #333; border-radius:6px; }
  .row { margin:.8rem 0; }
  button { font-size:1.05rem; padding:.7rem 1.4rem; margin:0 .4rem; border:0;
           border-radius:8px; background:#2a6f97; color:#fff; cursor:pointer; }
  button:active { background:#468faf; }
  button.dim { background:#333; color:#777; }
  .state { font-size:1.15rem; margin:.5rem 0; }
  .state b { color:#ffb703; }
  .sub { color:#888; font-size:.85rem; }
</style>
</head>
<body>
<h1>DonkeyCar CV Pilot</h1>
<img src="/stream" alt="camera stream">
<div class="state">MODE: <b id="mode">...</b> &nbsp;|&nbsp; LANE: <b id="lane">...</b></div>
<div class="row">
  <button onclick="post('/toggle_mode')">Toggle MODE (line &harr; lane)</button>
  <button id="lanebtn" onclick="post('/toggle_lane')">Toggle LANE (left &harr; right)</button>
</div>
<div class="sub">pilot: <span id="pstate">-</span> &nbsp;|&nbsp; frame age:
  <span id="age">-</span>s</div>
<script>
function render(s) {
  document.getElementById('mode').textContent = s.strategy.toUpperCase();
  document.getElementById('lane').textContent = s.lane.toUpperCase();
  document.getElementById('pstate').textContent = s.pilot_state;
  document.getElementById('age').textContent = s.frame_age_s;
  // Lane toggle only means something in LANE mode - dim it otherwise.
  document.getElementById('lanebtn').className = s.strategy === 'lane' ? '' : 'dim';
}
function post(url) {
  fetch(url, {method:'POST'}).then(r => r.json()).then(render);
}
function poll() {
  fetch('/status').then(r => r.json()).then(render).catch(()=>{});
}
setInterval(poll, 500); poll();
</script>
</body>
</html>
"""


class CVWebServer:
    """Threaded DonkeyCar part: Flask toggle page + MJPEG stream on :8891."""

    def __init__(self, frame_buffer, port=8891, jpeg_quality=70, stream_fps=10,
                 initial_strategy='line', initial_lane='center'):
        # Lazy imports: flask/werkzeug are only needed if this part is used,
        # and a missing install must be ONE clear startup error.
        try:
            from flask import Flask, Response
            from werkzeug.serving import make_server
        except ImportError as e:
            raise RuntimeError(
                'flask is not installed - the CV web page cannot start. '
                'Install it with: pip install flask') from e

        self.frame_buffer = frame_buffer
        self.jpeg_quality = jpeg_quality
        self.stream_fps = stream_fps
        self.running = True

        # Toggle state, guarded by a lock: written by Flask request threads,
        # read by the vehicle loop via run_threaded().
        self._lock = threading.Lock()
        self._strategy = initial_strategy    # 'line' | 'lane'
        self._lane = initial_lane            # 'left' | 'center' | 'right'

        app = Flask('cv_pilot')

        @app.route('/')
        def index():
            return _PAGE

        @app.route('/status')
        def status():
            return Response(json.dumps(self._status()),
                            mimetype='application/json')

        @app.route('/toggle_mode', methods=['POST'])
        def toggle_mode():
            with self._lock:
                self._strategy = 'lane' if self._strategy == 'line' else 'line'
            return Response(json.dumps(self._status()),
                            mimetype='application/json')

        @app.route('/toggle_lane', methods=['POST'])
        def toggle_lane():
            with self._lock:
                # From the stage-1 'center' default the first press picks
                # 'left'; after that it alternates left <-> right.
                self._lane = 'right' if self._lane == 'left' else 'left'
            return Response(json.dumps(self._status()),
                            mimetype='application/json')

        @app.route('/stream')
        def stream():
            return Response(self._mjpeg_generator(),
                            mimetype='multipart/x-mixed-replace; boundary=frame')

        # make_server BINDS THE SOCKET here in __init__: a port conflict or
        # bad host fails the launch loudly instead of dying later in a
        # daemon thread.  threaded=True lets /stream and /status be served
        # concurrently.
        try:
            self.server = make_server('0.0.0.0', port, app, threaded=True)
        except OSError as e:
            raise RuntimeError(
                f'CV web page could not bind port {port} ({e}). Is another '
                'instance running, or is the port taken? Set CV_WEB_PORT in '
                'myconfig.py to change it.') from e
        logger.info('CV web page: http://<car-ip>:%d/', port)

    # ------------------------------------------------------------------
    def _status(self):
        with self._lock:
            strategy, lane = self._strategy, self._lane
        _, ts = self.frame_buffer.get_display() if self.frame_buffer else (None, None)
        age = round(time.monotonic() - ts, 2) if ts is not None else None
        return {'strategy': strategy, 'lane': lane,
                'pilot_state': self.frame_buffer.get_pilot_state()
                if self.frame_buffer else 'n/a',
                'frame_age_s': age}

    def _mjpeg_generator(self):
        """Yield JPEG frames forever (per connected client).

        JPEG encoding happens HERE, in the Flask request thread — never in
        the vehicle loop — and is capped at stream_fps to keep the Pi cool.
        """
        period = 1.0 / self.stream_fps
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        while self.running:
            frame, ts = (self.frame_buffer.get_display()
                         if self.frame_buffer else (None, None))
            if frame is None or (time.monotonic() - ts) > 2.0:
                # Don't freeze the stream on a dead camera - say so instead.
                frame = self._no_signal_frame()
            else:
                # Frames are RGB throughout the pipeline; JPEG encoding via
                # OpenCV expects BGR, so convert just for the stream.
                frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ok, jpg = cv2.imencode('.jpg', frame, encode_params)
            if ok:
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n'
                       + jpg.tobytes() + b'\r\n')
            time.sleep(period)

    @staticmethod
    def _no_signal_frame():
        frame = np.zeros((240, 426, 3), dtype=np.uint8)
        cv2.putText(frame, 'NO SIGNAL', (120, 128),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
        return frame

    # ------------------------------------------------------------------
    # DonkeyCar part interface
    # ------------------------------------------------------------------
    def update(self):
        """Threaded loop: run the (already-bound) server until shutdown."""
        try:
            self.server.serve_forever()
        except Exception:
            # A dead web server must never take driving down with it; the
            # toggles simply freeze at their last values.
            logger.exception('CV web server died - toggles frozen at last '
                             'values; driving is unaffected')

    def run_threaded(self):
        """Vehicle loop tick: hand the current toggle state to CVPilot."""
        with self._lock:
            return self._strategy, self._lane

    def shutdown(self):
        self.running = False
        try:
            self.server.shutdown()
        except Exception:
            pass
