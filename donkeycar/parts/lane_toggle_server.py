"""
LaneToggleServer -- a small Flask web page with MODE (line/lane) and LANE
(left/right) toggle buttons plus a live MJPEG view, so mode/lane can be
switched from a phone or laptop on the same network without touching code
or restarting the car.

CAMERA OWNERSHIP: this Part is NOT a camera source and never touches the
DepthAI device -- it only displays whatever frame the main vehicle loop
hands it each tick via run_threaded(cv_img), the same pattern the built-in
donkeycar.parts.web_controller.web.WebFpv class already uses for its own
MJPEG feed. The DonkeyCar camera Part (OakD) remains the sole reader of
the DepthAI output queue; this Part is strictly downstream of whatever
frame OakD already captured and CVPilot already annotated -- there is no
second device handle and no second consumer of the DepthAI queue anywhere
in this file.

STATE FLOW (button click -> steering output): a button POST writes to
self.mode/self.lane_select (plain instance attributes, protected by a
lock since both a Flask request thread and the vehicle-loop thread touch
them). run_threaded() returns the current (mode, lane_select) every tick;
the Vehicle's normal outputs=['lane/mode', 'lane/select'] mechanism writes
those into V.mem, where CVPilot.run() reads them back next tick via
CV_CONTROLLER_INPUTS and dispatches to the selected strategy. Nothing here
reaches into V.mem directly -- this Part has no knowledge of V/Vehicle at
all, matching WebFpv's own decoupled design. The vehicle loop never blocks
on this Part: run_threaded() only ever does two cheap attribute
reads/writes, never touches the network.
"""

import logging
import threading
import time

from flask import Flask, Response, jsonify, request

from donkeycar.parts.cv_pilot import CVMode
from donkeycar.parts.cv_lane_utils import LaneMode
from donkeycar.utils import arr_to_binary

logger = logging.getLogger(__name__)

DEFAULT_PORT = 8891
DEFAULT_STREAM_FPS = 30


class LaneToggleServer:
    """
    Threaded DonkeyCar Part. V.add(LaneToggleServer(...),
    inputs=['cv/image_array'], outputs=['lane/mode', 'lane/select'],
    threaded=True) -- see donkeycar/templates/cv_control.py's
    add_lane_toggle_server().
    """

    def __init__(self, port=DEFAULT_PORT, initial_mode=CVMode.LINE_FOLLOW,
                 initial_lane=LaneMode.LEFT, stream_fps=DEFAULT_STREAM_FPS):
        self.port = port
        self.stream_interval = 1.0 / stream_fps if stream_fps > 0 else 0.0

        # Shared state -- written by Flask's request-handler threads
        # (button POSTs) and read/written by the vehicle-loop thread
        # (run_threaded). img_arr is a single-reference swap, atomic under
        # the GIL (same reasoning WebFpv already relies on for its own
        # img_arr) so it doesn't need the lock; mode/lane_select go
        # through _lock since a request thread and the vehicle loop could
        # otherwise interleave a read during a write.
        self._lock = threading.Lock()
        self.img_arr = None
        self.mode = CVMode(initial_mode)
        self.lane_select = LaneMode(initial_lane)

        self._app = self._build_app()

    # ------------------------------------------------------------------
    # DonkeyCar Part lifecycle
    # ------------------------------------------------------------------
    def update(self):
        """Runs once, in its own background thread (V.add(...,
        threaded=True) spins this up) -- starts Flask's dev server.
        threaded=True on app.run() lets the long-lived /video connection
        and short-lived /api/* POSTs be handled concurrently instead of
        serializing on a single request thread; use_reloader=False because
        the reloader spawns a second process, which is wrong here since
        this is already running inside one of DonkeyCar's own background
        threads."""
        self._app.run(host="0.0.0.0", port=self.port, use_reloader=False, threaded=True)

    def run_threaded(self, cv_img=None):
        """Called every main-loop tick. Never touches the camera -- cv_img
        is whatever CVPilot already produced this tick (frame plus debug
        overlay, when OVERLAY_IMAGE is enabled). Returns the current
        (mode, lane_select) so Vehicle's outputs=['lane/mode',
        'lane/select'] mechanism can publish them for CVPilot to read back
        next tick. This is the only place img_arr is written, and the only
        place mode/lane_select are read from the vehicle-loop side -- both
        are cheap, non-blocking operations."""
        self.img_arr = cv_img
        with self._lock:
            return self.mode.value, self.lane_select.value

    def run(self, cv_img=None):
        return self.run_threaded(cv_img)

    def shutdown(self):
        pass

    # ------------------------------------------------------------------
    # Flask app
    # ------------------------------------------------------------------
    def _build_app(self):
        app = Flask(__name__)
        app.add_url_rule("/", "index", self._index, methods=["GET"])
        app.add_url_rule("/video", "video", self._video, methods=["GET"])
        app.add_url_rule("/api/mode", "set_mode", self._set_mode, methods=["POST"])
        app.add_url_rule("/api/lane", "set_lane", self._set_lane, methods=["POST"])
        app.add_url_rule("/api/state", "get_state", self._get_state, methods=["GET"])
        return app

    def _index(self):
        return _PAGE_HTML

    def _video(self):
        """MJPEG generator -- functional equivalent of the built-in
        Tornado VideoAPI's multipart/x-mixed-replace stream, reading only
        the shared self.img_arr buffer (never the camera). Reuses
        donkeycar.utils.arr_to_binary, which goes through
        PIL.Image.fromarray on the array directly -- since cam_img/cv_img
        are RGB (not BGR), this sidesteps the RGB/BGR pitfall entirely
        rather than hand-rolling a cv2.imencode call that would assume
        BGR."""
        def generate():
            while True:
                img_arr = self.img_arr  # single read -- atomic reference swap
                if img_arr is not None:
                    jpg_bytes = arr_to_binary(img_arr)
                    yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg_bytes + b'\r\n')
                if self.stream_interval:
                    time.sleep(self.stream_interval)
        return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')

    def _set_mode(self):
        payload = request.get_json(silent=True) or {}
        try:
            mode = CVMode(payload.get('mode'))
        except ValueError:
            return jsonify({"error": f"invalid mode {payload.get('mode')!r}"}), 400
        with self._lock:
            self.mode = mode
        return jsonify(self._state())

    def _set_lane(self):
        """LANE only accepts LEFT/RIGHT -- CENTER is never offered by this
        UI (it has no meaning for lane-following; see LaneFollowStrategy.
        set_lane_select and CVPilot.run's own defensive guard)."""
        payload = request.get_json(silent=True) or {}
        lane = payload.get('lane')
        if lane not in (LaneMode.LEFT.value, LaneMode.RIGHT.value):
            return jsonify({"error": f"invalid lane {lane!r}, must be 'left' or 'right'"}), 400
        with self._lock:
            self.lane_select = LaneMode(lane)
        return jsonify(self._state())

    def _get_state(self):
        return jsonify(self._state())

    def _state(self):
        with self._lock:
            return {"mode": self.mode.value, "lane": self.lane_select.value}


# Single self-contained page: MODE + LANE button rows (LANE buttons are
# disabled client-side, not just visually dimmed, whenever MODE isn't
# lane_follow -- see the JS render() below), a live MJPEG feed, and a
# text readout of the currently active mode/lane so it's obvious at a
# glance without having to infer it from button highlighting alone.
_PAGE_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8">
<title>DonkeyCar -- Line / Lane Toggle</title>
<style>
  body { font-family: sans-serif; background: #111; color: #eee; text-align: center; }
  img { max-width: 100%; border: 2px solid #444; margin-top: 10px; }
  .buttons { margin: 10px; }
  button { font-size: 16px; padding: 8px 18px; margin: 4px; cursor: pointer; }
  button.active { background: #2a7; color: #fff; font-weight: bold; }
  button:disabled { opacity: 0.35; cursor: not-allowed; }
  #state { margin: 6px; font-size: 15px; color: #9c9; }
</style>
</head>
<body>
  <h2>DonkeyCar -- Line / Lane Following</h2>
  <div id="state">mode: ... | lane: ...</div>
  <div class="buttons">
    <button id="btn-line" onclick="setMode('line_follow')">LINE FOLLOWING</button>
    <button id="btn-lane" onclick="setMode('lane_follow')">LANE FOLLOWING</button>
  </div>
  <div class="buttons">
    <button id="btn-left" onclick="setLane('left')">LEFT LANE</button>
    <button id="btn-right" onclick="setLane('right')">RIGHT LANE</button>
  </div>
  <img src="/video">
<script>
function render(state) {
  document.getElementById('state').textContent =
    'mode: ' + state.mode.toUpperCase() + '  |  lane: ' + state.lane.toUpperCase();
  document.getElementById('btn-line').className = (state.mode === 'line_follow') ? 'active' : '';
  document.getElementById('btn-lane').className = (state.mode === 'lane_follow') ? 'active' : '';

  var laneMode = (state.mode === 'lane_follow');
  var left = document.getElementById('btn-left');
  var right = document.getElementById('btn-right');
  left.disabled = !laneMode;
  right.disabled = !laneMode;
  left.className = (laneMode && state.lane === 'left') ? 'active' : '';
  right.className = (laneMode && state.lane === 'right') ? 'active' : '';
}
function setMode(mode) {
  fetch('/api/mode', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({mode: mode})
  }).then(function (r) { return r.json(); }).then(render);
}
function setLane(lane) {
  fetch('/api/lane', {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({lane: lane})
  }).then(function (r) { return r.json(); }).then(render);
}
function poll() {
  fetch('/api/state').then(function (r) { return r.json(); }).then(render);
}
poll();
setInterval(poll, 1000);  // keeps a second open tab in sync too
</script>
</body>
</html>
"""
