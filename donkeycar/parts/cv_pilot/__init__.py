"""
cv_pilot — classical-CV autopilot for DonkeyCar (line following + lane following).

This package is deliberately EMPTY of imports.  Heavy or optional dependencies
(depthai, flask) are imported lazily inside the classes that need them, so that
`import donkeycar.parts.cv_pilot.<module>` can never crash the vehicle at
startup because of a missing optional library.

Modules:
    tuning.py     - CVSettings: every tunable constant in one place
    vision.py     - pure OpenCV/numpy helpers shared by all strategies
    strategies.py - StrategyBase + LineFollowStrategy (+ LaneFollowStrategy, stage 2)
    pilot.py      - CVPilot: the DonkeyCar part that fills the autopilot slot
    camera.py     - OakDRgbCamera: minimal RGB-only OAK-D camera part
    web.py        - SharedFrameBuffer + CVWebServer: Flask toggle/MJPEG page

See README.md in this directory for wiring instructions (manage.py edits,
myconfig.py block) and the tuning guide.
"""
