import cv2
import numpy as np
from simple_pid import PID
import logging

logger = logging.getLogger(__name__)


class LineFollower:
    '''
    OpenCV based controller
    This controller takes a horizontal slice of the image at a set Y coordinate.
    Then it converts to HSV and does a color thresh hold to find the yellow pixels.
    It does a histogram to find the pixel of maximum yellow. Then is uses that iPxel
    to guid a PID controller which seeks to maintain the max yellow at the same point
    in the image.
    '''
    def __init__(self, pid, cfg):
        self.overlay_image = cfg.OVERLAY_IMAGE
        self.scan_y = cfg.SCAN_Y   # num pixels from the top to start horiz scan
        self.scan_height = cfg.SCAN_HEIGHT  # num pixels high to grab from horiz scan
        self.color_thr_low = np.asarray(cfg.COLOR_THRESHOLD_LOW)  # hsv dark yellow
        self.color_thr_hi = np.asarray(cfg.COLOR_THRESHOLD_HIGH)  # hsv light yellow
        self.target_pixel = cfg.TARGET_PIXEL  # of the N slots above, which is the ideal relationship target
        self.target_threshold = cfg.TARGET_THRESHOLD # minimum distance from target_pixel before a steering change is made.
        self.confidence_threshold = cfg.CONFIDENCE_THRESHOLD  # percentage of yellow pixels that must be in target_pixel slice
        self.steering = 0.0 # from -1 to 1
        self.throttle = cfg.THROTTLE_INITIAL # from -1 to 1
        self.delta_th = cfg.THROTTLE_STEP  # how much to change throttle when off
        self.throttle_max = cfg.THROTTLE_MAX
        self.throttle_min = cfg.THROTTLE_MIN
        # consecutive frames with no usable signal before throttle is force-cut to 0
        # as a safety cutoff (steering keeps its last value); None/0 disables the cutoff
        # and holds throttle indefinitely instead, matching the original behavior.
        self.lost_line_max_frames = getattr(cfg, 'LOST_LINE_MAX_FRAMES', None)
        self.lost_line_frames = 0

        self.pid_st = pid


    def get_i_color(self, cam_img):
        '''
        get the horizontal index of the color at the given slice of the image
        input: cam_image, an RGB numpy array
        output: index of max color, value of cumulative color at that index, and mask of pixels in range
        '''
        # take a horizontal slice of the image
        iSlice = self.scan_y
        scan_line = cam_img[iSlice : iSlice + self.scan_height, :, :]

        # convert to HSV color space
        img_hsv = cv2.cvtColor(scan_line, cv2.COLOR_RGB2HSV)

        # make a mask of the colors in our range we are looking for
        mask = cv2.inRange(img_hsv, self.color_thr_low, self.color_thr_hi)

        # which index of the range has the highest amount of yellow?
        hist = np.sum(mask, axis=0)
        max_yellow = np.argmax(hist)

        return max_yellow, hist[max_yellow], mask


    def run(self, cam_img):
        '''
        main runloop of the CV controller
        input: cam_image, an RGB numpy array
        output: steering, throttle, and the image.
        If overlay_image is True, then the output image
        includes and overlay that shows how the 
        algorithm is working; otherwise the image
        is just passed-through untouched. 
        '''
        if cam_img is None:
            return 0, 0, cam_img

        max_yellow, confidence, mask = self.get_i_color(cam_img)
        conf_thresh = 0.001

        if self.target_pixel is None:
            # Use the first run of get_i_color to set our relationship with the yellow line.
            # You could optionally init the target_pixel with the desired value.
            self.target_pixel = max_yellow
            logger.info(f"Automatically chosen line position = {self.target_pixel}")

        if self.pid_st.setpoint != self.target_pixel:
            # this is the target of our steering PID controller
            self.pid_st.setpoint = self.target_pixel

        if confidence >= self.confidence_threshold:
            # invoke the controller with the current yellow line position
            # get the new steering value as it chases the ideal
            self.steering = self.pid_st(max_yellow)
            self._step_throttle(max_yellow)
            self._update_lost_line_timeout(True)
        else:
            logger.info(f"No line detected: confidence {confidence} < {self.confidence_threshold}")
            self._update_lost_line_timeout(False)

        # show some diagnostics
        if self.overlay_image:
            cam_img = self.overlay_display(cam_img, mask, max_yellow, confidence)

        return self.steering, self.throttle, cam_img

    def _step_throttle(self, pixel):
        '''
        adjust throttle towards throttle_max when pixel is within
        target_threshold of target_pixel, and towards throttle_min
        when further away (we are about to turn, so slow down).
        '''
        if abs(pixel - self.target_pixel) > self.target_threshold:
            # we will be turning, so slow down
            if self.throttle > self.throttle_min:
                self.throttle -= self.delta_th
            if self.throttle < self.throttle_min:
                self.throttle = self.throttle_min
        else:
            # we are going straight, so speed up
            if self.throttle < self.throttle_max:
                self.throttle += self.delta_th
            if self.throttle > self.throttle_max:
                self.throttle = self.throttle_max

    def _update_lost_line_timeout(self, signal_found):
        '''
        track consecutive frames with no usable signal; force throttle to 0
        (steering keeps its last commanded value) once lost_line_max_frames
        is reached, so the car doesn't hold whatever throttle it had forever
        if the line/lane never comes back. Disabled when lost_line_max_frames
        is None or 0.
        '''
        if signal_found:
            self.lost_line_frames = 0
            return
        self.lost_line_frames += 1
        if self.lost_line_max_frames and self.lost_line_frames >= self.lost_line_max_frames:
            self.throttle = 0.0

    def overlay_display(self, cam_img, mask, max_yellow, confidense):
        '''
        composite mask on top the original image.
        show some values we are using for control
        '''

        mask_exp = np.stack((mask, ) * 3, axis=-1)
        iSlice = self.scan_y
        img = np.copy(cam_img)
        img[iSlice : iSlice + self.scan_height, :, :] = mask_exp
        # img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        display_str = []
        display_str.append("STEERING:{:.1f}".format(self.steering))
        display_str.append("THROTTLE:{:.2f}".format(self.throttle))
        display_str.append("I YELLOW:{:d}".format(max_yellow))
        display_str.append("CONF:{:.2f}".format(confidense))

        y = 10
        x = 10

        for s in display_str:
            cv2.putText(img, s, color=(0, 0, 0), org=(x ,y), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.4)
            y += 10

        return img


class LaneFollower(LineFollower):
    '''
    Extends LineFollower (unmodified yellow center-line detection, reused
    as-is via inheritance) with white left/right lane-edge detection.

    Trust order, evaluated every frame:
      1. Yellow center line (LineFollower.get_i_color) is PRIMARY. If its
         confidence >= CONFIDENCE_THRESHOLD, its pixel position drives
         steering/throttle exactly like line_follow mode does.
      2. White lane edges are the FALLBACK, used only when the yellow line's
         confidence drops below threshold (e.g. in the gap of a dashed
         line). Left and right white boundaries are searched for
         independently in the left/right halves of the same horizontal
         scan slice used for yellow. If both are found, the offset is
         their midpoint. If only one is found, the midpoint is estimated
         using EDGE_LANE_WIDTH_PIXELS (set to None/0 to disable single-edge
         estimation and require both edges).
      3. If neither yellow nor a usable edge signal is available, steering
         and throttle are held at their last commanded values (same
         "no update" behavior as LineFollower when the line is lost).

    Both signals are fed into the SAME PID steering controller and the SAME
    target_pixel setpoint / throttle-step logic inherited from LineFollower
    -- no new steering math. This assumes the yellow line, when visible,
    runs down the middle of the lane, so a single target_pixel is a valid
    setpoint for either signal.
    '''
    def __init__(self, pid, cfg):
        super().__init__(pid, cfg)
        self.edge_color_thr_low = np.asarray(cfg.EDGE_COLOR_THRESHOLD_LOW)  # hsv dark white/gray
        self.edge_color_thr_hi = np.asarray(cfg.EDGE_COLOR_THRESHOLD_HIGH)  # hsv bright white
        self.edge_confidence_threshold = cfg.EDGE_CONFIDENCE_THRESHOLD
        # used to estimate the far edge/midpoint when only one lane edge is visible;
        # set to None or 0 to require both edges before trusting the fallback.
        self.lane_width_px = getattr(cfg, 'EDGE_LANE_WIDTH_PIXELS', None)
        self.last_source = 'none'  # which signal drove the last steering command: yellow|edge|none

    def get_edges(self, cam_img):
        '''
        find the left and right white lane-boundary pixel columns in the
        same horizontal slice used for yellow detection (self.scan_y,
        self.scan_height). The slice is split at its midpoint; the
        strongest white column in each half is a candidate for that
        side's edge, subject to edge_confidence_threshold.
        output: left_x, left_value, right_x, right_value, mask
        left_x/right_x are None when that side's confidence is too low.
        '''
        iSlice = self.scan_y
        scan_line = cam_img[iSlice: iSlice + self.scan_height, :, :]

        img_hsv = cv2.cvtColor(scan_line, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(img_hsv, self.edge_color_thr_low, self.edge_color_thr_hi)

        hist = np.sum(mask, axis=0)
        width = hist.shape[0]
        mid = width // 2

        left_i = int(np.argmax(hist[:mid]))
        left_val = hist[left_i]
        right_i = mid + int(np.argmax(hist[mid:]))
        right_val = hist[right_i]

        left_x = left_i if left_val >= self.edge_confidence_threshold else None
        right_x = right_i if right_val >= self.edge_confidence_threshold else None

        return left_x, left_val, right_x, right_val, mask

    def get_lane_midpoint(self, cam_img):
        '''
        fuse the detected left/right white edges into a single lane
        midpoint pixel, estimating the missing side from lane_width_px
        when only one edge is visible.
        output: midpoint (float, or None if no usable edge signal),
                left_x, right_x, mask
        '''
        left_x, left_val, right_x, right_val, mask = self.get_edges(cam_img)

        if left_x is not None and right_x is not None:
            midpoint = (left_x + right_x) / 2.0
        elif left_x is not None and self.lane_width_px:
            midpoint = left_x + self.lane_width_px / 2.0
        elif right_x is not None and self.lane_width_px:
            midpoint = right_x - self.lane_width_px / 2.0
        else:
            midpoint = None

        return midpoint, left_x, right_x, mask

    def run(self, cam_img):
        '''
        main runloop; fuses yellow center-line detection (primary) with
        white lane-edge midpoint detection (fallback). See class
        docstring for the trust order.
        '''
        if cam_img is None:
            return 0, 0, cam_img

        max_yellow, yellow_confidence, yellow_mask = self.get_i_color(cam_img)
        midpoint, left_x, right_x, edge_mask = self.get_lane_midpoint(cam_img)

        if self.target_pixel is None:
            # calibrate off whichever signal is available on the first run
            if yellow_confidence >= self.confidence_threshold:
                self.target_pixel = max_yellow
            elif midpoint is not None:
                self.target_pixel = midpoint
            else:
                self.target_pixel = max_yellow
            logger.info(f"Automatically chosen lane position = {self.target_pixel}")

        if self.pid_st.setpoint != self.target_pixel:
            self.pid_st.setpoint = self.target_pixel

        if yellow_confidence >= self.confidence_threshold:
            self.last_source = 'yellow'
            self.steering = self.pid_st(max_yellow)
            self._step_throttle(max_yellow)
            self._update_lost_line_timeout(True)
        elif midpoint is not None:
            self.last_source = 'edge'
            self.steering = self.pid_st(midpoint)
            self._step_throttle(midpoint)
            self._update_lost_line_timeout(True)
        else:
            self.last_source = 'none'
            logger.info(f"No yellow line or lane edges detected: "
                        f"yellow confidence {yellow_confidence} < {self.confidence_threshold}, "
                        f"edge left={left_x} right={right_x}")
            self._update_lost_line_timeout(False)

        if self.overlay_image:
            cam_img = self.overlay_display(cam_img, yellow_mask, edge_mask, max_yellow,
                                            yellow_confidence, left_x, right_x)

        return self.steering, self.throttle, cam_img

    def overlay_display(self, cam_img, yellow_mask, edge_mask, max_yellow,
                         yellow_confidence, left_x, right_x):
        '''
        composite the yellow and white edge masks on top of the original
        image, and show which source is currently driving steering.
        '''
        combined_mask = cv2.bitwise_or(yellow_mask, edge_mask)
        mask_exp = np.stack((combined_mask,) * 3, axis=-1)
        iSlice = self.scan_y
        img = np.copy(cam_img)
        img[iSlice: iSlice + self.scan_height, :, :] = mask_exp

        display_str = []
        display_str.append("STEERING:{:.1f}".format(self.steering))
        display_str.append("THROTTLE:{:.2f}".format(self.throttle))
        display_str.append("SOURCE:{:s}".format(self.last_source))
        display_str.append("I YELLOW:{:d} CONF:{:.4f}".format(max_yellow, yellow_confidence))
        display_str.append("EDGE L:{} R:{}".format(left_x, right_x))

        y = 10
        x = 10

        for s in display_str:
            cv2.putText(img, s, color=(0, 0, 0), org=(x, y), fontFace=cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.4)
            y += 10

        return img

