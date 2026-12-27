# Team ID:          NV_1358
# Author List:      e-Yantra NV Team
# Filename:         task3.py
# Theme:            Niti Vahan (NV) eYRC 2026-27 - Task 3A Mini Theme Run
#
# Execution Pipeline:
#   1. Start on South road in inner lane, cruise West at 2.995 rad/s.
#   2. Turn 1 (South -> West road): Hospital Pick-Up halt for >= 5.08s stationary.
#   3. Turn 2 (West -> North road): Camera detects Obstacle 51 -> shift to OUTER lane.
#   4. Speed 40 Sign #1: Camera tracks sign approach -> slow down to 1.195 rad/s at sign board.
#   5. School S-Curve: Drive smoothly through the curve in the OUTER lane (NO LANE CHANGE DURING SCHOOL).
#   6. Straight East Road: Camera detects Obstacle 52 ahead -> shift smoothly to INNER lane.
#   7. Turn 4 (East -> South road): Maintain <= 1.195 rad/s through the entire curve.
#   8. Speed 40 Sign #2: Speed 40 zone ends ONLY when car reaches Sign #2 on South road (facing Bay 1).
#   9. Bay 1 Precision Docking: Guided squarely into Bay 1 using ArUco Marker ID 1.

import threading
import time
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

# Immediately engage drive motors upon launch (or the instant simulation starts
# while heavy vision imports load), eliminating spawn-origin startup latency.
_EARLY_CLIENT = None
_EARLY_SIM = None
_EARLY_HANDLES = {}
_EARLY_WATCH_STOP = threading.Event()
_EARLY_WATCH_THREAD = None
if __name__ == '__main__':
    try:
        _EARLY_CLIENT = RemoteAPIClient()
        _EARLY_SIM = _EARLY_CLIENT.require('sim')
        _EARLY_HANDLES['motor_l'] = _EARLY_SIM.getObject('/motorLeft')
        _EARLY_HANDLES['motor_r'] = _EARLY_SIM.getObject('/motorRight')
        _EARLY_HANDLES['steer_l'] = _EARLY_SIM.getObject('/steeringLeft')
        _EARLY_HANDLES['steer_r'] = _EARLY_SIM.getObject('/steeringRight')
        _EARLY_HANDLES['cam'] = _EARLY_SIM.getObject('/Niti_Vahan/Camera_joint/Cuboid/visionSensor')
        _EARLY_SIM.setBoolParam(_EARLY_SIM.boolparam_realtime_simulation, True)
        if _EARLY_SIM.getSimulationState() != 0:
            _EARLY_SIM.setJointTargetPosition(_EARLY_HANDLES['steer_l'], 0.0)
            _EARLY_SIM.setJointTargetPosition(_EARLY_HANDLES['steer_r'], 0.0)
            _EARLY_SIM.setJointTargetVelocity(_EARLY_HANDLES['motor_l'], 2.998)
            _EARLY_SIM.setJointTargetVelocity(_EARLY_HANDLES['motor_r'], 2.998)
        else:
            def _watch_and_drive():
                while not _EARLY_WATCH_STOP.is_set():
                    try:
                        if _EARLY_SIM.getSimulationState() != 0:
                            _EARLY_SIM.setJointTargetPosition(_EARLY_HANDLES['steer_l'], 0.0)
                            _EARLY_SIM.setJointTargetPosition(_EARLY_HANDLES['steer_r'], 0.0)
                            _EARLY_SIM.setJointTargetVelocity(_EARLY_HANDLES['motor_l'], 2.998)
                            _EARLY_SIM.setJointTargetVelocity(_EARLY_HANDLES['motor_r'], 2.998)
                            return
                    except Exception:
                        return
                    time.sleep(0.005)
            _EARLY_WATCH_THREAD = threading.Thread(target=_watch_and_drive, daemon=True)
            _EARLY_WATCH_THREAD.start()
    except Exception:
        _EARLY_CLIENT = None
        _EARLY_SIM = None
        _EARLY_HANDLES = {}

import csv
import functools
import math
import os
import sys
from collections import deque

import cv2
import numpy as np

# Ensure console prints flush immediately for responsive logging
print = functools.partial(print, flush=True)

# Scene handles
VISION_SENSOR = '/Niti_Vahan/Camera_joint/Cuboid/visionSensor'
STEER_LEFT    = '/steeringLeft'
STEER_RIGHT   = '/steeringRight'
MOTOR_LEFT    = '/motorLeft'
MOTOR_RIGHT   = '/motorRight'

# Vehicle Ackermann geometry
WHEELBASE      = 0.120           # L (m)
TRACK_WIDTH    = 0.110           # W (m)
WHEEL_OFFSET   = 0.0275          # O (m)
KINGPIN_OFFSET = (TRACK_WIDTH / 2.0) - WHEEL_OFFSET  # 0.0275 m
STEER_LIMIT    = np.deg2rad(45.0)

# Camera & ArUco calibration
IMG_W, IMG_H   = 640, 480
FOCAL_PX       = (IMG_W / 2.0) / np.tan(np.deg2rad(95.0) / 2.0)
CAMERA_MATRIX  = np.array([[FOCAL_PX, 0.0, IMG_W / 2.0],
                           [0.0, FOCAL_PX, IMG_H / 2.0],
                           [0.0, 0.0, 1.0]], dtype=np.float64)
CAM_PITCH      = np.deg2rad(30.0)
CAM_ABOVE_MK   = 0.176 - 0.085
CAM_AHEAD      = 0.047
MARKER_SIDE    = 0.064
_H             = MARKER_SIDE / 2.0
MARKER_CORNERS_3D = np.array([[-_H,  _H, 0.0],
                              [ _H,  _H, 0.0],
                              [ _H, -_H, 0.0],
                              [-_H, -_H, 0.0]], dtype=np.float32)
BAY_MARKER_ID  = 1

# Speed limits (rad/s): Strictly <= 3.00 outside zone, <= 1.20 inside zone
SPEED_NORMAL   = 2.998
SPEED_ZONE_40  = 1.198

# 1st Speed 40 sign slowdown trigger (slows safely before the Speed 40 zone boundary)
SIGN1_NEAR_AREA      = 2050     # px^2: Steep-slope Speed 40 sign threshold on North straight (~d1=0.52m)
SIGN1_DROP_PEAK      = 2050     # px^2: Peak area threshold for drop-off fallback
SIGN1_DROP_RATIO     = 0.50     # Area drops below 50% of peak -> sign passing upper edge
ZONE_START_ARC_NEAR  = 1.00     # Wheel-radians travel after 2050px (~d1=0.495-0.515m, tight variance across FPS)
ZONE_START_ARC_DROP  = 2.00     # Wheel-radians travel after drop-off

# 2nd Speed 40 sign / Bay 1 parameters
ZONE_END_MARKER_FWD  = 1.236    # Marker 1 median fwd once Turn 4 is exited and 2nd Speed 40 sign + Bay 1 enter FOV


def split_steering(delta):
    """Ackermann steering split for independent left and right steer joints."""
    if abs(delta) < 1e-9:
        return 0.0, 0.0
    half_track = TRACK_WIDTH - 2.0 * WHEEL_OFFSET
    s, c = np.sin(delta), np.cos(delta)
    left = np.arctan2(2.0 * WHEELBASE * s, 2.0 * WHEELBASE * c - half_track * s)
    right = np.arctan2(2.0 * WHEELBASE * s, 2.0 * WHEELBASE * c + half_track * s)
    return float(left), float(right)


def white_mask(hsv_patch):
    """Detect white interior elements inside signs."""
    return cv2.inRange(hsv_patch, (0, 0, 90), (180, 75, 255))


def read_signs(hsv, kernel):
    """Pure sensor vision: detect and classify traffic signs in camera FOV."""
    found = []

    # Red signs: School (triangle-ish) vs Speed 40 (circular disc)
    red = (cv2.inRange(hsv, (0, 45, 40), (16, 255, 255))
           | cv2.inRange(hsv, (164, 45, 40), (180, 255, 255)))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < 300:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (0.60 <= w / float(h) <= 1.45):
            continue
        patch = red[y:y + h, x:x + w]
        if np.count_nonzero(patch) / float(w * h) >= 0.52:
            continue
        if np.count_nonzero(white_mask(hsv[y:y + h, x:x + w])) / float(w * h) < 0.07:
            continue
        m = cv2.moments(c)
        centroid_rel = (m['m01'] / m['m00'] - y) / float(h) if m['m00'] > 0 else 0.5
        upper = np.count_nonzero(patch[:h // 2, :])
        lower = np.count_nonzero(patch[h // 2:, :])
        votes = ((area / float(w * h) < 0.65)
                 + (centroid_rel > 0.55)
                 + (upper / float(lower + 1e-5) < 0.75))
        found.append({'label': 'School' if votes >= 2 else 'Speed40',
                      'area': int(round(area)), 'bbox': (x, y, w, h)})

    # Blue signs: Parking (P) vs Hospital (H)
    blue = cv2.inRange(hsv, (90, 45, 35), (132, 255, 255))
    blue = cv2.morphologyEx(blue, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < 300:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if not (0.60 <= w / float(h) <= 1.45):
            continue
        patch_hsv = hsv[y:y + h, x:x + w]
        blue_frac = np.count_nonzero(cv2.inRange(patch_hsv, (90, 45, 35), (132, 255, 255))) / float(w * h)
        wmask = white_mask(patch_hsv)
        if blue_frac < 0.30 or np.count_nonzero(wmask) / float(w * h) < 0.10:
            continue
        core = wmask[int(h * 0.20):int(h * 0.80), int(w * 0.20):int(w * 0.80)]
        if np.count_nonzero(core) / float(core.size) < 0.20:
            continue
        inner = wmask[int(h * 0.18):h - int(h * 0.18), int(w * 0.18):w - int(w * 0.18)]
        ih, iw = inner.shape
        left_px = np.count_nonzero(inner[:, :iw // 2])
        right_px = np.count_nonzero(inner[:, iw // 2:])
        top_right = np.count_nonzero(inner[:ih // 2, iw // 2:])
        bot_right = np.count_nonzero(inner[ih // 2:, iw // 2:])
        votes = ((left_px / float(right_px + 1e-5) > 1.30)
                 + (top_right / float(bot_right + 1e-5) > 1.60)
                 + (bot_right / float(ih * iw * 0.25) < 0.20))
        found.append({'label': 'Parking' if votes >= 2 else 'Hospital',
                      'area': int(round(area)), 'bbox': (x, y, w, h)})
    return found


def read_obstacles(hsv, kernel):
    """Pure sensor vision: detect solid red obstacle cars on the road surface."""
    red = (cv2.inRange(hsv, (0, 60, 40), (15, 255, 255))
           | cv2.inRange(hsv, (165, 60, 40), (180, 255, 255)))
    red = cv2.morphologyEx(red, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(red, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 200:
            continue
        x, y, w, h = cv2.boundingRect(c)
        mid_y = y + h / 2.0
        if mid_y < 130:
            continue
        fill = np.count_nonzero(red[y:y + h, x:x + w]) / float(w * h)
        bright = cv2.inRange(hsv[y:y + h, x:x + w], (0, 0, 130), (180, 70, 255))
        if fill >= 0.12 and np.count_nonzero(bright) / float(w * h) < 0.10:
            out.append({'area': int(round(area)), 'cx': float(x + w / 2.0),
                        'cy': float(mid_y), 'bbox': (x, y, w, h)})
    return out


def inner_yellow_visible(hsv):
    # Inner yellow border should sit cleanly inside right-inner view (not barely grazing the far right edge)
    return int(np.count_nonzero(cv2.inRange(hsv[340:430, 380:605], (15, 70, 70), (35, 255, 255)))) > 40


def outer_yellow_visible(hsv):
    return int(np.count_nonzero(cv2.inRange(hsv[395:435, 70:210], (15, 70, 70), (35, 255, 255)))) > 40


class LaneTracker:
    """Multi-scanline lane centre detector with heading estimator."""
    SCAN_ROWS = (410, 350, 290)

    def __init__(self):
        self.half_width = {410: 210.0, 350: 175.0, 290: 140.0}
        self.near_prev = None
        self.heading_prev = 0.0

    def reset(self):
        """Clear temporal smoothing state on lane switches so prior-lane px never bleeds over."""
        self.near_prev = None
        self.heading_prev = 0.0

    def measure(self, hsv, lane):
        yellow = cv2.inRange(hsv, (15, 70, 70), (35, 255, 255))
        white = cv2.inRange(hsv, (0, 0, 170), (180, 50, 255))
        for m in (yellow, white):
            m[425:, 180:460] = 0      # bumper mask
            m[:190, :] = 0            # horizon / background mask

        inner = (lane == 'inner')
        centres = []
        y_oks = []
        for row in self.SCAN_ROWS:
            lo, hi = max(0, row - 8), min(480, row + 8)
            band_y, band_w = yellow[lo:hi, :], white[lo:hi, :]

            if inner:
                ys = np.where(band_y[:, 200:] > 0)
                y_ok = len(ys[1]) > 12
                y_x = float(200 + np.mean(ys[1])) if y_ok else None
                if y_x is not None:
                    trimmed = band_w.copy()
                    trimmed[:, int(max(0, y_x - 80)):] = 0
                    ws = np.where(trimmed > 0)
                else:
                    ws = np.where(band_w > 0)
            else:
                ys = np.where(band_y[:, :440] > 0)
                y_ok = len(ys[1]) > 12
                y_x = float(np.mean(ys[1])) if y_ok else None
                if y_x is not None:
                    trimmed = band_w.copy()
                    trimmed[:, :int(min(640, y_x + 80))] = 0
                    ws = np.where(trimmed > 0)
                else:
                    ws = np.where(band_w > 0)
            w_ok = len(ws[1]) > 12
            w_x = float(np.mean(ws[1])) if w_ok else None

            if y_ok and w_ok:
                gap = abs(y_x - w_x)
                if gap >= 100:
                    self.half_width[row] = 0.85 * self.half_width[row] + 0.15 * (gap / 2.0)
                    cx = (y_x + w_x) / 2.0
                else:
                    cx = y_x - self.half_width[row] if inner else y_x + self.half_width[row]
            elif y_ok:
                cx = y_x - self.half_width[row] if inner else y_x + self.half_width[row]
            elif w_ok:
                cx = w_x + self.half_width[row] if inner else w_x - self.half_width[row]
            else:
                cx = centres[-1] if centres else (320.0 if self.near_prev is None else self.near_prev)
            y_oks.append(y_ok)
            centres.append(max(60.0, min(580.0, float(cx))))

        near, mid, far = centres
        if self.near_prev is not None:
            near = 0.65 * near + 0.35 * self.near_prev
        self.near_prev = near

        if y_oks[0] != y_oks[1] and y_oks[1] == y_oks[2]:
            slope = (mid - far) / 60.0
        elif inner and not y_oks[0] and (near - mid) > 0:
            slope = 0.85 * math.tan(self.heading_prev)
        elif (not inner) and not y_oks[0] and (near - mid) < 0:
            slope = 0.85 * math.tan(self.heading_prev)
        else:
            slope = 0.70 * (near - mid) / 60.0 + 0.30 * (near - far) / 120.0
        raw_h = math.atan(slope)
        # Prevent single-frame dashed-white gap dropouts from collapsing turn heading to 0
        if abs(self.heading_prev) > 0.25 and abs(raw_h) < abs(self.heading_prev) - 0.14:
            if raw_h * self.heading_prev >= 0.0:
                raw_h = math.copysign(abs(self.heading_prev) - 0.14, self.heading_prev)
        heading = 0.60 * raw_h + 0.40 * self.heading_prev
        self.heading_prev = heading
        return 320.0 - near, heading


class LaneShift:
    """Smooth, closed-loop lane transition controller scaled by wheel travel."""
    def __init__(self):
        self.state = 'CRUISE'
        self.t0 = 0.0
        self.odo0 = 0.0
        self.finished_t = -100.0

    @property
    def busy(self):
        return self.state != 'CRUISE'

    def start(self, kind, t, odo=0.0):
        self.state, self.t0, self.odo0 = kind, t, odo

    def step(self, t, hsv, odo=None):
        """Returns (pixel_offset, arrived_lane_or_None)."""
        if self.state == 'CRUISE':
            return 0.0, None
        dt = t - self.t0
        arc = (odo - self.odo0) if odo is not None else (dt * 2.5)
        if self.state == 'TO_OUTER':
            ramp = min(1.0, arc / 1.8)
            offset = ramp * 175.0
            seen = outer_yellow_visible(hsv)
            target = 'outer'
            done = (arc >= 4.5 and seen) or arc >= 6.8 or dt >= 3.2
        else:
            ramp = min(1.0, arc / 1.8)
            offset = -ramp * 290.0
            seen = inner_yellow_visible(hsv)
            target = 'inner'
            done = (arc >= 4.8 and seen) or arc >= 6.8 or dt >= 5.5
        if done:
            self.state = 'CRUISE'
            self.finished_t = t
            return 0.0, target
        return offset, None


class MarkerPose:
    """Computes vehicle pose relative to Bay 1 ArUco marker."""
    def __init__(self):
        self.last = None

    @staticmethod
    def _bearing(corners):
        cx, cy = corners[:, 0].mean(), corners[:, 1].mean()
        xc = (cx - IMG_W / 2.0) / FOCAL_PX
        yc = (IMG_H / 2.0 - cy) / FOCAL_PX
        return float(np.arctan2(xc, np.cos(CAM_PITCH) + yc * np.sin(CAM_PITCH)))

    def update(self, corners):
        if corners is None:
            return self.last
        bearing = self._bearing(corners)
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            MARKER_CORNERS_3D, corners.astype(np.float32), CAMERA_MATRIX,
            np.zeros(5), flags=cv2.SOLVEPNP_IPPE_SQUARE)
        t = tvecs[0].flatten()
        rho = float(np.sqrt(max(t @ t - CAM_ABOVE_MK ** 2, 1e-6)))
        rot, _ = cv2.Rodrigues(rvecs[0])
        fwd_vec = rot.T @ np.array([0.0, 0.0, 1.0])
        yaw = float(np.arctan2(fwd_vec[0], -fwd_vec[2]))

        los = bearing + yaw
        lat_cam = -rho * np.sin(los)
        fwd_cam = rho * np.cos(los)
        lat_front = lat_cam + (WHEELBASE / 2.0 - CAM_AHEAD) * np.sin(yaw)
        forward = fwd_cam + CAM_AHEAD * np.cos(yaw)
        self.last = {'lateral': float(-lat_front), 'heading': float(-yaw),
                     'forward': float(forward), 'bearing': float(-bearing)}
        return self.last


class Docking:
    """Precision docking controller into Bay 1."""
    def __init__(self):
        self.pose = None
        self.prev_heading = 0.0
        self.prev_psi = 0.0
        self.lat_s = None
        self.head_s = None
        self.still = 0

    def command(self, pose, marker_visible=True):
        if pose is None:
            if self.pose is None:
                return 0.0, 0.5, False
            pose = self.pose
        else:
            self.pose = pose

        raw_lat, raw_head, fwd = pose['lateral'], pose['heading'], pose['forward']

        # Smooth single-frame IPPE pose jitter while ignoring sudden sign flips
        if self.lat_s is None:
            self.lat_s = raw_lat
            self.head_s = raw_head
        else:
            jump_lat = abs(raw_lat - self.lat_s)
            alpha_l = 0.25 if jump_lat > 0.04 else 0.55
            self.lat_s = (1.0 - alpha_l) * self.lat_s + alpha_l * raw_lat
            alpha_h = 0.25 if abs(raw_head - self.head_s) > 0.20 else 0.65
            self.head_s = (1.0 - alpha_h) * self.head_s + alpha_h * raw_head
        lat, heading = self.lat_s, self.head_s

        # Docking stop criteria: vehicle squarely parked inside Bay 1
        if fwd <= 0.302 or (fwd <= 0.315 and not marker_visible) or self.still > 0:
            self.still += 1
            return 0.0, 0.0, self.still >= 2
        self.still = 0

        speed = 2.998
        swing = np.deg2rad(28.5)
        lat_window = 0.032
        fine_cap = np.deg2rad(10.0)

        if fwd > 0.28:
            if lat > lat_window:
                want = -swing
            elif lat < -lat_window:
                want = swing
            else:
                want = -swing * (lat / lat_window)
        else:
            want = -float(np.clip(6.0 * lat, -fine_cap, fine_cap))

        step = np.clip(want - self.prev_psi, -np.deg2rad(7.5), np.deg2rad(4.5))
        psi = self.prev_psi + step
        self.prev_psi = psi

        err = heading - psi
        rate = heading - self.prev_heading
        self.prev_heading = heading
        dock_lim = np.deg2rad(26.0)
        steer = float(np.clip(-3.1 * err - 0.30 * rate, -dock_lim, dock_lim))
        return steer, speed, False


class SignWatch:
    """Tracks sign growth and drop-off to accurately pinpoint when vehicle is alongside."""
    def __init__(self, label, near_area, drop_peak, drop_ratio):
        self.label = label
        self.near_area = near_area
        self.drop_peak = drop_peak
        self.drop_ratio = drop_ratio
        self.peak = 0
        self.near_odo = None
        self.drop_odo = None

    def feed(self, signs, odo):
        sizes = [s['area'] for s in signs if s['label'] == self.label]
        area = max(sizes) if sizes else 0
        self.peak = max(self.peak, area)
        if self.near_odo is None and area >= self.near_area:
            self.near_odo = odo
        if (self.drop_odo is None and self.peak >= self.drop_peak
                and area < self.drop_ratio * self.peak):
            self.drop_odo = odo

    @property
    def anchor(self):
        return self.near_odo if self.near_odo is not None else self.drop_odo


class HoldTimer:
    """Halt timer that ensures stationary hold >= 5.0s in simulation time."""
    def __init__(self, hold=5.08, settle_frames=2):
        self.hold = hold
        self.settle_frames = settle_frames
        self.settled = 0
        self.t_start = None
        self._last_print = -1

    def tick(self, t, tag):
        if self.t_start is None:
            self.settled += 1
            if self.settled >= self.settle_frames:
                self.t_start = t
                print(f"[{tag}] Vehicle stationary at t_sim={t:.2f}s. Holding for {self.hold:.2f}s...")
            return False
        elapsed = t - self.t_start
        if int(elapsed) != self._last_print and int(elapsed) <= 5:
            self._last_print = int(elapsed)
            print(f"[{tag}] Holding stationary... {int(elapsed)}/5 s (t_sim={t:.2f}s)")
        return elapsed >= self.hold


class Car:
    """CoppeliaSim vehicle controller wrapper."""
    def __init__(self):
        if _EARLY_WATCH_THREAD is not None:
            _EARLY_WATCH_STOP.set()
            _EARLY_WATCH_THREAD.join(timeout=1.0)
        if _EARLY_CLIENT is not None and _EARLY_SIM is not None:
            self.client = _EARLY_CLIENT
            self.sim = _EARLY_SIM
        else:
            self.client = RemoteAPIClient()
            self.sim = self.client.require('sim')

        # Enforce real-time 1:1 simulation mode so simulation time advances 1:1 with real time
        try:
            self.sim.setBoolParam(self.sim.boolparam_realtime_simulation, True)
        except Exception:
            pass

        self.cam = _EARLY_HANDLES.get('cam') or self.sim.getObject(VISION_SENSOR)
        self.steer_l = _EARLY_HANDLES.get('steer_l') or self.sim.getObject(STEER_LEFT)
        self.steer_r = _EARLY_HANDLES.get('steer_r') or self.sim.getObject(STEER_RIGHT)
        self.motor_l = _EARLY_HANDLES.get('motor_l') or self.sim.getObject(MOTOR_LEFT)
        self.motor_r = _EARLY_HANDLES.get('motor_r') or self.sim.getObject(MOTOR_RIGHT)
        self.speed_cmd = 0.0

    def frame(self):
        self.sim.handleVisionSensor(self.cam)
        img_bytes, res = self.sim.getVisionSensorImg(self.cam, 0)
        if not img_bytes:
            return None
        arr = np.frombuffer(img_bytes, dtype=np.uint8).reshape((res[1], res[0], 3))
        return cv2.flip(cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), 0)

    def drive(self, left, right, speed):
        self.sim.setJointTargetPosition(self.steer_l, left)
        self.sim.setJointTargetPosition(self.steer_r, right)
        self.sim.setJointTargetVelocity(self.motor_l, speed)
        self.sim.setJointTargetVelocity(self.motor_r, speed)
        self.speed_cmd = speed

    def halt(self):
        self.drive(0.0, 0.0, 0.0)


class Run:
    """Main autonomous run manager."""
    HEADER = ["t_sim", "phase", "lane", "cmd_speed", "delta_deg", "err_near",
              "heading_deg", "signs", "obs_count", "obs_area_max", "obs_cx",
              "obs_cy", "marker_seen", "aruco_fwd", "aruco_lat", "odo_rad", "zone"]

    def __init__(self):
        self.car = Car()
        self.kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        self.aruco = cv2.aruco.ArucoDetector(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            cv2.aruco.DetectorParameters())
        self.lane_tracker = LaneTracker()
        self.shifter = LaneShift()
        self.marker_pose = MarkerPose()
        self.dock = Docking()

        # Sign watch for 1st Speed 40 sign
        self.sign1 = SignWatch('Speed40', SIGN1_NEAR_AREA, SIGN1_DROP_PEAK, SIGN1_DROP_RATIO)

        self.lane = 'inner'
        self.odo = 0.0
        self._t_prev = None
        self._t_steer_prev = None
        self.frames = 0
        self.recent_fwd = deque(maxlen=3)

        # State milestones
        self.hospital_done = False
        self.hospital_halting = False
        self.hospital_timer = None
        self.hospital_end_t = -100.0

        self.obstacle51_cleared = False
        self.zone_on = False
        self.zone_done = False
        self.zone_start_t = -100.0

        self.school_seen = False
        self.school_odo = None
        self.school_t = -100.0

        self.east_inner_done = False
        self.parking = False

        # Steering controller state
        self.bias = 0.0
        self.raw_err_prev = None
        self.d_err = 0.0
        self.delta = 0.0
        self.last_sharp_t = -100.0
        self.last_log_t = -10.0
        self.last_err = 0.0
        self.last_heading = 0.0

        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "task3_telemetry.csv")
        self.log_path = path
        self.log_file = open(path, "w", newline="", encoding="utf-8")
        self.log = csv.writer(self.log_file)
        self.log.writerow(self.HEADER)

    def _row(self, t, phase, speed, delta_deg, err, head_deg, signs, obs, pose, seen):
        big = max(obs, key=lambda o: o['area']) if obs else None
        sign_names = "|".join(s['label'] for s in signs) if signs else "None"
        fwd_str = f"{pose['forward']:.3f}" if (seen and pose) else "0"
        lat_str = f"{pose['lateral']:.3f}" if (seen and pose) else "0"
        self.log.writerow([
            f"{t:.2f}", phase, self.lane, f"{speed:.2f}",
            f"{delta_deg:.1f}", f"{err:.1f}", f"{head_deg:.1f}",
            sign_names, len(obs), big['area'] if big else 0,
            f"{big['cx']:.1f}" if big else "0", f"{big['cy']:.1f}" if big else "0",
            str(seen), fwd_str, lat_str,
            f"{self.odo:.2f}", int(self.zone_on)])
        if self.frames % 5 == 0:
            self.log_file.flush()

    def _warm_up(self):
        """Pre-run vision pipeline on a blank image so the first real frame has zero delay."""
        blank = np.zeros((IMG_H, IMG_W, 3), dtype=np.uint8)
        hsv = cv2.cvtColor(blank, cv2.COLOR_BGR2HSV)
        read_signs(hsv, self.kernel)
        read_obstacles(hsv, self.kernel)
        LaneTracker().measure(hsv, 'inner')
        self.aruco.detectMarkers(blank)
        MarkerPose()

    def _hospital(self, t, signs, obs):
        """Hospital pick-up halt logic (>= 5.08s stationary hold)."""
        if self.hospital_done or t <= 20.0:
            return False
        if not self.hospital_halting:
            for s in signs:
                if s['label'] == 'Hospital' and s['area'] >= 2200:
                    self.hospital_halting = True
                    self.hospital_timer = HoldTimer(hold=5.04, settle_frames=1)
                    print(f"\n[HOSPITAL] Pick-up point reached at t_sim={t:.2f}s (area={s['area']})")
                    break
        if not self.hospital_halting:
            return False
        self.car.halt()
        if self.hospital_timer.tick(t, "HOSPITAL"):
            self.hospital_done = True
            self.hospital_halting = False
            self.hospital_end_t = t
            print(f"[HOSPITAL] Hold complete at t_sim={t:.2f}s! Resuming lap.\n")
        self._row(t, "HOSPITAL_HALT", 0.0, 0.0, 0.0, 0.0,
                  [{'label': 'Hospital', 'area': 0}], obs, None, False)
        return True

    def _lane_control(self, t, hsv, obs, pose, marker_seen, base_speed):
        err, heading = self.lane_tracker.measure(hsv, self.lane)

        # ---------------- Hop 1: Inner -> Outer to clear Obstacle 51 (North road) ----------------
        if (not self.shifter.busy and self.lane == 'inner' and not self.obstacle51_cleared
                and self.hospital_done and t - self.hospital_end_t > 5.0
                and t - self.shifter.finished_t > 6.0):
            for o in obs:
                if 150 <= o['cx'] <= 490 and o['cy'] >= 130 and o['area'] >= 500:
                    self.shifter.start('TO_OUTER', t, self.odo)
                    print(f"[AVOIDANCE] Camera detected Obstacle 51 ahead (area={o['area']}) - hopping to OUTER lane")
                    break

        # ---------------- Hop 2: Outer -> Inner to clear Obstacle 52 (East road) ----------------
        # CRITICAL USER INSTRUCTION:
        # - NO lane change during the school curve!
        # - Vehicle remains in OUTER lane through the entire school curve and enters the East turn/road.
        # - Shifting to INNER lane occurs ONLY after School S-curve when camera detects Obstacle 52 ahead!
        elif (not self.shifter.busy and self.lane == 'outer' and self.school_seen and not self.east_inner_done):
            odo_past_school = (self.odo - self.school_odo) if self.school_odo is not None else 0.0
            time_past_school = t - self.school_t

            # Confirm vehicle has cleared the School S-curve (left bend done, heading turning/facing East)
            is_straight = abs(math.degrees(heading)) <= 15.0 and abs(math.degrees(self.delta)) <= 15.0

            # Camera detection of red Obstacle 52 ahead on the East road (including right side entering Turn 3)
            saw_obs52 = any(100 <= o['cx'] <= 630 and o['cy'] >= 120 and o['area'] >= 900 for o in obs)

            if (odo_past_school >= 26.2 or time_past_school >= 21.6) and (
                (heading < -0.02 and saw_obs52) or (is_straight and odo_past_school >= 31.0)
            ):
                self.shifter.start('TO_INNER', t, self.odo)
                reason = "Camera detected Obstacle 52 ahead" if saw_obs52 else "Straight East road reached"
                print(f"\n[AVOIDANCE] {reason} at t_sim={t:.2f}s (odo={self.odo:.1f} rad)! Shifting to INNER lane before Obstacle 52...\n")

        offset, arrived = self.shifter.step(t, hsv, self.odo)
        if arrived is not None:
            self.lane = arrived
            if arrived == 'outer':
                self.obstacle51_cleared = True
            else:
                self.east_inner_done = True
            self.lane_tracker.reset()
            self.raw_err_prev = None
            self.d_err = 0.0
            self.bias = 0.0
            err, heading = self.lane_tracker.measure(hsv, self.lane)
            print(f"[AVOIDANCE] Now securely in {arrived.upper()} lane at t_sim={t:.1f}s")

        # Keep car centered cleanly off yellow border lines across all curves and straights
        if self.lane == 'inner':
            turn_r = max(0.0, -heading) + 0.85 * max(0.0, -self.delta)
            if self.east_inner_done:
                if getattr(self, '_east_enter_odo', None) is None:
                    self._east_enter_odo = self.odo
                in_catch = (self.odo - self._east_enter_odo) < 3.0
                # Outward bias in East & Turn 4 keeps tires cleanly off the right yellow border
                str_gate = max(0.0, min(1.0, (0.24 - abs(self.delta)) / 0.05))
                bias_goal = -4.0 * str_gate + 56.0 * turn_r - 20.0 * str_gate * max(0.0, heading)
                if in_catch and heading < 0.20:
                    bias_goal += 80.0
            else:
                # Outward bias in Turn 1 & Turn 2 keeps tires cleanly off the inner yellow curb
                bias_goal = -6.0 * max(0.0, 1.0 - abs(heading) / 0.25) + 72.0 * turn_r
        else:
            if getattr(self, '_outer_enter_odo', None) is None:
                self._outer_enter_odo = self.odo
            turn_l = max(0.0, heading) + 0.85 * max(0.0, self.delta)
            w_l = min(1.0, max(0.0, heading / 0.08))
            bias_l = -68.0 * max(0.0, turn_l - 0.14)
            past_obs51 = (self.zone_on and self.sign1.anchor is not None
                          and (self.odo - self.sign1.anchor) >= 18.0)
            k_turn3 = 125.0 if past_obs51 else 72.0
            base_r = -25.0 if past_obs51 else -15.5
            bias_r = base_r + k_turn3 * min(0.0, heading)
            bias_goal = w_l * bias_l + (1.0 - w_l) * bias_r
            # Dampen initial TO_OUTER edge-jump (+170..+260 err) before the outer curb settles into view
            if (self.odo - self._outer_enter_odo) < 7.0 and err > 60.0:
                bias_goal -= 60.0

        # Frame-rate-independent dt scaling for consistent steering & EMA across 2.5Hz..15Hz
        dt_steer = 0.20 if self._t_steer_prev is None else max(0.05, min(0.50, t - self._t_steer_prev))
        self._t_steer_prev = t
        rate_scale = max(0.5, min(2.0, 0.20 / dt_steer))
        alpha_b = 1.0 - (0.80 ** (dt_steer / 0.20))
        self.bias = (1.0 - alpha_b) * self.bias + alpha_b * bias_goal

        # Smoothed derivative of measurement error
        if self.raw_err_prev is None:
            self.raw_err_prev = err
        self.d_err = 0.70 * self.d_err + 0.30 * (err - self.raw_err_prev) * rate_scale
        self.raw_err_prev = err

        target = 0.45 * heading + math.atan(0.0048 * (err + offset + self.bias) + 0.0022 * self.d_err)
        if (not self.shifter.busy and self.lane == 'outer' and self.obstacle51_cleared
                and not self.school_seen and (self.odo - self._outer_enter_odo) < 6.5):
            target = min(target, np.deg2rad(12.5))
        target = max(-0.48, min(0.48, target))
        max_step = np.deg2rad(3.8) * (dt_steer / 0.20)
        max_step = float(max(np.deg2rad(2.0), min(np.deg2rad(9.0), max_step)))
        self.delta = self.delta + float(np.clip(target - self.delta, -max_step, max_step))
        left, right = split_steering(self.delta)

        speed = base_speed

        self.car.drive(left, right, speed)
        self.last_err, self.last_heading = err, heading
        return speed, err, heading

    def _can_park(self):
        return (self.hospital_done and self.obstacle51_cleared and self.east_inner_done
                and self.lane == 'inner' and self.school_seen)

    def go(self):
        print("=" * 65)
        print(" [NV_1358] Task 3A Mini Theme Run - Autonomous Sensor Controller")
        print("=" * 65)
        sim = self.car.sim
        print(f"[LOG] Telemetry output -> {self.log_path}")
        self._warm_up()

        # Enforce real-time 1:1 simulation mode
        try:
            sim.setBoolParam(sim.boolparam_realtime_simulation, True)
        except Exception:
            pass

        print("Waiting for simulation to start...")
        while sim.getSimulationState() == 0:
            time.sleep(0.002)

        # IMMEDIATELY command drive speed at spawn to eliminate any startup latency!
        self.car.drive(0.0, 0.0, SPEED_NORMAL)
        t_go = sim.getSimulationTime()
        self._t_prev = t_go
        print(f">>> Simulation running - first drive command sent at sim t={t_go:.2f}s <<<\n")

        try:
            while sim.getSimulationState() != 0:
                t = sim.getSimulationTime()
                frame = self.car.frame()
                if frame is None:
                    time.sleep(0.005)
                    continue
                self.frames += 1
                if self.frames == 1:
                    print(f"[START] First camera frame processed at sim t={t:.2f}s")

                # Integrate wheel travel in radians
                if self._t_prev is not None:
                    self.odo += self.car.speed_cmd * (t - self._t_prev)
                self._t_prev = t

                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                signs = read_signs(hsv, self.kernel)
                obs = read_obstacles(hsv, self.kernel)
                corners, ids, _ = self.aruco.detectMarkers(frame)
                id_list = ids.flatten().tolist() if ids is not None else []

                # ---------------- 1. Hospital Pick-Up Halt ----------------
                if self._hospital(t, signs, obs):
                    continue

                # ---------------- Bay 1 ArUco Marker Pose ----------------
                marker_seen = False
                bay_corners = None
                if BAY_MARKER_ID in id_list:
                    bay_corners = corners[id_list.index(BAY_MARKER_ID)].reshape(4, 2)
                    marker_seen = True
                pose = self.marker_pose.update(bay_corners)

                # ---------------- 2. 1st Speed 40 Sign (Zone Entry) ----------------
                # Trigger: Camera tracks sign size. Slows down right before / at the sign board.
                zone_gate = self.hospital_done and self.obstacle51_cleared
                if zone_gate and not (self.zone_on or self.zone_done):
                    self.sign1.feed(signs, self.odo)
                    w = self.sign1
                    start_due = False
                    if w.near_odo is not None and self.odo - w.near_odo >= ZONE_START_ARC_NEAR:
                        start_due = True
                    elif w.drop_odo is not None and self.odo - w.drop_odo >= ZONE_START_ARC_DROP:
                        start_due = True

                    if start_due:
                        self.zone_on = True
                        self.zone_start_t = t
                        print(f"\n[SPEED 40 ZONE] 1st Speed 40 sign reached! Slowing to {SPEED_ZONE_40} rad/s (t={t:.2f}s, odo={self.odo:.1f} rad)\n")

                # ---------------- 3. School Landmark Detection ----------------
                # Per official rules: School is not a stop. The car drives past in the OUTER lane.
                if self.zone_on and not self.school_seen:
                    # Filter out Sign 1 top-edge misclassifications before turning toward School
                    if (self.sign1.anchor is not None and (self.odo - self.sign1.anchor >= 42.0)
                            and not any(s['label'] == 'Speed40' for s in signs)):
                        if any(s['label'] == 'School' and s['area'] >= 1000 for s in signs):
                            self.school_seen = True
                            self.school_odo = self.odo
                            self.school_t = t
                            print(f"\n[SCHOOL] School landmark passed at t_sim={t:.2f}s (odo={self.odo:.1f} rad). Driving past in OUTER lane.\n")

                # ---------------- 4. 2nd Speed 40 Sign (Zone Exit) ----------------
                # CRITICAL USER INSTRUCTION:
                # - DO NOT speed up before the 2nd Speed 40 sign!
                # - Maintain <= 1.20 rad/s down the East road and throughout Turn 4!
                # - The Speed 40 zone ends ONLY when Turn 4 is fully completed, the vehicle is straightened
                #   on the South road facing Bay 1, and reaches the 2nd Speed 40 sign post (fwd <= 0.798m).
                if self.zone_on and self.east_inner_done and (t - self.zone_start_t > 55.0):
                    # Check vehicle alignment on South road facing Bay 1 (reject negative IPPE flips)
                    on_south_lane = (marker_seen and (pose is not None)
                                     and (abs(pose['lateral']) <= 0.35)
                                     and (abs(math.degrees(self.last_heading)) <= 36.0))
                    if not on_south_lane:
                        self.recent_fwd.clear()
                    else:
                        self.recent_fwd.append(pose['forward'])

                    if len(self.recent_fwd) >= 2 and float(np.median(self.recent_fwd)) <= ZONE_END_MARKER_FWD:
                        self.zone_on = False
                        self.zone_done = True
                        print(f"\n[SPEED 40 ZONE] 2nd Speed 40 sign reached at t_sim={t:.2f}s (med_fwd={float(np.median(self.recent_fwd)):.3f}m)!")
                        print(f"[SPEED 40 ZONE] Speed 40 zone completed cleanly! Resuming {SPEED_NORMAL} rad/s.\n")

                # Current speed regime
                if self.zone_on:
                    base_speed = SPEED_ZONE_40
                else:
                    base_speed = SPEED_NORMAL

                # ---------------- 5. Bay 1 Precision Docking Handover ----------------
                if (not self.parking and self._can_park() and marker_seen and pose is not None
                        and (-0.05 <= pose['lateral'] <= 0.45) and pose['forward'] <= 0.73):
                    self.parking = True
                    self.zone_on = False
                    self.zone_done = True
                    print(f"\n[PARKING] Handover to Bay 1 docking planner at t_sim={t:.2f}s (fwd={pose['forward']:.3f}m, lat={pose['lateral']:.3f}m)\n")

                if self.parking:
                    steer, speed, parked = self.dock.command(pose, marker_seen)
                    if parked:
                        self.car.halt()
                        print(f"\n[PARKED] Successfully docked squarely in Bay 1 at t_sim={t:.2f}s! Run finished.\n")
                        break
                    left, right = split_steering(steer)
                    self.car.drive(left, right, speed)
                    self._row(t, "PARKING", speed, math.degrees(steer), 0.0, 0.0,
                              [{'label': 'Parking', 'area': 0}], obs, pose, marker_seen)
                    continue

                # ---------------- 6. Normal Closed-Loop Lane Following ----------------
                speed, err, heading = self._lane_control(t, hsv, obs, pose, marker_seen, base_speed)
                phase = ("SHIFT_" + self.shifter.state if self.shifter.busy else
                         "SPEED_40_ZONE" if self.zone_on else "LANE_FOLLOWING")
                self._row(t, phase, speed, math.degrees(self.delta), err,
                          math.degrees(heading), signs, obs, pose, marker_seen)

                if t - self.last_log_t >= 2.0:
                    self.last_log_t = t
                    print(f"[t={t:6.1f}s] {phase:<14s} lane={self.lane:<5s} "
                          f"speed={speed:.2f} odo={self.odo:6.1f} rad")

        except KeyboardInterrupt:
            print("\n[STOP] Interrupted by user.")
        except Exception as exc:
            import traceback
            print(f"\n[ERROR] {exc}")
            traceback.print_exc()
        finally:
            try:
                self.car.halt()
            except Exception:
                pass
            try:
                self.log_file.flush()
                self.log_file.close()
            except Exception:
                pass
        print("Run complete.")


def main():
    Run().go()
    sys.exit(0)


if __name__ == '__main__':
    main()
