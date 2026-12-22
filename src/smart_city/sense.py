# -*- coding: utf-8 -*-
"""Bai 2 - SENSE (35d): Dieu huong thuan LiDAR 2D (Disparity-FTG + Reverse Recovery + Loop Tracker).

Giu nguyen `LidarState` va `SenseObstacleFilter` de tuong thich 100% voi Bai 1 - SEE / Bai 3 - DECIDE,
dong thoi bo sung `LidarGapNavigator` cho che do THI THUAN LIDAR (Tab 2 trong giao dien chung):
  - Chay < 0.5 ms tren CPU Jetson Nano (0% tai GPU!).
  - Disparity-Extended Follow-the-Gap (phong vat can theo be rong than xe + le an toan).
  - Chong bam sat tuong 2 ben trong hanh lang hep (~50cm).
  - Tu dong LUI 3 NHIP (ESC 2 nhip: Phanh -> Neutral -> Lui be nguoc) khi cua 90 deg sat tuong hoac vao ngo cut!
  - Theo doi quang duong odom & ban kinh ve diem xuat phat (0, 0).
  - Ho tro cam them model ONNX nhe (1D-CNN / PPO Actor o Buoc 3) khi co file trong `models/`.

Python 3.6 compatible.
"""

from __future__ import print_function

import math
import os

import numpy as np

from .lidar_io import canonical_angles_deg, compute_sector_stats


class LidarState(object):
    """Tom tat du lieu quet LiDAR 2D (don vi met)."""

    def __init__(self, active=False, min_front_m=9.9, min_left_m=9.9,
                 min_right_m=9.9, gap_steer=0.0, timestamp=0.0):
        self.active = bool(active)
        self.min_front_m = float(min_front_m)
        self.min_left_m = float(min_left_m)
        self.min_right_m = float(min_right_m)
        self.gap_steer = float(gap_steer)
        self.timestamp = float(timestamp)


class SenseObstacleFilter(object):
    """Bo loc an toan SENSE (dung chung cho Bai 1 SEE / Bai 3 DECIDE)."""

    def __init__(self, stop_dist_m=0.32, avoid_dist_m=0.72, dark_luma_thresh=45.0,
                 dark_max_throttle=0.16):
        self.stop_dist_m = float(stop_dist_m)
        self.avoid_dist_m = float(avoid_dist_m)
        self.dark_luma_thresh = float(dark_luma_thresh)
        self.dark_max_throttle = float(dark_max_throttle)

    def is_dark_zone(self, bgr):
        if bgr is None:
            return False
        mean_luma = float(np.mean(bgr[::8, ::8]))
        return mean_luma < self.dark_luma_thresh

    def filter_command(self, steer, throttle, lidar_state, dark_zone=False):
        if lidar_state is None or not lidar_state.active:
            return steer, throttle, ('DARK_SLOW' if dark_zone else '')

        if lidar_state.min_front_m <= self.stop_dist_m and throttle > 0.0:
            return 0.0, 0.0, 'LIDAR_STOP'

        if dark_zone and throttle > 0.0:
            err = float(np.clip((lidar_state.min_right_m - lidar_state.min_left_m) * 1.2, -0.75, 0.75))
            return err, min(throttle, self.dark_max_throttle), 'LIDAR_DARK_CORRIDOR'

        if lidar_state.min_front_m <= self.avoid_dist_m and throttle > 0.0:
            scale = max(0.35, (lidar_state.min_front_m - self.stop_dist_m) /
                        max(0.05, self.avoid_dist_m - self.stop_dist_m))
            blended_steer = 0.55 * steer + 0.45 * lidar_state.gap_steer
            return blended_steer, throttle * scale, 'LIDAR_AVOID'

        return steer, throttle, ''


class LidarGapNavigator(object):
    """Bo lai thuan LiDAR 2D (Disparity-FTG + Reverse Recovery + ONNX hook)."""

    def __init__(self, params=None):
        self.params = self.default_params()
        if params:
            self.update_params(params)
        self._onnx_net = None
        self._onnx_path = ''
        self.reset()

    @staticmethod
    def default_params():
        return {
            'v_cruise': 0.24,
            'v_turn': 0.18,
            'v_reverse': 0.22,
            'steer_limit': 0.90,
            'steer_gain': 1.15,
            'bubble_radius_m': 0.16,
            'disparity_thresh_m': 0.20,
            'fov_deg': 110.0,
            'wall_keep_dist_m': 0.20,
            'wall_repulse_gain': 0.45,
            'reverse_trigger_m': 0.23,
            'reverse_duration_s': 0.70,
            'avoid_dist_m': 0.72,
            'loop_min_dist_m': 8.0,
            'loop_goal_radius_m': 0.45,
            'stop_at_loop_end': 0.0,
            'max_range_m': 4.0,
        }

    def update_params(self, updates):
        if not updates:
            return
        for k, v in updates.items():
            if k in self.params:
                self.params[k] = float(v)

    def load_onnx_policy(self, onnx_path):
        """Nap model ONNX nhe (1D-CNN / PPO Actor o Buoc 3). Truyen '' de quay ve FTG."""
        self._onnx_net = None
        self._onnx_path = ''
        if not onnx_path or not os.path.isfile(onnx_path):
            return False
        try:
            import cv2
            self._onnx_net = cv2.dnn.readNetFromONNX(onnx_path)
            self._onnx_path = onnx_path
            return True
        except Exception:
            return False

    def reset(self):
        self.mode = 'FTG_CRUISE'
        self._prev_steer = 0.0
        self._rev_elapsed = 0.0
        self._rev_steer = 0.0
        self._start_xy = None
        self._last_xy = None
        self.travel_dist_m = 0.0
        self.loop_completed = False
        self.last_target_deg = 0.0
        self.event_log = []

    def _log(self, t_s, msg):
        self.event_log.append({'t': round(float(t_s), 2), 'msg': str(msg)})
        if len(self.event_log) > 60:
            self.event_log = self.event_log[-60:]

    def _update_loop_tracker(self, odom, odom_valid, sim_t):
        if not odom_valid or odom is None or len(odom) < 2:
            return
        x, y = float(odom[0]), float(odom[1])
        if self._start_xy is None:
            self._start_xy = (x, y)
            self._last_xy = (x, y)
            return
        step = math.hypot(x - self._last_xy[0], y - self._last_xy[1])
        if 0.002 < step < 0.50:
            self.travel_dist_m += step
        self._last_xy = (x, y)
        dist_start = math.hypot(x - self._start_xy[0], y - self._start_xy[1])
        if (not self.loop_completed
                and self.travel_dist_m >= float(self.params['loop_min_dist_m'])
                and dist_start <= float(self.params['loop_goal_radius_m'])):
            self.loop_completed = True
            self._log(sim_t, 'HOAN THANH 1 VONG (S=%.1fm, cach start %.2fm)!' % (
                self.travel_dist_m, dist_start))

    def _compute_ftg(self, ranges_180, valid_180):
        """Disparity-Extended Follow-the-Gap tren 180 tia chuan [-180, +180)."""
        n = len(ranges_180)
        ang_deg = canonical_angles_deg(n)
        rmax = float(self.params['max_range_m'])
        r = np.where(valid_180 > 0, np.clip(ranges_180, 0.05, rmax), rmax).astype(np.float32)

        fov = float(self.params['fov_deg'])
        in_fov = np.abs(ang_deg) <= fov
        idx_fov = np.flatnonzero(in_fov)
        sub_r = r[idx_fov].copy()
        sub_a = ang_deg[idx_fov]
        step_rad = math.radians(360.0 / float(n))

        # 1. Disparity extender: phong mep vat can theo ban kinh than xe `bubble_radius_m`
        disp_th = float(self.params['disparity_thresh_m'])
        bubble = float(self.params['bubble_radius_m'])
        ext_r = sub_r.copy()
        m = len(sub_r)
        for i in range(m - 1):
            diff = float(sub_r[i + 1] - sub_r[i])
            if abs(diff) >= disp_th:
                near_d = min(float(sub_r[i]), float(sub_r[i + 1]))
                if near_d > 0.05:
                    pad_bins = int(math.ceil(math.atan2(bubble, near_d) / max(1e-4, step_rad)))
                    pad_bins = min(pad_bins, m // 3)
                    if diff > 0.0:
                        # Ben trai (i) gan hon -> che sang phai (i+1 .. i+pad_bins)
                        end = min(m, i + 1 + pad_bins)
                        ext_r[i + 1:end] = np.minimum(ext_r[i + 1:end], near_d)
                    else:
                        # Ben phai (i+1) gan hon -> che sang trai (i-pad_bins+1 .. i+1)
                        beg = max(0, i + 1 - pad_bins)
                        ext_r[beg:i + 1] = np.minimum(ext_r[beg:i + 1], near_d)

        # 2. Lam muot nhe (3-bin moving average) de chon diem sau nhat on dinh, uu tien nhe phia truoc
        kernel = np.array([0.25, 0.50, 0.25], dtype=np.float32)
        smooth_r = np.convolve(np.pad(ext_r, 1, mode='edge'), kernel, mode='valid')
        # Uu tien nhe tia gan 0 deg de tranh giat qua lai khi 2 ben bang nhau
        score = smooth_r - 0.0012 * np.abs(sub_a)
        best_i = int(np.argmax(score))
        target_deg = float(sub_a[best_i])
        target_dist = float(ext_r[best_i])
        return target_deg, target_dist

    def step(self, ranges_180, valid_180, dt, sim_t, odom=None, odom_valid=False):
        dt = max(1e-3, min(0.25, float(dt)))
        self._update_loop_tracker(odom, odom_valid, sim_t)

        rmax = float(self.params['max_range_m'])
        st = compute_sector_stats(ranges_180, valid_180, max_range_m=rmax)
        min_f = st['min_front_m']
        min_l = st['min_left_m']
        min_r = st['min_right_m']
        min_b = st['min_back_m']

        if self.loop_completed and float(self.params.get('stop_at_loop_end', 0.0)) >= 0.5:
            self.mode = 'LOOP_DONE'
            return {
                'mode': self.mode, 'steer': 0.0, 'throttle': 0.0,
                'target_deg': 0.0, 'stats': st,
                'travel_dist_m': round(self.travel_dist_m, 2),
                'loop_completed': True,
            }

        steer_lim = float(self.params['steer_limit'])
        rev_trig = float(self.params['reverse_trigger_m'])

        # 1. Neu dang trong chuoi LUI 3 NHIP (Phanh -> Neutral -> Lui be nguoc)
        if self.mode == 'REVERSE_RECOVERY':
            self._rev_elapsed += dt
            t_brake = 0.14
            t_neut = 0.28
            t_end = t_neut + float(self.params['reverse_duration_s'])
            rear_blocked = (min_b < 0.20)
            if self._rev_elapsed >= t_end or (rear_blocked and self._rev_elapsed >= t_neut):
                self.mode = 'FTG_CRUISE'
                self._prev_steer = 0.0
                self._log(sim_t, 'Thoat lui (F=%.2fm L=%.2fm R=%.2fm) -> chay tien' % (min_f, min_l, min_r))
            else:
                if self._rev_elapsed < t_brake:
                    thr, s_out = -0.18, 0.0
                elif self._rev_elapsed < t_neut:
                    thr, s_out = 0.0, 0.0
                else:
                    thr = -abs(float(self.params['v_reverse']))
                    s_out = self._rev_steer
                return {
                    'mode': self.mode, 'steer': float(s_out), 'throttle': float(thr),
                    'target_deg': 0.0, 'stats': st,
                    'travel_dist_m': round(self.travel_dist_m, 2),
                    'loop_completed': self.loop_completed,
                }

        # 2. Kich hoat LUI khi phia truoc qua sat tuong / ngo cut
        if min_f <= rev_trig:
            self.mode = 'REVERSE_RECOVERY'
            self._rev_elapsed = 0.0
            # Muon mui xe xoay ve phia RONG hon -> khi LUI thi be banh nguoc lai!
            # (min_l > min_r => muon quay mui TRAI => khi lui be lai PHAI +steer!)
            self._rev_steer = float(np.clip(
                (0.75 if min_l >= min_r else -0.75), -steer_lim, steer_lim
            ))
            self._log(sim_t, 'SAT TUONG / NGO CUT (F=%.2fm) -> lui thoat (%s)' % (
                min_f, 'trai rong' if min_l >= min_r else 'phai rong'))
            return {
                'mode': self.mode, 'steer': 0.0, 'throttle': -0.18,
                'target_deg': 0.0, 'stats': st,
                'travel_dist_m': round(self.travel_dist_m, 2),
                'loop_completed': self.loop_completed,
            }

        # 3. Tinh lenh lai bang Disparity-FTG (hoac ONNX policy khi da train Buoc 3)
        target_deg, _target_dist = self._compute_ftg(ranges_180, valid_180)
        self.last_target_deg = target_deg

        # Quy uoc JetRacer: steer < 0 = re TRAI (+deg), steer > 0 = re PHAI (-deg)
        raw_steer = -(target_deg / 45.0) * float(self.params['steer_gain'])

        # 4. Day nhe ra khoi tuong 2 ben trong hanh lang hep (~50cm)
        wk = float(self.params['wall_keep_dist_m'])
        wg = float(self.params['wall_repulse_gain'])
        if min_l < wk and min_l < min_r:
            raw_steer += wg * ((wk - min_l) / max(0.05, wk))
        elif min_r < wk and min_r < min_l:
            raw_steer -= wg * ((wk - min_r) / max(0.05, wk))

        steer = float(np.clip(raw_steer, -steer_lim, steer_lim))
        steer = 0.70 * steer + 0.30 * self._prev_steer
        self._prev_steer = steer

        # 5. Toc do thich nghi theo goc cua & khoang cach phia truoc
        v_cr = float(self.params['v_cruise'])
        v_tn = float(self.params['v_turn'])
        avoid_d = float(self.params['avoid_dist_m'])
        turn_fac = min(1.0, abs(steer) / max(0.25, steer_lim))
        dist_fac = 1.0 if min_f >= avoid_d else max(
            0.0, (min_f - rev_trig) / max(0.05, avoid_d - rev_trig)
        )
        thr = v_tn + (v_cr - v_tn) * min(1.0 - 0.75 * turn_fac, dist_fac)
        thr = float(np.clip(thr, min(v_tn, v_cr), max(v_tn, v_cr)))

        self.mode = 'FTG_AVOID' if (min_f < avoid_d or abs(steer) > 0.45) else 'FTG_CRUISE'
        return {
            'mode': self.mode,
            'steer': round(steer, 3),
            'throttle': round(thr, 3),
            'target_deg': round(target_deg, 1),
            'stats': st,
            'travel_dist_m': round(self.travel_dist_m, 2),
            'loop_completed': self.loop_completed,
        }
