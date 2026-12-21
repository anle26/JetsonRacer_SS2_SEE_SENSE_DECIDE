# -*- coding: utf-8 -*-
"""Bai 2 - SENSE (35d): Cam nhan khong gian (LiDAR 2D + Vung thieu sang + Vat can thap).

Khi test rieng Bai 1 - SEE (chua ket noi LiDAR), `LidarState(active=False)` giu
pipeline SEE chay binh thuong. Khi bat LiDAR (`/scan`), chi can cap nhat `LidarState`
de kich hoat phanh khan cap, ne vat can va bam hanh lang trong vung thieu sang.

Python 3.6 compatible.
"""

from __future__ import print_function

import numpy as np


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
    """Bo loc an toan SENSE: phanh/ne LiDAR + bam hanh lang vung thieu sang."""

    def __init__(self, stop_dist_m=0.32, avoid_dist_m=0.72, dark_luma_thresh=45.0,
                 dark_max_throttle=0.16):
        self.stop_dist_m = float(stop_dist_m)
        self.avoid_dist_m = float(avoid_dist_m)
        self.dark_luma_thresh = float(dark_luma_thresh)
        self.dark_max_throttle = float(dark_max_throttle)

    def is_dark_zone(self, bgr):
        """Phat hien khu vuc thieu sang (lay mau buoc nhay 8px -> nhanh hon 64x!)."""
        if bgr is None:
            return False
        mean_luma = float(np.mean(bgr[::8, ::8]))
        return mean_luma < self.dark_luma_thresh

    def filter_command(self, steer, throttle, lidar_state, dark_zone=False):
        """Loc lenh lai/ga theo khoang cach vat can LiDAR va trang thai thieu sang."""
        if lidar_state is None or not lidar_state.active:
            return steer, throttle, ('DARK_SLOW' if dark_zone else '')

        if lidar_state.min_front_m <= self.stop_dist_m and throttle > 0.0:
            return 0.0, 0.0, 'LIDAR_STOP'

        if dark_zone and throttle > 0.0:
            # Bam tam hanh lang hep bang chenh lech khoang cach trai - phai tu LiDAR
            err = float(np.clip((lidar_state.min_right_m - lidar_state.min_left_m) * 1.2, -0.75, 0.75))
            return err, min(throttle, self.dark_max_throttle), 'LIDAR_DARK_CORRIDOR'

        if lidar_state.min_front_m <= self.avoid_dist_m and throttle > 0.0:
            scale = max(0.35, (lidar_state.min_front_m - self.stop_dist_m) /
                        max(0.05, self.avoid_dist_m - self.stop_dist_m))
            blended_steer = 0.55 * steer + 0.45 * lidar_state.gap_steer
            return blended_steer, throttle * scale, 'LIDAR_AVOID'

        return steer, throttle, ''
