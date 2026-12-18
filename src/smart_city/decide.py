# -*- coding: utf-8 -*-
"""Bai 3 - DECIDE (30d): Giai quyet xung dot bien bao <-> LiDAR & thong so do xe Ackermann.

Muc 8.5 The le FA2026:
  - Nut giao xung dot (15d): phat hien mau thuan giua bien bao (Camera) va lan
    bi chan (LiDAR) -> tam dung an toan -> chon huong thay the kha thi.
  - Dung do Ackermann (15d): sai so tam <= 10cm, lech huong <= 15 deg,
    dung han >= 3.0s, so lan chinh huong <= 3.

Python 3.6 compatible.
"""

from __future__ import print_function

import math


class AckermannParkingSpec(object):
    """Thong so hinh hoc & dung sai do xe Ackermann cho Bai 3 - DECIDE."""

    def __init__(self, wheelbase_m=0.165, max_steer_deg=35.0,
                 min_hold_stop_s=3.5, max_center_error_m=0.10,
                 max_heading_error_deg=15.0, max_maneuvers=3):
        self.wheelbase_m = float(wheelbase_m)
        self.max_steer_deg = float(max_steer_deg)
        self.min_hold_stop_s = float(min_hold_stop_s)
        self.max_center_error_m = float(max_center_error_m)
        self.max_heading_error_deg = float(max_heading_error_deg)
        self.max_maneuvers = int(max_maneuvers)

    @property
    def min_turn_radius_m(self):
        return self.wheelbase_m / max(1e-3, math.tan(math.radians(self.max_steer_deg)))


class DecideConflictArbitrator(object):
    """Kiem tra xung dot giua huong bien bao (SEE) va trang thai vat can LiDAR (SENSE)."""

    def __init__(self, branch_blocked_m=0.55, safety_pause_s=1.0):
        self.branch_blocked_m = float(branch_blocked_m)
        self.safety_pause_s = float(safety_pause_s)

    def is_blocked(self, direction, lidar_state):
        if lidar_state is None or not lidar_state.active:
            return False
        if direction == 'left':
            return lidar_state.min_left_m < self.branch_blocked_m
        if direction == 'right':
            return lidar_state.min_right_m < self.branch_blocked_m
        return lidar_state.min_front_m < self.branch_blocked_m

    def choose_fallback(self, wanted_dir, openings, lidar_state):
        """Tra ve huong thay the an toan: 0 (di thang), -1 (trai), +1 (phai)."""
        if not self.is_blocked('straight', lidar_state) and openings.get('fwd', 0.0) > 0.35:
            return 0
        opp = 'right' if wanted_dir < 0 else 'left'
        if not self.is_blocked(opp, lidar_state):
            return -wanted_dir
        return 0
