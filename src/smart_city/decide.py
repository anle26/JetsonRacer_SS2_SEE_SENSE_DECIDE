# -*- coding: utf-8 -*-
"""Bai 3 - DECIDE (30d): Hop nhat LiDAR 2D (do duong + luon vat can T/P) & Camera (chi den xanh/do).

Kien truc ro rang, on dinh tren Jetson Nano 5W:
  1. LiDAR 2D (`LidarGapNavigator`): chiu trach nhiem 100% do duong, giu hanh lang,
     luon qua vat can sang TRAI hoac PHAI tuy vi tri vat can, tranh ngo cut, DWA chong va cham.
  2. Camera (`SeeYoloModel` -> `DecideTrafficLightGate`): CHI nhan dien den giao thong
     (`tl_red`, `tl_green`, chu ky 15s DO / 15s XANH) de dieu khien DUNG truoc khung den khi DO
     va DI khi XANH. Bo qua hoan toan cac bien bao khac de tranh xung dot lai.
  3. Giu tuong thich nguoc `AckermannParkingSpec` & `DecideConflictArbitrator`.

Python 3.6 compatible.
"""

from __future__ import print_function

import io
import json
import math
import os

import numpy as np

from .sense import LidarGapNavigator

try:
    import cv2
except ImportError:
    cv2 = None


TL_CLASS_NAMES = ('tl_red', 'tl_green')

DEFAULT_DECIDE_TL_PARAMS = {
    'use_tl_camera': 1.0,
    'img_w': 320.0,
    'img_h': 240.0,
    'roi_min_x_frac': 0.10,       # Giu den trong tam nhin ke ca khi xe dang lach sang trai/phai
    'roi_max_x_frac': 0.98,
    'roi_max_y_frac': 0.62,       # Den treo tren khung sat luon nam o nua tren khung hinh
    'conf_red': 0.30,
    'conf_green': 0.45,
    'min_box_h_px': 7.0,          # Bo nhieu cham nho qua xa (> ~2.4m)
    'red_stop_cy_px': 44.0,       # Den do tien len sat mep tren (y <= 44px tren 320x240) -> DUNG TRUOC VACH!
    'red_stop_dist_m': 0.74,      # Dung truoc khung den ~0.74m (du xa de camera nhin ro den chuyen xanh & ham em o toc do cao!)
    'red_approach_dist_m': 2.30,  # Phat hien den do tu <= 2.30m -> giam toc bo em toi vach dung
    'v_red_approach': 0.14,       # Ga giam toc khi tien gan den do (giam quan tinh truot qua vach)
    'red_confirm_hits': 2.0,      # 2 khung lien tiep (hoac 1 khung conf >= 0.76) moi chot DEN DO
    'green_confirm_hits': 2.0,    # 2 khung lien tiep (hoac 1 khung conf >= 0.72) moi nha phanh di tiep
    'red_clear_s': 3.2,           # Giu phanh an toan qua khoang tat chuyen giao DO (15s) -> XANH (15s)
    'green_pass_grace_s': 2.2,    # Sau khi XANH -> di qua han duoi khung den khong bi khung cu nhay lai
    'color_verify': 1.0,          # Xac minh mau LED HSV tren anh camera that (chong bao nham tuong do)
    # Camera phat hien GOC CUT (vach chan kin ngang lan) co NGUONG KHOANG CACH de khong re som tren duong thang dai
    'use_cam_deadend': 1.0,
    'cam_deadend_min_dist_m': 0.45,
    'cam_deadend_max_dist_m': 2.25,
    'cam_deadend_confirm_hits': 2.0,
    'cam_deadend_min_cov': 0.70,
    'cam_horizon_y_px': 86.0,
    'cam_height_m': 0.14,
    'cam_fy_px': 165.0,
    # Che do Camera dan duong chinh (chay nhanh) + LiDAR chuyen trach ne vat can & la chan DWA
    'use_cam_primary': 1.0,
    'v_cam_fast': 0.52,
    'v_cam_corner': 0.28,
    'v_cam_avoid': 0.24,
    'lidar_avoid_trigger_m': 1.25,
    'lidar_avoid_hold_s': 0.38,
    # Camera phat hien & ne VAT CAN THAP hon mat phang LiDAR (< 15cm) + nho vung mu khi luon qua
    'use_cam_low_obs': 1.0,
    'cam_low_obs_max_dist_m': 2.25,
    'cam_low_obs_pad_m': 0.015,
    'cam_low_obs_ttl_s': 2.60,
}


def load_decide_config(config_path=None):
    """Nap cau hinh Bai 3 DECIDE tu `configs/decide_config.json` (fallback mac dinh neu thieu)."""
    if config_path is None:
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        config_path = os.path.join(root, 'configs', 'decide_config.json')
    cfg = {}
    if config_path and os.path.isfile(config_path):
        try:
            with io.open(config_path, 'r', encoding='utf-8') as fh:
                cfg = json.load(fh)
        except Exception:
            cfg = {}
    return cfg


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


def verify_tl_crop_hsv(frame_bgr, bbox, class_name):
    """Xac minh nhanh mau LED ben trong khung bbox den giao thong tren anh camera that (HSV).

    Tra ve True neu hop le (hoac khong co OpenCV/frame), False neu ro rang sai mau (vd tuong xam/den).
    """
    if cv2 is None or frame_bgr is None or not bbox or len(bbox) < 4:
        return True
    h_img, w_img = frame_bgr.shape[:2]
    x1 = max(0, int(round(float(bbox[0]))))
    y1 = max(0, int(round(float(bbox[1]))))
    x2 = min(w_img, int(round(float(bbox[2]))))
    y2 = min(h_img, int(round(float(bbox[3]))))
    if (x2 - x1) < 4 or (y2 - y1) < 4:
        return True
    crop = frame_bgr[y1:y2, x1:x2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]
    n_tot = float(max(1, crop.shape[0] * crop.shape[1]))

    red_m = ((h_ch <= 12) | (h_ch >= 165)) & (s_ch >= 65) & (v_ch >= 55)
    grn_m = (h_ch >= 35) & (h_ch <= 96) & (s_ch >= 55) & (v_ch >= 55)
    r_frac = float(np.sum(red_m)) / n_tot
    g_frac = float(np.sum(grn_m)) / n_tot

    if class_name == 'tl_red':
        return (r_frac >= 0.08) and (r_frac >= g_frac * 0.85)
    if class_name == 'tl_green':
        return (g_frac >= 0.08) and (g_frac >= r_frac * 0.85)
    return True


def detect_cam_deadend_from_frame(frame_bgr, params=None):
    """Phat hien GOC CUT (vach chan Formex trang kin ca 2 goc) tren anh camera that (<0.8ms CPU, 0 GPU).

    Ap dung NGHIEM NGAT nguong khoang cach `[cam_deadend_min_dist_m, cam_deadend_max_dist_m]` de:
      - Khong bao nham va khong doi huong som khi chay tren duong thang dai (tuong xa > nguong).
      - Khong nham vach ke crosswalk mong hoac hop vat can nho (chi phu mot phan lan duong).
    """
    p = dict(DEFAULT_DECIDE_TL_PARAMS)
    if params:
        for k, v in params.items():
            if k in p:
                p[k] = float(v)
    min_d = float(p['cam_deadend_min_dist_m'])
    max_d = float(p['cam_deadend_max_dist_m'])
    empty = {
        'detected': False,
        'in_range': False,
        'dist_m': None,
        'width_m': 0.0,
        'coverage': 0.0,
        'reason': 'DUONG MO',
        'wall_y_px': None,
        'cam_box_px': None,
        'threshold_m': round(max_d, 2),
    }
    if cv2 is None or frame_bgr is None or frame_bgr.size == 0 or float(p['use_cam_deadend']) < 0.5:
        return empty

    h_img, w_img = frame_bgr.shape[:2]
    sw, sh = 160, 120
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Do sang trung vi mat duong den ngay truoc mui xe (tu dong thich nghi anh sang phong)
    road_patch = v_ch[86:114, 48:112]
    road_v = float(np.median(road_patch)) if road_patch.size else 85.0
    white_th = min(195.0, max(135.0, road_v + 42.0))
    white_m = (v_ch >= white_th) & (s_ch <= 68)
    dark_road_m = (v_ch <= min(145.0, road_v + 34.0)) & (s_ch <= 90)

    # Quet tung cot trong vung lan giua [26%..74%] tim chan tuong Formex trang lien tuc dung tren mat duong den
    y_hor_s = int(max(24, min(68, round(float(p['cam_horizon_y_px']) * (float(sh) / float(max(1, h_img)))))))
    y_bases = []
    h_walls = []
    cols = list(range(42, 118, 2))
    for col in cols:
        col_w = white_m[:, col]
        col_d = dark_road_m[:, col]
        found_y = -1
        found_h = 0
        y = 106
        while y >= y_hor_s + 2:
            if col_w[y]:
                y_bot = y
                while y >= max(16, y_hor_s - 22) and col_w[y]:
                    y -= 1
                run_h = y_bot - y
                # Phai la vach tuong dung tren mat duong den (khong phai vach ngang crosswalk mong)
                below_sl = col_d[min(sh - 1, y_bot + 1):min(sh, y_bot + 12)]
                below_dark = float(np.mean(below_sl)) if below_sl.size >= 3 else 0.0
                if run_h >= 6 and below_dark >= 0.40:
                    found_y = y_bot
                    found_h = run_h
                    break
            else:
                y -= 1
        y_bases.append(found_y)
        h_walls.append(found_h)

    yb = np.asarray(y_bases, dtype=np.float32)
    hw_arr = np.asarray(h_walls, dtype=np.float32)
    valid = yb > 0
    cov = float(np.mean(valid))
    if cov < float(p['cam_deadend_min_cov']) or int(np.sum(valid)) < 12:
        empty['coverage'] = round(cov, 2)
        return empty

    sy_scale = float(h_img) / float(sh)
    yb_v = yb[valid] * sy_scale
    hw_v = hw_arr[valid] * sy_scale
    med_y = float(np.median(yb_v))
    std_y = float(np.std(yb_v))
    med_h = float(np.median(hw_v))
    # Tuong chan ngang phia truoc phai phang (std nho) va co do day tuong thuc te
    if std_y > 11.5 or med_h < 10.0:
        empty['coverage'] = round(cov, 2)
        empty['reason'] = 'KHONG PHAI TUONG PHANG'
        return empty

    # Kiem tra 2 mep goc trai/phai cua tuong phia truoc co kin khong (tranh goc chu L mo han 1 ben)
    side_ok = 0
    for c_rng in (range(22, 42, 4), range(118, 138, 4)):
        s_hits = 0
        for col in c_rng:
            y_chk0 = max(14, int(round((med_y - med_h) / sy_scale)))
            y_chk1 = min(sh - 2, int(round((med_y + 10.0) / sy_scale)))
            if y_chk1 > y_chk0 and float(np.mean(white_m[y_chk0:y_chk1, col])) >= 0.25:
                s_hits += 1
        if s_hits >= 2:
            side_ok += 1
    if side_ok < 2:
        empty['coverage'] = round(cov, 2)
        empty['reason'] = 'GOC MO 1 BEN (CHU L)'
        return empty

    # Uoc luong khoang cach tu chan tuong `med_y` theo hinh hoc pinhole mat phang san
    y_hor_full = float(p['cam_horizon_y_px']) * (float(h_img) / 240.0)
    fy_full = float(p['cam_fy_px']) * (float(h_img) / 240.0)
    cam_h = float(p['cam_height_m'])
    dy_px = med_y - y_hor_full
    if dy_px <= 1.5:
        dist_m = 6.0
    else:
        dist_m = float(np.clip((cam_h * fy_full) / dy_px, 0.20, 6.0))

    in_range = bool(min_d <= dist_m <= max_d)
    x1 = int(round(0.24 * w_img))
    x2 = int(round(0.76 * w_img))
    y1 = max(2, int(round(med_y - med_h)))
    y2 = min(h_img - 2, int(round(med_y)))
    return {
        'detected': True,
        'in_range': in_range,
        'dist_m': round(dist_m, 2),
        'width_m': 0.65,
        'coverage': round(cov, 2),
        'reason': (
            ('GOC CUT %.2fm <= %.2fm' % (dist_m, max_d)) if in_range
            else ('GOC CUT QUA XA (%.2fm > %.2fm)' % (dist_m, max_d))
        ),
        'wall_y_px': round(med_y, 1),
        'cam_box_px': [x1, y1, x2, y2],
        'threshold_m': round(max_d, 2),
    }


def detect_cam_low_obstacles_from_frame(frame_bgr, road_logits=None, ctrl=None, params=None):
    """Phat hien VAT CAN THAP hon LiDAR (< 15cm) nam tren mat duong den tu anh Camera that (< 1.5ms CPU).

    Ket hop 2 nguon tin hieu doc lap de khong bo sot vat can thap du mau sang/toi hay sac mau:
      1. Vat can co mau sac noi bat tren mat duong den (do/cam/vang khoi/xanh/tim) bang HSV,
         tu dong loai bo vach ke vang mong giua duong & vien do sat mep ngoai.
      2. Lo khuyet vat the ben trong mask mat duong `road_logits` (tu Model 1 `LaneRoadModel` neu co),
         bat duoc ca vat can thap mau xam/trang/den/carton nam tren lan duong!
    Chieu chan vat can (z=0) sang toa do cuc bo xe `(x_m, y_m, radius_m)` bang hinh hoc pinhole IMX219.
    """
    p = dict(DEFAULT_DECIDE_TL_PARAMS)
    if params:
        for k, v in params.items():
            if k in p:
                p[k] = float(v)
    if cv2 is None or frame_bgr is None or frame_bgr.size == 0 or float(p.get('use_cam_low_obs', 1.0)) < 0.5:
        return []

    h_img, w_img = frame_bgr.shape[:2]
    sw, sh = 160, 120
    small = cv2.resize(frame_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0]
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    # Xac dinh vung mat duong duoi chan troi (y_hor ~ 108.5px tren 320x240)
    y_hor_full = 108.5 * (float(h_img) / 240.0)
    fx_full = 132.0 * (float(w_img) / 320.0)
    fy_full = float(p.get('cam_fy_px', 165.0)) * (float(h_img) / 240.0)
    cam_h = float(p.get('cam_height_m', 0.14))
    max_d = float(p.get('cam_low_obs_max_dist_m', 2.25))
    pitch = math.radians(-4.0)
    cp, sp = math.cos(pitch), math.sin(pitch)

    y_top_s = int(max(44, min(sh - 12, round((y_hor_full + 4.0) * (float(sh) / float(max(1, h_img)))))))
    y_bot_s = sh - 3

    # Vung tim vat can: phan duoi mat duong, tranh mep ngoai cuc sat khung hinh
    b_ch = small[:, :, 0].astype(np.int16)
    g_ch = small[:, :, 1].astype(np.int16)
    r_ch = small[:, :, 2].astype(np.int16)
    rg = r_ch - g_ch
    gb = g_ch - b_ch

    # Vat can thap tren sa ban that la HOP CARTON NAU-CAM (H in [7..23], R > G > B: R-G >= 10, G-B >= 16)!
    # Dung dieu kien am-nong `R > G > B` loai 100% TOAN BO nguon bao nham tren moi camera IMX219:
    #   - Mat bat den bi am XANH DUONG / CYAN do can bang trang (H ~ 75..135, B > R) -> 0 pixel!
    #   - Vien DO bao ngoai sa ban (H >= 152 hoac G-B < 0) -> 0 pixel!
    #   - Vach VANG CHANH giua duong (H >= 23 & G-B >= 2*(R-G)) -> 0 pixel!
    #   - Tuong Formex TRANG / XAM & loang sang (S < 72 hoac |R-B| nho) -> 0 pixel!
    is_yellow_tape = (
        (h_ch >= 23) & (h_ch <= 44)
        & (s_ch >= 60) & (v_ch >= 100)
        & (gb >= 38) & (gb >= 1.9 * np.maximum(1, rg))
    )
    white_wall_or_border = ((s_ch <= 82) & (v_ch >= 105)).astype(np.uint8)
    k_border = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 11))
    near_white_border = cv2.dilate(white_wall_or_border, k_border, iterations=1) > 0
    is_red_border = ((h_ch <= 8) | (h_ch >= 150)) & (near_white_border | (gb <= 6))

    # Xay dung mask LONG DUONG (road_interior) tu Model 1 `road_logits` (dung dung `model_roi_y0` = 0.34!)
    road_interior = None
    road_box_zone = None
    rm_full = None
    if road_logits is not None and road_logits.size > 0:
        model_roi_y0 = float(getattr(ctrl, 'model_roi_y0', round(h_img * 0.34)))
        y0_s = int(round((model_roi_y0 / float(max(1, h_img))) * sh))
        if 0 <= y0_s < sh - 4:
            rm_full = np.zeros((sh, sw), dtype=np.uint8)
            r_bin = (road_logits > 0.0).astype(np.uint8)
            rm_roi = cv2.resize(r_bin, (sw, sh - y0_s), interpolation=cv2.INTER_NEAREST)
            rm_full[y0_s:, :] = rm_roi
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            road_filled = cv2.morphologyEx(rm_full, cv2.MORPH_CLOSE, k_close)
            cnts = cv2.findContours(road_filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
            if cnts:
                hull_mask = np.zeros_like(rm_full)
                largest = max(cnts, key=cv2.contourArea)
                if cv2.contourArea(largest) >= 260:
                    cv2.drawContours(hull_mask, [cv2.convexHull(largest)], -1, 1, cv2.FILLED)
                    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 5))
                    road_interior = cv2.erode(hull_mask, k_in, iterations=1)
                    k_up = np.zeros((11, 3), dtype=np.uint8)
                    k_up[:6, 1] = 1
                    road_box_zone = cv2.dilate(road_interior, k_up, iterations=1)

    cand_mask = np.zeros((sh, sw), dtype=np.uint8)
    # 1. Bat khoi vat can thap mau am-nong (hop carton nau/cam/go): H in [7..23], R > G > B!
    warm_box = (
        (h_ch >= 7) & (h_ch <= 23)
        & (s_ch >= 75) & (v_ch >= 38)
        & (rg >= 10) & (gb >= 16)
        & (~is_yellow_tape) & (~is_red_border)
    )
    if road_box_zone is not None and int(road_box_zone.sum()) >= 120:
        warm_box = warm_box & (road_box_zone > 0)
    cand_mask[y_top_s:y_bot_s, 10:sw - 10] = warm_box[y_top_s:y_bot_s, 10:sw - 10].astype(np.uint8)

    # 2. Lo khuyet ben trong `road_interior`: chi bo sung them pixel cung thuoc nhom mau am-nong (carton/cam trong bong toi)
    if road_interior is not None and rm_full is not None and int(road_interior.sum()) >= 120:
        holes = (road_interior > 0) & (rm_full == 0)
        hole_warm = (
            holes & (h_ch >= 7) & (h_ch <= 23)
            & (s_ch >= 65) & (v_ch >= 34)
            & (rg >= 8) & (gb >= 12)
            & (~is_yellow_tape) & (~is_red_border)
        )
        cand_mask[y_top_s:y_bot_s, 10:sw - 10] |= hole_warm[y_top_s:y_bot_s, 10:sw - 10].astype(np.uint8)

    # Lam sach nhieu hat nho (KHONG dilate manh de tranh phong to hat nhieu!)
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_OPEN, k3)
    cand_mask = cv2.morphologyEx(cand_mask, cv2.MORPH_CLOSE, k3)

    n_cc, lbl, stats, _cent = cv2.connectedComponentsWithStats(cand_mask, connectivity=8)
    if n_cc <= 1:
        return []

    sx_full = float(w_img) / float(sw)
    sy_full = float(h_img) / float(sh)

    def _unproject_ground(u_px, v_px):
        # Nghich dao cua _proj_3d voi wz = 0 (mat san):
        # z_rot / x_rot = (h/2 - v) / fy  va  z_rot = -cam_h*cp - xf*sp, x_rot = xf*cp - cam_h*sp
        tan_el = (0.5 * float(h_img) - float(v_px)) / max(1.0, fy_full)
        denom = sp + tan_el * cp
        if denom >= -1e-4:
            return None
        xf = cam_h * (tan_el * sp - cp) / denom
        if xf <= 0.14 or xf > 4.0:
            return None
        x_rot = xf * cp - cam_h * sp
        yl = ((0.5 * float(w_img) - float(u_px)) / max(1.0, fx_full)) * x_rot
        return xf + 0.10, yl  # +0.10m offset vi tri camera phia truoc tam xe

    dets = []
    for cid in range(1, n_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 26:
            continue
        x0s = int(stats[cid, cv2.CC_STAT_LEFT])
        y0s = int(stats[cid, cv2.CC_STAT_TOP])
        ws = int(stats[cid, cv2.CC_STAT_WIDTH])
        hs = int(stats[cid, cv2.CC_STAT_HEIGHT])
        # Bo vien ngoai qua rong hoac vach qua mong
        if ws >= int(sw * 0.78) or hs < 5 or ws < 6:
            continue
        fill_ratio = float(area) / float(max(1, ws * hs))
        if fill_ratio < 0.34:
            continue
        comp_m = (lbl == cid)
        med_h = float(np.median(h_ch[comp_m]))
        med_s = float(np.median(s_ch[comp_m]))
        med_rg = float(np.median(rg[comp_m]))
        med_gb = float(np.median(gb[comp_m]))
        # Chi giu khoi co mau am-nong that su (R > G > B, H 7..23, S >= 75) -> chong 100% bao nham bat den am xanh!
        if med_s < 75.0 or not (7.0 <= med_h <= 23.0) or med_rg < 9.0 or med_gb < 14.0:
            continue
        # Neu co road_interior: chan day (hoac mat duong ngay sat truoc chan) PHAI nam tren long duong!
        if road_interior is not None and int(road_interior.sum()) >= 120:
            y_base = min(sh - 1, y0s + hs - 1)
            base_sl = road_interior[max(0, y_base - 2):min(sh, y_base + 7), x0s:min(sw, x0s + ws)]
            if base_sl.size > 0 and float(np.mean(base_sl > 0)) < 0.22:
                continue

        u1 = float(x0s) * sx_full
        v1 = float(y0s) * sy_full
        u2 = float(x0s + ws) * sx_full
        v2 = float(y0s + hs) * sy_full
        uc = 0.5 * (u1 + u2)

        g_c = _unproject_ground(uc, v2)
        if g_c is None:
            continue
        xm, ym = g_c
        if not (0.20 <= xm <= max_d) or abs(ym) > 0.55:
            continue
        g_l = _unproject_ground(u1, v2)
        g_r = _unproject_ground(u2, v2)
        if g_l is not None and g_r is not None:
            w_m = abs(float(g_l[1]) - float(g_r[1]))
        else:
            w_m = max(0.08, (u2 - u1) * xm / max(1.0, fx_full))
        # Chi lay vat can thuc te (be rong 5cm..72cm — bat duoc ca 1 hop lan 2 hop carton ghep doi!)
        if not (0.05 <= w_m <= 0.72):
            continue
        conf = float(np.clip(0.68 + min(0.28, area / 240.0), 0.65, 0.96))
        # `_unproject_ground(uc, v2)` la MAT TRUOC (front edge) cua hop, KHONG phai tam!
        # Neu ghep 2 hop carton rong (>0.24m), tach thanh 2-3 khoi nho doc theo [y_right..y_left]
        # va lui tam ve sau +0.075m de khong bao gio tao hinh cau khong lo che mat khe ne ben canh
        # va khong loi ra truoc 25cm gay `DEAD_END_ESCAPE` gia!
        y_l_edge = float(g_l[1]) if g_l is not None else (ym + 0.5 * w_m)
        y_r_edge = float(g_r[1]) if g_r is not None else (ym - 0.5 * w_m)
        if y_l_edge < y_r_edge:
            y_l_edge, y_r_edge = y_r_edge, y_l_edge
        n_sub = 1 if w_m <= 0.24 else (2 if w_m <= 0.48 else 3)
        sub_w = w_m / float(n_sub)
        sub_rad = float(np.clip(0.5 * sub_w * 1.02, 0.055, 0.115))
        x_center = float(xm) + min(0.085, max(0.055, sub_rad))
        for k_s in range(n_sub):
            yk = y_r_edge + (k_s + 0.5) * sub_w
            u_s1 = u1 + (u2 - u1) * (float(k_s) / float(n_sub))
            u_s2 = u1 + (u2 - u1) * (float(k_s + 1) / float(n_sub))
            dets.append({
                'x_m': round(x_center, 3),
                'x_front_m': round(float(xm), 3),
                'y_m': round(float(yk), 3),
                'radius_m': round(sub_rad, 3),
                'w_m': round(sub_w, 3),
                'h_m': 0.06,
                'bbox': [round(u1, 1), round(v1, 1), round(u2, 1), round(v2, 1)],
                'sub_bbox': [round(u_s1, 1), round(v1, 1), round(u_s2, 1), round(v2, 1)],
                'label': 'cam_low_obs',
                'conf': round(conf, 3),
            })

    dets.sort(key=lambda d: d['x_m'])
    return dets[:8]


class CameraLowObstacleTracker(object):
    """Bo bam & nho vung mu cho VAT CAN THAP do Camera phat hien -> hop nhat tia ao vao LiDAR 180!

    Tai sao can bo nho vung mu?
      - Camera phia truoc khong nhin thay vat can thap khi no tien gan < 22cm hoac nam ben hong banh xe.
      - Khi luu toa do vat can thap theo `est_pose` (tu Scan-Match / Odom) trong ~2.8s, xe VAN thay
        chinh xac vong tron vat can thap o ben hong cho den khi banh sau vuot qua an toan 100%!
      - Chieu vat can thap vao mang tia `ranges_180` -> dung chung 100% bo luon khe Descartes,
        pha doi xung som, va Ackermann DWA chong va cham!
    """

    def __init__(self, params=None):
        self.params = dict(DEFAULT_DECIDE_TL_PARAMS)
        if params:
            self.update_params(params)
        self.reset()

    def update_params(self, updates):
        if not updates:
            return
        for k, v in updates.items():
            if k in self.params:
                self.params[k] = float(v)

    def reset(self):
        self.tracks = []  # list of dict: {id, wx, wy, r, last_t, hits, conf}
        self._next_id = 1
        self.last_veh_obs = []
        self.last_injected_rays = 0
        self.total_detections = 0

    def update_and_fuse(self, cam_low_obs, ranges_180, valid_180, est_pose, sim_t, max_range_m=4.0):
        """Cap nhat danh sach vat can thap tu Camera va chieu tia ao vao `(ranges_180, valid_180)`."""
        r_out = np.asarray(ranges_180, dtype=np.float32).copy()
        v_out = np.asarray(valid_180, dtype=np.uint8).copy()
        self.last_veh_obs = []
        self.last_injected_rays = 0

        if float(self.params.get('use_cam_low_obs', 1.0)) < 0.5:
            self.tracks = []
            return r_out, v_out, []

        cx, cy, cyaw = float(est_pose[0]), float(est_pose[1]), float(est_pose[2])
        c_y, s_y = math.cos(cyaw), math.sin(cyaw)
        pad_m = float(self.params.get('cam_low_obs_pad_m', 0.030))
        ttl_s = float(self.params.get('cam_low_obs_ttl_s', 2.80))
        max_d = float(self.params.get('cam_low_obs_max_dist_m', 2.25))

        # 1. Dong bo cac phat hien moi cua Camera vao bo nho theo toa do `est_pose`
        #    (khong gop 2 sub-box cung 1 frame vao chung 1 track -> giu tron be rong 2 hop carton ghep doi!)
        matched_ids = set()
        for d in (cam_low_obs or []):
            xm = float(d.get('x_m', 0.0))
            ym = float(d.get('y_m', 0.0))
            if not (0.14 <= xm <= max_d + 0.25) or abs(ym) > 0.75:
                continue
            rm = max(0.05, float(d.get('radius_m', 0.09)))
            conf = float(d.get('conf', 0.85))
            wx = cx + xm * c_y - ym * s_y
            wy = cy + xm * s_y + ym * c_y

            best_tr = None
            best_dist = 0.26
            use_1to1 = bool(d.get('sub_bbox'))
            for tr in self.tracks:
                if use_1to1 and tr['id'] in matched_ids:
                    continue
                dd = math.hypot(wx - tr['wx'], wy - tr['wy'])
                if dd < best_dist:
                    best_dist = dd
                    best_tr = tr
            if best_tr is not None:
                matched_ids.add(best_tr['id'])
                best_tr['wx'] = 0.55 * wx + 0.45 * best_tr['wx']
                best_tr['wy'] = 0.55 * wy + 0.45 * best_tr['wy']
                best_tr['r'] = max(best_tr['r'] * 0.90, 0.60 * rm + 0.40 * best_tr['r'])
                best_tr['last_t'] = float(sim_t)
                best_tr['hits'] += 1
                best_tr['conf'] = max(best_tr['conf'], conf)
            else:
                tid = self._next_id
                matched_ids.add(tid)
                self.tracks.append({
                    'id': tid,
                    'wx': wx, 'wy': wy, 'r': rm,
                    'last_t': float(sim_t),
                    'hits': 1,
                    'conf': conf,
                })
                self._next_id += 1
                self.total_detections += 1

        # 2. Loc track het han hoac da vuot xa phia sau duoi xe
        kept = []
        active_veh = []
        for tr in self.tracks:
            age = float(sim_t) - float(tr['last_t'])
            if age > ttl_s:
                continue
            dx = tr['wx'] - cx
            dy = tr['wy'] - cy
            lx = dx * c_y + dy * s_y
            ly = -dx * s_y + dy * c_y
            if lx < -0.42 or math.hypot(lx, ly) > 3.20:
                continue
            kept.append(tr)
            # Xac nhan ngay neu o gan <= 1.65m va conf >= 0.65 (phan xa nhanh o toc do cao!) hoac >= 2 hits
            confirmed = (tr['hits'] >= 2) or (lx <= 1.65 and tr['conf'] >= 0.65)
            if confirmed and -0.22 <= lx <= 2.45 and abs(ly) <= 1.25:
                active_veh.append({
                    'id': tr['id'],
                    'lx': round(lx, 3),
                    'ly': round(ly, 3),
                    'r': round(tr['r'] + pad_m, 3),
                    'raw_r': round(tr['r'], 3),
                    'age_s': round(age, 2),
                })
        self.tracks = kept[-24:]
        self.last_veh_obs = active_veh

        if not active_veh:
            return r_out, v_out, active_veh

        # 3. Giao diem tia - hinh tron vector hoa cho toan bo 180 tia LiDAR!
        n = int(r_out.size)
        ang_rad = np.radians(np.linspace(-180.0, 180.0, n, endpoint=False, dtype=np.float32))
        ux = np.cos(ang_rad)
        uy = np.sin(ang_rad)
        injected_mask = np.zeros(n, dtype=bool)
        rmax = float(max_range_m)

        for o in active_veh:
            ocx = float(o['lx'])
            ocy = float(o['ly'])
            rad = float(o['r'])
            proj = ocx * ux + ocy * uy
            oc2 = ocx * ocx + ocy * ocy
            disc = proj * proj - (oc2 - rad * rad)
            ok = (disc >= 0.0) & (proj > 0.0)
            if not np.any(ok):
                continue
            t_hit = proj - np.sqrt(np.maximum(disc, 0.0))
            valid_hit = ok & (t_hit > 0.08) & (t_hit < rmax)
            if not np.any(valid_hit):
                continue
            cur_eff = np.where(v_out > 0, r_out, rmax + 1.0)
            closer = valid_hit & (t_hit < cur_eff)
            if np.any(closer):
                r_out = np.where(closer, t_hit, r_out).astype(np.float32)
                v_out = np.where(closer, np.uint8(1), v_out)
                injected_mask |= closer

        self.last_injected_rays = int(np.sum(injected_mask))
        return r_out, v_out, active_veh


# Precomputed ego-BEV grid cho Camera quang hoc (54 x 49 o, tam nhin 2.70m cho chay toc do toi da 1.00!)
_CAM_BEV_RES = 0.05
_CAM_BEV_X0 = 0.05
_CAM_BEV_Y0 = -1.20
_CAM_BEV_NX = 54
_CAM_BEV_NY = 49
_CAM_BEV_FOV_RAD = math.radians(72.0)
_CAM_BEV_LUT = {}


def _get_cam_bev_lut(n_rays):
    lut = _CAM_BEV_LUT.get(n_rays)
    if lut is not None:
        return lut
    xs = _CAM_BEV_X0 + np.arange(_CAM_BEV_NX, dtype=np.float32) * _CAM_BEV_RES
    ys = _CAM_BEV_Y0 + np.arange(_CAM_BEV_NY, dtype=np.float32) * _CAM_BEV_RES
    gx, gy = np.meshgrid(xs, ys, indexing='ij')  # (NX, NY)
    # Camera dat tai (0.10, 0) truoc tam xe
    rx = gx - 0.10
    ry = gy
    rr = np.hypot(rx, ry).astype(np.float32)
    ang = np.arctan2(ry, np.maximum(1e-4, rx)).astype(np.float32)
    in_fov = (rx > 0.02) & (np.abs(ang) <= _CAM_BEV_FOV_RAD)
    bin_idx = np.clip(
        np.rint((ang + _CAM_BEV_FOV_RAD) / (2.0 * _CAM_BEV_FOV_RAD) * float(n_rays - 1)).astype(np.int32),
        0, n_rays - 1,
    )
    lut = (rr, bin_idx, in_fov)
    _CAM_BEV_LUT[n_rays] = lut
    return lut


def compute_optical_bev_drive(wall_dists, wall_angles_rad, virtual_walls_veh=None, junction_bias=0.0, speed_hint=0.52):
    """Tinh lenh lai Pure Pursuit tu vung mat duong BEV cua Camera quang hoc (khong bi rụng tia Formex).

    Tra ve dict `cam_drive` dong nhat voi `extract_cam_drive_from_lane_ctrl` tren Jetson Nano.
    """
    if wall_dists is None or len(wall_dists) < 11:
        return {'valid': False, 'steer': 0.0, 'target_deg': 0.0, 'road_depth_m': 0.0, 'curvature_deg': 0.0}
    d = np.asarray(wall_dists, dtype=np.float32).copy()
    ang = np.asarray(wall_angles_rad, dtype=np.float32)
    n = int(d.size)

    # Chieu cac Tuong Ao (từ Camera goc cut / Anchor) len tia Camera de tam duong BEV tu uon vao nhanh mo!
    if virtual_walls_veh:
        ux = np.cos(ang)
        uy = np.sin(ang)
        for lx0, ly0, lx1, ly1 in virtual_walls_veh:
            # Doi ve goc camera (0.10, 0)
            ax = float(lx0) - 0.10
            ay = float(ly0)
            sx = float(lx1 - lx0)
            sy = float(ly1 - ly0)
            denom = ux * sy - uy * sx
            ok = np.abs(denom) > 1e-6
            safe = np.where(ok, denom, 1.0)
            t = (ax * sy - ay * sx) / safe
            u = (ax * uy - ay * ux) / safe
            hit = ok & (t > 0.08) & (t < d) & (u >= 0.0) & (u <= 1.0)
            d = np.where(hit, t, d)

    rr, bin_idx, in_fov = _get_cam_bev_lut(n)
    road_mask = (in_fov & (rr < (d[bin_idx] - 0.04))).astype(np.uint8)
    if int(np.sum(road_mask)) < 25:
        return {'valid': False, 'steer': 0.0, 'target_deg': 0.0, 'road_depth_m': 0.0, 'curvature_deg': 0.0}

    if cv2 is not None:
        dist_m = cv2.distanceTransform(road_mask, cv2.DIST_L2, 3) * _CAM_BEV_RES
    else:
        # Fallback don gian neu khong co cv2
        dist_m = road_mask.astype(np.float32) * 0.25

    def _sample_dist(px_v, py_v):
        ix = int(round((px_v - _CAM_BEV_X0) / _CAM_BEV_RES))
        iy = int(round((py_v - _CAM_BEV_Y0) / _CAM_BEV_RES))
        if 0 <= ix < _CAM_BEV_NX and 0 <= iy < _CAM_BEV_NY:
            return float(dist_m[ix, iy])
        return 0.0

    # Ridge-walker bam song trung tam cua dist_m tu mui xe (0.18, 0.0) ra xa toi 2.0m!
    px, py = 0.18, 0.0
    if _sample_dist(px, py) < 0.08:
        # Tim diem an toan gan mui xe nhat o cot x=0.20..0.35
        best_s, best_p = 0.0, (0.20, 0.0)
        for ix_s in (3, 4, 5, 6):
            row = dist_m[ix_s]
            iy_b = int(np.argmax(row))
            if float(row[iy_b]) > best_s:
                best_s = float(row[iy_b])
                best_p = (_CAM_BEV_X0 + ix_s * _CAM_BEV_RES, _CAM_BEV_Y0 + iy_b * _CAM_BEV_RES)
        if best_s < 0.09:
            return {'valid': False, 'steer': 0.0, 'target_deg': 0.0, 'road_depth_m': 0.0, 'curvature_deg': 0.0}
        px, py = best_p

    theta = 0.0
    ds = 0.08
    cand_dth = [math.radians(a) for a in (-68, -50, -35, -22, -12, -5, 0, 5, 12, 22, 35, 50, 68)]
    path = [(px, py)]
    widths = [_sample_dist(px, py)]
    jb = float(junction_bias)

    for _step in range(32):
        best_sc = -1e9
        best_nx, best_ny, best_th, best_d1 = None, None, theta, 0.0
        for dth in cand_dth:
            th_c = theta + dth
            if abs(th_c) > math.radians(108.0):
                continue
            ct, st = math.cos(th_c), math.sin(th_c)
            nx = px + ds * ct
            ny = py + ds * st
            d1 = _sample_dist(nx, ny)
            if d1 < 0.11:
                continue
            d2 = _sample_dist(px + 2.0 * ds * ct, py + 2.0 * ds * st)
            d3 = _sample_dist(px + 3.2 * ds * ct, py + 3.2 * ds * st)
            sc = (
                min(d1, 0.34)
                + 0.80 * min(d2, 0.34)
                + 0.45 * min(d3, 0.34)
                - 0.045 * abs(dth)
                - 0.018 * abs(th_c)
                + 0.055 * jb * math.sin(th_c)
            )
            if sc > best_sc:
                best_sc = sc
                best_nx, best_ny, best_th, best_d1 = nx, ny, th_c, d1
        if best_nx is None:
            break
        px, py = best_nx, best_ny
        theta = 0.68 * best_th + 0.32 * theta
        path.append((px, py))
        widths.append(best_d1)

    if len(path) < 4:
        return {'valid': False, 'steer': 0.0, 'target_deg': 0.0, 'road_depth_m': 0.0, 'curvature_deg': 0.0}

    road_depth_m = float(len(path) - 1) * ds
    near_i = min(len(path) - 1, 3)
    far_i = min(len(path) - 1, 13)
    near_ang = math.degrees(math.atan2(path[near_i][1] - path[0][1], max(0.05, path[near_i][0] - path[0][0])))
    far_ang = math.degrees(math.atan2(path[far_i][1] - path[near_i][1], max(0.05, path[far_i][0] - path[near_i][0])))
    curvature_deg = abs(far_ang - near_ang)
    # Kiem tra xem phia truoc co goc cua gap o cuoi duong nhin khong
    end_ang = math.degrees(math.atan2(path[-1][1] - path[0][1], max(0.05, path[-1][0] - path[0][0])))
    curvature_deg = max(curvature_deg, abs(end_ang))
    med_half_w = float(np.median(widths[:min(len(widths), 7)]))
    narrow_alley = bool(med_half_w < 0.245)

    # Pure Pursuit lookahead dong: xa hon khi chay ga lon (0.78..0.98m -> chong lac duoi o 100% ga!), gan hon khi cua
    if curvature_deg >= 24.0 or narrow_alley or road_depth_m < 1.05:
        la_m = 0.50 if narrow_alley else 0.58
    else:
        la_m = min(1.00, 0.78 + max(0.0, (float(speed_hint) - 0.52) * 0.42))
    la_idx = min(len(path) - 1, max(2, int(round(la_m / ds))))
    lx, ly = path[la_idx]
    ld2 = max(0.06, lx * lx + ly * ly)
    wheelbase = 0.165
    max_delta = math.radians(35.0)
    delta = math.atan2(2.0 * wheelbase * ly, ld2)
    cam_steer = float(np.clip(-delta / max_delta, -0.92, 0.92))
    tgt_deg = math.degrees(math.atan2(ly, max(0.05, lx)))

    return {
        'valid': True,
        'steer': round(cam_steer, 3),
        'target_deg': round(tgt_deg, 1),
        'road_depth_m': round(road_depth_m, 2),
        'curvature_deg': round(curvature_deg, 1),
        'narrow_alley': narrow_alley,
        'lookahead_local': [round(lx, 3), round(ly, 3)],
        'path_local': [[round(p[0], 3), round(p[1], 3)] for p in path[::2]],
    }


def extract_cam_drive_from_lane_ctrl(ctrl, road_logits, bgr=None, junction_bias=0.0):
    """Trich xuat `cam_drive` Pure Pursuit truc tiep tu Model 1 `LaneRoadModel` + `SmartCityController` tren Jetson."""
    if ctrl is None or road_logits is None:
        return {'valid': False, 'steer': 0.0, 'target_deg': 0.0, 'road_depth_m': 0.0, 'curvature_deg': 0.0}
    try:
        road_bin = (road_logits > 0.0).astype(np.uint8)
        road_bev = cv2.warpPerspective(
            road_bin, ctrl.M_seg_bev, (ctrl._bev_w, ctrl._bev_h), flags=cv2.INTER_NEAREST
        )
        ego = ctrl._extract_ego_road(road_bev)
        if ego is None:
            return {'valid': False, 'steer': 0.0, 'target_deg': 0.0, 'road_depth_m': 0.0, 'curvature_deg': 0.0}
        openings = ctrl._measure_bev_openings(ego)
        pts, _ = ctrl._trace_lane_path(ego, half_lane_px=float(ctrl.params.get('half_lane_px', 76.0)))
        if not pts or len(pts) < 3:
            return {'valid': False, 'steer': 0.0, 'target_deg': 0.0, 'road_depth_m': 0.0, 'curvature_deg': 0.0}
        la_px = float(ctrl.params.get('pp_lookahead_px', 74.0))
        car_y = 240.0 + float(ctrl.params.get('cam_near_offset', 18.0))
        tgt = pts[-1]
        for px_b, py_b in pts:
            if (car_y - py_b) >= la_px:
                tgt = (px_b, py_b)
                break
        dx_px = (tgt[0] - 160.0) * float(ctrl.params.get('scale_x', 0.66))
        dy_px = max(18.0, (car_y - tgt[1]) * float(ctrl.params.get('scale_y', 0.90)))
        car_len = float(ctrl.params.get('car_length_px', 74.0))
        max_w = math.radians(float(ctrl.params.get('wheel_deg_at_limit', 38.0)))
        delta = math.atan2(2.0 * car_len * dx_px, dx_px * dx_px + dy_px * dy_px)
        gain = float(ctrl.params.get('pp_gain', 1.35))
        slim = float(ctrl.params.get('servo_limit', 0.90))
        cam_steer = float(np.clip((delta / max_w) * gain, -slim, slim))
        # Uu tien nga re theo thanh truot `junction_bias` (+1 = TRAI -> steer < 0; -1 = PHAI -> steer > 0)
        jb = float(junction_bias)
        if abs(jb) > 0.05:
            want_open = float(openings.get('left', 0.0)) if jb > 0.0 else float(openings.get('right', 0.0))
            if want_open >= 0.28:
                fwd_o = float(openings.get('fwd', 0.0))
                strength = 0.42 if fwd_o < 0.35 else 0.24
                cam_steer = float(np.clip(cam_steer - jb * strength * min(1.0, want_open / 0.45), -slim, slim))
        # Quy doi fwd_depth (0..240px BEV) sang met (~2.4m max) & do cong
        depth_m = float(np.clip(float(openings.get('fwd_depth', 0.0)) / 95.0, 0.25, 2.50))
        top_dx = (pts[-1][0] - 160.0) * float(ctrl.params.get('scale_x', 0.66))
        top_dy = max(20.0, (car_y - pts[-1][1]) * float(ctrl.params.get('scale_y', 0.90)))
        curv_deg = abs(math.degrees(math.atan2(top_dx, top_dy)))
        tgt_deg = -math.degrees(math.atan2(dx_px, dy_px))
        return {
            'valid': True,
            'steer': round(cam_steer, 3),
            'target_deg': round(tgt_deg, 1),
            'road_depth_m': round(depth_m, 2),
            'curvature_deg': round(curv_deg, 1),
            'narrow_alley': False,
            'bev_ego': ego,
            'bev_pts': pts,
            'bev_target': tgt,
        }
    except Exception:
        return {'valid': False, 'steer': 0.0, 'target_deg': 0.0, 'road_depth_m': 0.0, 'curvature_deg': 0.0}


class DecideTrafficLightGate(object):
    """Cong dieu khien DUNG / DI tu Camera (CHI dung nhan dien den xanh/do 15s/15s cho Bai 3 DECIDE).

    Trang thai FSM:
      - `GO`: khong co den do chan -> LiDAR chay binh thuong.
      - `APPROACH_RED`: thay den do phia truoc -> giam toc bo em (`v_red_approach`),
        LiDAR VAN dieu khien lai & luon vat can binh thuong!
      - `WAIT_RED`: da toi vach dung truoc khung den -> DUNG HAN (throttle=0, steer=0) cho den khi XANH!
    """

    def __init__(self, params=None):
        self.params = dict(DEFAULT_DECIDE_TL_PARAMS)
        if params:
            for k, v in params.items():
                if k in self.params:
                    self.params[k] = float(v)
        self.reset()

    def update_params(self, updates):
        if not updates:
            return
        for k, v in updates.items():
            if k in self.params:
                self.params[k] = float(v)

    def reset(self):
        self.state = 'GO'
        self.light_color = 'none'
        self.last_det = None
        self.last_dist_m = None
        self.stop_count = 0
        self._red_hits = 0
        self._green_hits = 0
        self._wait_missing_t = 0.0
        self._approach_missing_t = 0.0
        self._approach_last_cy = 999.0
        self._approach_last_dist = 99.0
        self._pass_grace_s = 0.0
        self.event_log = []

    def _log(self, sim_t, msg):
        self.event_log.append({'t': round(float(sim_t), 2), 'msg': str(msg)})
        if len(self.event_log) > 40:
            self.event_log = self.event_log[-40:]

    def filter_dets(self, raw_dets, frame_bgr=None):
        """Loc CHI lay cac khung den giao thong (`tl_red`, `tl_green`) hop le o phia truoc."""
        if not raw_dets:
            return []
        img_w = float(frame_bgr.shape[1]) if frame_bgr is not None else float(self.params['img_w'])
        img_h = float(frame_bgr.shape[0]) if frame_bgr is not None else float(self.params['img_h'])
        min_x = float(self.params['roi_min_x_frac']) * img_w
        max_x = float(self.params['roi_max_x_frac']) * img_w
        max_y = float(self.params['roi_max_y_frac']) * img_h
        min_h = float(self.params['min_box_h_px'])
        use_hsv = float(self.params.get('color_verify', 1.0)) >= 0.5 and (frame_bgr is not None)
        max_app = float(self.params.get('red_approach_dist_m', 2.15))

        kept = []
        for d in raw_dets:
            cname = str(d.get('class_name', ''))
            if cname not in TL_CLASS_NAMES:
                continue
            conf = float(d.get('conf', 1.0))
            if cname == 'tl_red' and conf < float(self.params['conf_red']):
                continue
            if cname == 'tl_green' and conf < float(self.params['conf_green']):
                continue
            cx = float(d.get('cx', img_w * 0.75))
            cy = float(d.get('cy', 24.0))
            bh = float(d.get('h', 18.0))
            dist_m = d.get('dist_m', None)
            if not (min_x <= cx <= max_x and cy <= max_y):
                continue
            if bh < min_h and (dist_m is None or float(dist_m) > max_app):
                continue
            if dist_m is not None and float(dist_m) > (max_app + 0.35):
                continue
            if use_hsv and not verify_tl_crop_hsv(frame_bgr, d.get('bbox'), cname):
                continue
            kept.append(d)
        return kept

    def _is_at_stop_line(self, det):
        """Kiem tra den da tien toi nguong dung truoc khung den chua (vua khop cy camera that & dist sim)."""
        stop_cy = float(self.params['red_stop_cy_px'])
        stop_d = float(self.params['red_stop_dist_m'])
        cy = float(det.get('cy', stop_cy))
        dist_m = det.get('dist_m', None)
        if dist_m is not None:
            return (float(dist_m) <= stop_d) or (cy <= stop_cy and float(dist_m) <= stop_d + 0.35)
        return cy <= stop_cy

    def _pack(self, sim_t, stop=False, speed_cap=None, mode=None):
        return {
            'state': self.state,
            'mode': mode or self.state,
            'stop': bool(stop),
            'speed_cap': speed_cap,
            'light_color': self.light_color,
            'stop_count': int(self.stop_count),
            'dist_m': round(float(self.last_dist_m), 2) if self.last_dist_m is not None else None,
            'det': self.last_det,
            'pass_grace_s': round(float(self._pass_grace_s), 2),
        }

    def update(self, raw_dets, dt, sim_t, frame_bgr=None):
        dt = max(1e-3, min(0.25, float(dt)))
        if float(self.params.get('use_tl_camera', 1.0)) < 0.5:
            self.state = 'GO'
            self.light_color = 'off'
            self.last_det = None
            self.last_dist_m = None
            return self._pack(sim_t, stop=False, speed_cap=None, mode='GO')

        if self._pass_grace_s > 0.0:
            self._pass_grace_s = max(0.0, self._pass_grace_s - dt)

        dets = self.filter_dets(raw_dets, frame_bgr=frame_bgr)
        reds = [d for d in dets if d['class_name'] == 'tl_red']
        greens = [d for d in dets if d['class_name'] == 'tl_green']

        def _pick_nearest(lst):
            if not lst:
                return None
            return min(lst, key=lambda d: (
                float(d['dist_m']) if d.get('dist_m') is not None else float(d.get('cy', 999.0)),
                -float(d.get('h', 0.0)),
            ))

        r_best = _pick_nearest(reds)
        g_best = _pick_nearest(greens)

        self._red_hits = (self._red_hits + 1) if r_best is not None else 0
        self._green_hits = (self._green_hits + 1) if g_best is not None else 0

        need_r = max(1, int(round(float(self.params['red_confirm_hits']))))
        need_g = max(1, int(round(float(self.params['green_confirm_hits']))))
        v_app = float(self.params['v_red_approach'])
        stop_cy = float(self.params['red_stop_cy_px'])
        stop_d = float(self.params['red_stop_dist_m'])

        red_confirmed = (r_best is not None) and (
            self._red_hits >= need_r or float(r_best.get('conf', 0.0)) >= 0.76
        )
        green_confirmed = (g_best is not None) and (
            self._green_hits >= need_g or float(g_best.get('conf', 0.0)) >= 0.72
        )

        # Cap nhat hien thi den gan nhat (CHI DO / XANH)
        if r_best is not None:
            self.light_color = 'red'
            self.last_det = r_best
            self.last_dist_m = r_best.get('dist_m', None)
        elif g_best is not None:
            self.light_color = 'green'
            self.last_det = g_best
            self.last_dist_m = g_best.get('dist_m', None)
        else:
            self.light_color = 'none'
            self.last_det = None
            self.last_dist_m = None

        # 1. Dang DUNG CHO DEN DO (`WAIT_RED` - cho du chu ky 15s den khi chuyen XANH!)
        if self.state == 'WAIT_RED':
            if green_confirmed and not red_confirmed:
                self.state = 'GO'
                self._wait_missing_t = 0.0
                self._pass_grace_s = float(self.params['green_pass_grace_s'])
                self._log(sim_t, 'CAM: DEN XANH -> TIEP TUC CHAY QUA KHUNG DEN!')
                return self._pack(sim_t, stop=False, speed_cap=None, mode='GO')
            if r_best is not None:
                self._wait_missing_t = 0.0
            else:
                self._wait_missing_t += dt
                if self._wait_missing_t >= float(self.params['red_clear_s']):
                    self.state = 'GO'
                    self._wait_missing_t = 0.0
                    self._pass_grace_s = 1.2
                    self._log(sim_t, 'CAM: Het tin hieu den do (%.1fs) -> tiep tuc chay' % float(self.params['red_clear_s']))
                    return self._pack(sim_t, stop=False, speed_cap=None, mode='GO')
            return self._pack(sim_t, stop=True, speed_cap=0.0, mode='WAIT_RED')

        # 2. Dang TIEN CHAM TOI VACH DEN DO (`APPROACH_RED`)
        if self.state == 'APPROACH_RED':
            if green_confirmed and not red_confirmed:
                self.state = 'GO'
                self._approach_missing_t = 0.0
                self._approach_last_cy = 999.0
                self._approach_last_dist = 99.0
                self._pass_grace_s = float(self.params['green_pass_grace_s'])
                self._log(sim_t, 'CAM: Den chuyen XANH khi dang giam toc -> DI TIEP!')
                return self._pack(sim_t, stop=False, speed_cap=None, mode='GO')
            if r_best is not None:
                self._approach_missing_t = 0.0
                self._approach_last_cy = float(r_best.get('cy', stop_cy))
                if r_best.get('dist_m') is not None:
                    self._approach_last_dist = float(r_best['dist_m'])
                if self._is_at_stop_line(r_best):
                    self.state = 'WAIT_RED'
                    self._wait_missing_t = 0.0
                    self.stop_count += 1
                    self._log(sim_t, 'CAM: TOI VACH DEN DO (y=%.0fpx%s) -> DUNG HAN!' % (
                        self._approach_last_cy,
                        (', d=%.2fm' % float(r_best['dist_m'])) if r_best.get('dist_m') is not None else '',
                    ))
                    return self._pack(sim_t, stop=True, speed_cap=0.0, mode='WAIT_RED')
                return self._pack(sim_t, stop=False, speed_cap=v_app, mode='APPROACH_RED')

            self._approach_missing_t += dt
            # Neu den do dang rat gan vach ma khuat mep tren/tat chuyen giao -> DUNG AN TOAN NGAY!
            was_close = (self._approach_last_cy <= stop_cy + 16.0) or (self._approach_last_dist <= stop_d + 0.25)
            if was_close and self._approach_missing_t >= 0.15:
                self.state = 'WAIT_RED'
                self._wait_missing_t = 0.0
                self.stop_count += 1
                self._log(sim_t, 'CAM: Den do sat vach khuat mep -> DUNG CHO DEN XANH!')
                return self._pack(sim_t, stop=True, speed_cap=0.0, mode='WAIT_RED')
            if self._approach_missing_t >= 0.55:
                self.state = 'GO'
                self._approach_missing_t = 0.0
                self._approach_last_cy = 999.0
                self._approach_last_dist = 99.0
                return self._pack(sim_t, stop=False, speed_cap=None, mode='GO')
            return self._pack(sim_t, stop=False, speed_cap=v_app, mode='APPROACH_RED')

        # 3. Dang CHAY BINH THUONG (`GO`): kiem tra den do phia truoc (tru pha vua vuot xanh)
        if self._pass_grace_s <= 0.0 and red_confirmed:
            self._approach_last_cy = float(r_best.get('cy', stop_cy))
            self._approach_last_dist = float(r_best['dist_m']) if r_best.get('dist_m') is not None else 99.0
            if self._is_at_stop_line(r_best):
                self.state = 'WAIT_RED'
                self._wait_missing_t = 0.0
                self.stop_count += 1
                self._log(sim_t, 'CAM: PHAT HIEN DEN DO TAI VACH -> DUNG HAN!')
                return self._pack(sim_t, stop=True, speed_cap=0.0, mode='WAIT_RED')
            self.state = 'APPROACH_RED'
            self._approach_missing_t = 0.0
            self._log(sim_t, 'CAM: Thay DEN DO phia truoc%s -> giam toc tien toi vach dung' % (
                (' (%.2fm)' % float(r_best['dist_m'])) if r_best.get('dist_m') is not None else ''
            ))
            return self._pack(sim_t, stop=False, speed_cap=v_app, mode='APPROACH_RED')

        return self._pack(sim_t, stop=False, speed_cap=None, mode='GO')


class DecideCamPrimaryArbitrator(object):
    """Bo trong tai hop nhat: CAMERA DAN DUONG CHINH (chay nhanh) + LIDAR NE VAT CAN & LA CHAN AN TOAN.

    Thu tu uu tien ro rang, khong giang co lai:
      1. DEN DO (Camera `WAIT_RED`) -> DUNG HAN!
      2. Cuu ho LiDAR (`REVERSE_RECOVERY`, `ANCHOR_BACKTRACK`, `BRANCH_TURN`, `POST_REV_COMMIT`) -> LiDAR toan quyen!
      3. Phat hien vat can hop/tru trong hanh lang LiDAR (<= `lidar_avoid_trigger_m`) -> `LIDAR_AVOID` luon T/P!
      4. Duong sach vat can & Camera co BEV hop le -> `CAM_FAST` (ga cao `v_cam_fast`) / `CAM_CORNER` + DWA bao ve!
      5. Mat anh Camera / tat che do Camera chinh -> tu dong fallback sang LiDAR thuan!
    """

    RESCUE_MODES = (
        'REVERSE_RECOVERY', 'DEAD_END_ESCAPE', 'ANCHOR_BACKTRACK',
        'CHECKPOINT_STOP', 'CHECKPOINT_BLOCKED', 'BRANCH_TURN',
        'POST_REV_COMMIT', 'LOOP_DONE', 'ONNX_POLICY',
    )

    def __init__(self, params=None):
        self.params = dict(DEFAULT_DECIDE_TL_PARAMS)
        if params:
            self.update_params(params)
        self.reset()

    def update_params(self, updates):
        if not updates:
            return
        for k, v in updates.items():
            if k in self.params:
                self.params[k] = float(v)

    def reset(self):
        self._avoid_hold_s = 0.0
        self._prev_steer = 0.0
        self._prev_thr = 0.0
        self.owner = 'LIDAR_PRIMARY'
        self.cam_fast_steps = 0
        self.lidar_avoid_steps = 0
        self.last_cam_drive = None

    @staticmethod
    def _virtual_walls_to_veh(lidar_nav):
        if not getattr(lidar_nav, 'virtual_walls', None):
            return None
        cx, cy, cyaw = lidar_nav.est_pose
        c_y, s_y = math.cos(cyaw), math.sin(cyaw)
        out = []
        for wx0, wy0, wx1, wy1 in lidar_nav.virtual_walls:
            dx0, dy0 = wx0 - cx, wy0 - cy
            dx1, dy1 = wx1 - cx, wy1 - cy
            out.append((
                dx0 * c_y + dy0 * s_y, -dx0 * s_y + dy0 * c_y,
                dx1 * c_y + dy1 * s_y, -dx1 * s_y + dy1 * c_y,
            ))
        return out

    def _lidar_sees_obstacle(self, lidar_nav, lidar_out, cam_wall_rays=None, cam_wall_angles=None):
        """Phat hien VAT CAN THAT (hop / tru / chuong ngai) trong hanh lang LiDAR — KHONG kich hoat nham tuong hanh lang!"""
        if getattr(lidar_nav, '_weave_hold_s', 0.0) > 0.0 or getattr(lidar_nav, '_tight_weave', False):
            return True
        recon_r = getattr(lidar_nav, 'last_recon_r', None)
        recon_m = getattr(lidar_nav, 'last_recon_mask', None)
        if recon_r is None or recon_m is None:
            return False
        n = len(recon_r)
        ang_deg = np.linspace(-180.0, 180.0, n, endpoint=False, dtype=np.float32)
        ang_rad = np.radians(ang_deg)
        ux = np.cos(ang_rad)
        uy = np.sin(ang_rad)
        real_mask = (recon_m == 1) | (recon_m == 3)
        px = recon_r * ux
        py = recon_r * uy

        # 1. Chi cat khan cho LiDAR khi hinh non HEP truoc mui (+-16 deg) bi chan rat gan <= 0.35m!
        #    (KHONG dung min_front +-35 deg vi trong hem 0.515m tuong 2 ben o +-35 deg luon <= 0.45m!)
        m_fn = (np.abs(ang_deg) <= 16.0) & real_mask
        if np.any(m_fn) and float(np.min(recon_r[m_fn])) <= 0.35:
            return True

        # 2. Phat hien vat can hop/tru trong ong va cham phia truoc |y| <= 0.155m, x in (0.14, eff_trig_d)
        #    Tu dong mo rong tam phat hien khi dang chay toc do cao (> 0.52) de kip ham & luon an toan!
        trig_d = float(self.params['lidar_avoid_trigger_m']) + max(0.0, (self._prev_thr - 0.52) * 0.65)
        tube_m = real_mask & (px > 0.14) & (px < trig_d) & (np.abs(py) <= 0.155)
        if not np.any(tube_m):
            return False
        obs_d = float(np.min(px[tube_m]))

        # Neu co tia tuong quang hoc Camera (`cam_wall_rays`): so sanh truc tiep LiDAR vs tuong duong!
        # Vat can nam TRONG long duong luon gan hon tuong bao Camera it nhat >= 0.18m!
        if cam_wall_rays is not None and cam_wall_angles is not None:
            near_idx = np.flatnonzero(tube_m & (np.abs(px - obs_d) <= 0.12))
            if near_idx.size > 0:
                obs_ang = float(np.median(ang_rad[near_idx]))
                c_ang = np.asarray(cam_wall_angles, dtype=np.float32)
                c_r = np.asarray(cam_wall_rays, dtype=np.float32)
                ci = int(np.argmin(np.abs(c_ang - obs_ang)))
                cam_wall_x = float(c_r[ci]) * math.cos(float(c_ang[ci])) + 0.10
                if obs_d <= cam_wall_x - 0.18:
                    return True
                # Diem LiDAR trung khop voi tuong hanh lang / goc cua cua Camera -> KHONG phai vat can!
                return False

        # Fallback (tren Jetson Nano khi khong co `cam_wall_rays`): dung be rong cum & khe mo 2 ben
        m_fl = (ang_deg >= 10.0) & (ang_deg <= 32.0)
        m_fr = (ang_deg <= -10.0) & (ang_deg >= -32.0)
        open_l = float(np.percentile(recon_r[m_fl], 80)) if np.any(m_fl) else 0.0
        open_r = float(np.percentile(recon_r[m_fr], 80)) if np.any(m_fr) else 0.0
        if max(open_l, open_r) < obs_d + 0.28:
            return False
        slice_m = (recon_m >= 1) & (np.abs(px - obs_d) <= 0.14) & (np.abs(py) <= 0.45)
        if int(np.sum(slice_m)) < 2:
            return True
        ys_s = np.sort(py[slice_m])
        near_idx = np.flatnonzero(tube_m & (np.abs(px - obs_d) <= 0.10))
        y_seed = float(np.median(py[near_idx])) if near_idx.size else 0.0
        seed_i = int(np.argmin(np.abs(ys_s - y_seed)))
        lo_i = seed_i
        while lo_i > 0 and (float(ys_s[lo_i]) - float(ys_s[lo_i - 1])) < 0.21:
            lo_i -= 1
        hi_i = seed_i
        while hi_i + 1 < ys_s.size and (float(ys_s[hi_i + 1]) - float(ys_s[hi_i])) < 0.21:
            hi_i += 1
        obs_w = float(ys_s[hi_i] - ys_s[lo_i])
        return bool(obs_w <= 0.36)

    def arbitrate(self, lidar_nav, lidar_out, gate, dt, sim_t, cam_drive=None,
                  cam_wall_rays=None, cam_wall_angles=None, cam_low_obs_veh=None):
        dt = max(1e-3, min(0.25, float(dt)))
        if self._avoid_hold_s > 0.0:
            self._avoid_hold_s = max(0.0, self._avoid_hold_s - dt)

        # Tu dong tinh BEV Pure Pursuit tu tia quang hoc Camera neu caller truyen cam_wall_rays (mo phong)
        if cam_drive is None and cam_wall_rays is not None and cam_wall_angles is not None:
            vw_veh = self._virtual_walls_to_veh(lidar_nav)
            jb = float(lidar_nav.params.get('junction_bias', 0.0))
            cam_drive = compute_optical_bev_drive(
                cam_wall_rays, cam_wall_angles, virtual_walls_veh=vw_veh,
                junction_bias=jb, speed_hint=max(self._prev_thr, float(self.params['v_cam_fast'])),
            )
        self.last_cam_drive = cam_drive

        out = dict(lidar_out)
        out['cam_drive'] = cam_drive

        # 1. Uu tien tuyet doi: DEN DO -> DUNG HAN
        if gate and gate.get('stop', False):
            self.owner = 'CAM_TL_STOP'
            self._prev_steer, self._prev_thr = 0.0, 0.0
            out['control_owner'] = self.owner
            return out

        # 2. Neu tat Camera chinh hoac chua co tin hieu BEV hop le -> chay LiDAR thuan
        if float(self.params.get('use_cam_primary', 1.0)) < 0.5 or not (cam_drive and cam_drive.get('valid', False)):
            self.owner = 'LIDAR_PRIMARY'
            self._prev_steer = float(out['steer'])
            self._prev_thr = float(out['throttle'])
            out['control_owner'] = self.owner
            return out

        # 3. Cac trang thai cuu ho cua LiDAR (lui, backtrack checkpoint, vao nhanh moi) -> giu nguyen toan quyen LiDAR!
        if out.get('mode') in self.RESCUE_MODES:
            self.owner = 'LIDAR_RESCUE'
            self._prev_steer = float(out['steer'])
            self._prev_thr = float(out['throttle'])
            out['control_owner'] = self.owner
            return out

        # 3b. Khi Camera goc cut / Manhattan vua kich hoat cua som 90 deg vao nhanh ben (`_early_turn_rem_s > 0`):
        #     Goc nhin Camera phia truoc khong nhin ngang 90-110 deg -> giao 1s cua 90 deg cho LiDAR 360 deg cho gon!
        if getattr(lidar_nav, '_early_turn_rem_s', 0.0) > 0.0:
            self.owner = 'LIDAR_EARLY_TURN'
            st_l = float(out['steer'])
            thr_l = float(out['throttle'])
            if gate and gate.get('speed_cap') is not None and thr_l > 0.0:
                thr_l = min(thr_l, max(0.0, float(gate['speed_cap'])))
            self._prev_steer, self._prev_thr = st_l, thr_l
            lidar_nav._prev_steer, lidar_nav._prev_thr = st_l, thr_l
            out['steer'] = round(st_l, 3)
            out['throttle'] = round(thr_l, 3)
            out['mode'] = 'CAM_DE_TURN'
            out['speed_state'] = 'TURN'
            out['speed_reason'] = 'CUA NE GOC CUT'
            out['control_owner'] = self.owner
            return out

        # 3c. Nga ba chu T / cua 90 deg ngoai goc nhin Camera (+-72 deg):
        #     Chi ban giao LiDAR 360 deg khi chinh BEV cua Camera bi ngan/cut (`cam_depth_now < 1.15m`)
        #     va LiDAR 360 deg thay nhanh mo sau han o phia NGUOC CHIEU voi Camera!
        lidar_tgt_deg = float(out.get('target_deg', 0.0))
        cam_tgt_deg = float(cam_drive.get('target_deg', 0.0))
        cam_depth_now = float(cam_drive.get('road_depth_m', 2.0))
        if (cam_depth_now < 1.15
                and abs(lidar_tgt_deg) >= 52.0
                and (lidar_tgt_deg * cam_tgt_deg < -80.0 or abs(lidar_tgt_deg - cam_tgt_deg) >= 75.0)):
            self.owner = 'LIDAR_TJUNC'
            st_l = float(out['steer'])
            thr_l = min(float(self.params['v_cam_corner']), max(0.18, float(out['throttle'])))
            if gate and gate.get('speed_cap') is not None and thr_l > 0.0:
                thr_l = min(thr_l, max(0.0, float(gate['speed_cap'])))
            self._prev_steer, self._prev_thr = st_l, thr_l
            lidar_nav._prev_steer, lidar_nav._prev_thr = st_l, thr_l
            out['steer'] = round(st_l, 3)
            out['throttle'] = round(thr_l, 3)
            out['mode'] = 'LIDAR_TJUNC'
            out['speed_state'] = 'TURN'
            out['speed_reason'] = 'LIDAR 360 CUA NGA BA'
            out['control_owner'] = self.owner
            return out

        # 4. LiDAR (hoac Camera vat can thap) phat hien vat can hop/tru/vat thap -> BAN GIAO QUYEN NE VAT CAN!
        cam_obs_near = False
        trig_d_eff = float(self.params['lidar_avoid_trigger_m']) + max(0.0, (self._prev_thr - 0.52) * 0.65)
        for co in (cam_low_obs_veh or []):
            if -0.05 <= float(co['lx']) <= trig_d_eff and abs(float(co['ly'])) <= (0.24 + float(co['r'])):
                cam_obs_near = True
                break
        if cam_obs_near or self._lidar_sees_obstacle(lidar_nav, out, cam_wall_rays=cam_wall_rays, cam_wall_angles=cam_wall_angles):
            self._avoid_hold_s = max(self._avoid_hold_s, float(self.params['lidar_avoid_hold_s']))

        if self._avoid_hold_s > 0.0:
            self.owner = 'CAM_OBS_AVOID' if cam_obs_near else 'LIDAR_AVOID'
            self.lidar_avoid_steps += 1
            st_l = float(out['steer'])
            thr_l = float(out['throttle'])
            v_av = float(self.params['v_cam_avoid'])
            st_av = out.get('stats') or {}
            mf_av = float(st_av.get('min_front_m', 9.9))
            ml_av = float(st_av.get('min_left_m', 9.9))
            mr_av = float(st_av.get('min_right_m', 9.9))
            # Do khoang thoang hinh non hep (+-16 deg) de hem 0.515m khong bi tuong ben keo cham oan!
            recon_r = getattr(lidar_nav, 'last_recon_r', None)
            recon_m = getattr(lidar_nav, 'last_recon_mask', None)
            nf_av = mf_av
            if recon_r is not None and recon_m is not None and len(recon_r) > 0:
                ang_d = np.linspace(-180.0, 180.0, len(recon_r), endpoint=False, dtype=np.float32)
                m_nf = (np.abs(ang_d) <= 16.0) & ((recon_m == 1) | (recon_m == 3))
                if np.any(m_nf):
                    nf_av = float(np.min(recon_r[m_nf]))
            # Cho phep keo toc do luon len dung gia tri thanh truot `v_cam_avoid` khi khe thoang (co DWA giam sat!)
            if thr_l > 0.0:
                if not getattr(lidar_nav, '_tight_weave', False):
                    if nf_av > 0.68 and min(ml_av, mr_av) > 0.16:
                        thr_l = min(v_av, max(thr_l, v_av * 0.92))
                    elif nf_av > 0.48 and min(ml_av, mr_av) > 0.14:
                        thr_l = min(v_av, max(thr_l, v_av * 0.72))
                elif nf_av > 0.56 and abs(st_l) < 0.42 and min(ml_av, mr_av) > 0.15:
                    thr_l = min(v_av * 0.68, max(thr_l, min(0.24, v_av * 0.65)))
            if gate and gate.get('speed_cap') is not None and thr_l > 0.0:
                thr_l = min(thr_l, max(0.0, float(gate['speed_cap'])))
            self._prev_steer, self._prev_thr = st_l, thr_l
            lidar_nav._prev_steer, lidar_nav._prev_thr = st_l, thr_l
            out['steer'] = round(st_l, 3)
            out['throttle'] = round(thr_l, 3)
            out['mode'] = 'CAM_OBS_AVOID' if cam_obs_near else 'LIDAR_AVOID'
            out['speed_state'] = 'TURN'
            out['speed_reason'] = 'CAM NE VAT THAP' if cam_obs_near else 'LIDAR NE VAT CAN'
            out['control_owner'] = self.owner
            return out

        # 5. DUONG SACH VAT CAN -> CAMERA DAN DUONG CHINH TOC DO CAO (mo khoa 100% phan cung + ham cua dong)!
        self.owner = 'CAM_PRIMARY'
        self.cam_fast_steps += 1
        steer_lim = float(lidar_nav.params.get('steer_limit', 0.92))
        cam_st = float(cam_drive['steer'])
        depth_m = float(cam_drive.get('road_depth_m', 1.2))
        curv_deg = float(cam_drive.get('curvature_deg', 0.0))
        narrow_alley = bool(cam_drive.get('narrow_alley', False))

        # Camera BEV da chieu Tuong Ao len duong tam roi -> chi giam ga gon vao nhanh mo, khong giang co lai voi FTG!
        if getattr(lidar_nav, '_early_turn_rem_s', 0.0) > 0.0 and abs(cam_st) < 0.22:
            cam_st = 0.70 * cam_st + 0.30 * float(out['steer'])

        # La chan tuong ben cuc gan tu LiDAR (chi tac dong khi sat mep < 0.18m)
        st_stat = out.get('stats') or {}
        eff_l = float(st_stat.get('min_left_m', 9.9))
        eff_r = float(st_stat.get('min_right_m', 9.9))
        min_f = float(st_stat.get('min_front_m', 9.9))
        if eff_l < 0.18 and eff_l < eff_r:
            cam_st += 0.46 * (0.18 - eff_l) / 0.18
        elif eff_r < 0.18 and eff_r < eff_l:
            cam_st -= 0.46 * (0.18 - eff_r) / 0.18

        steer = float(np.clip(cam_st, -steer_lim, steer_lim))
        steer = 0.80 * steer + 0.20 * self._prev_steer

        # Tinh ga toc do cao tu tam nhin Camera: mo khoa 100% `v_cam_fast` (toi 1.00) + ham som truoc cua 90 deg!
        v_fast = float(np.clip(self.params['v_cam_fast'], 0.15, 1.00))
        v_corn = float(np.clip(self.params['v_cam_corner'], 0.12, min(v_fast, 0.75)))
        extra_brake_m = max(0.0, (v_fast - 0.52) * 0.90)
        d_fac = float(np.clip((depth_m - (0.72 + extra_brake_m)) / 0.82, 0.0, 1.0))
        c_fac = float(np.clip(1.0 - curv_deg / 30.0, 0.0, 1.0))
        s_fac = float(np.clip(1.0 - abs(steer) / 0.42, 0.0, 1.0))
        straight_conf = min(d_fac, c_fac, s_fac)

        thr_tgt = v_corn + (v_fast - v_corn) * straight_conf
        if narrow_alley or min(eff_l, eff_r) < 0.20:
            # Ty le theo `v_fast` (0.78 * v_fast) thay vi khoa cung 0.42 -> keo max 1.00 hem trong van chay cuc nhanh!
            thr_tgt = min(thr_tgt, max(v_corn, min(v_fast, max(0.42, 0.78 * v_fast))))
        if getattr(lidar_nav, '_early_turn_rem_s', 0.0) > 0.0:
            thr_tgt = min(thr_tgt, min(v_corn, 0.22))
        if gate and gate.get('speed_cap') is not None:
            thr_tgt = min(thr_tgt, max(0.0, float(gate['speed_cap'])))

        # Tang toc muot chong sut ap 5V Jetson, nhung ham toc nhanh khi sap vao cua/den do!
        prev_t = max(0.0, self._prev_thr)
        if prev_t <= 0.01:
            thr = min(thr_tgt, 0.38)
        elif thr_tgt < prev_t:
            thr = 0.80 * thr_tgt + 0.20 * prev_t
        else:
            max_up = max(0.10, 0.24 * (dt / 0.128))
            thr = min(thr_tgt, prev_t + max_up)

        # Kiem duyet cuoi bang LiDAR Ackermann DWA (tu dong mo tam khi chay toc do cao > 0.52!)
        dwa_hit = False
        dwa_trig_f = 0.78 + max(0.0, (thr - 0.50) * 0.95)
        recon_r = getattr(lidar_nav, 'last_recon_r', None)
        recon_m = getattr(lidar_nav, 'last_recon_mask', None)
        if (recon_r is not None and recon_m is not None
                and float(lidar_nav.params.get('use_dwa_critic', 1.0)) >= 0.5
                and (min_f < dwa_trig_f or min(eff_l, eff_r) < 0.20)):
            recon_nav_r = lidar_nav._project_virtual_walls(recon_r)
            real_mask = (recon_m == 1) | (recon_m == 3)
            steer, thr, dwa_hit = lidar_nav._apply_ackermann_dwa(
                steer, thr, recon_nav_r, recon_r, real_mask, steer_lim
            )

        self._prev_steer, self._prev_thr = float(steer), float(thr)
        # Dong bo _prev_steer/_prev_thr cho Scan-Match Odom cua lidar_nav!
        lidar_nav._prev_steer = float(steer)
        lidar_nav._prev_thr = float(thr)

        is_fast = (straight_conf >= 0.55 and not dwa_hit and not (gate and gate.get('speed_cap') is not None))
        out['steer'] = round(float(steer), 3)
        out['throttle'] = round(float(thr), 3)
        out['target_deg'] = round(float(cam_drive.get('target_deg', 0.0)), 1)
        out['mode'] = 'CAM_FAST' if is_fast else 'CAM_CORNER'
        out['speed_state'] = 'FAST' if is_fast else ('SCAN_SLOW' if (gate and gate.get('speed_cap') is not None) else 'TURN')
        out['speed_conf'] = round(float(straight_conf), 2)
        out['speed_reason'] = (
            'CAM DEN DO' if (gate and gate.get('speed_cap') is not None)
            else ('DWA BAO VE' if dwa_hit else ('CAM THANG NHANH' if is_fast else 'CAM OM CUA'))
        )
        out['dwa_active'] = bool(dwa_hit)
        out['control_owner'] = self.owner
        return out


class DecideLidarCamNavigator(object):
    """Bo dieu huong Bai 3 DECIDE: Camera dan duong chinh (chay nhanh + den xanh/do + goc cut) + LiDAR ne vat can."""

    def __init__(self, sense_params=None, tl_params=None):
        merged_sense = dict(sense_params or {})
        if tl_params:
            for k in ('use_cam_deadend', 'cam_deadend_min_dist_m', 'cam_deadend_max_dist_m', 'cam_deadend_confirm_hits'):
                if k in tl_params and k not in merged_sense:
                    merged_sense[k] = tl_params[k]
        self.lidar_nav = LidarGapNavigator(params=merged_sense)
        self.tl_gate = DecideTrafficLightGate(params=tl_params)
        self.arb = DecideCamPrimaryArbitrator(params=tl_params)
        self.low_obs_tracker = CameraLowObstacleTracker(params=tl_params)
        self._last_tl_ev_n = 0
        self.last_cam_deadend = None
        self.last_cam_low_obs = []

    def reset(self):
        self.lidar_nav.reset()
        self.tl_gate.reset()
        self.arb.reset()
        self.low_obs_tracker.reset()
        self._last_tl_ev_n = 0
        self.last_cam_deadend = None
        self.last_cam_low_obs = []

    def update_params(self, updates):
        if not updates:
            return
        self.lidar_nav.update_params(updates)
        self.tl_gate.update_params(updates)
        self.arb.update_params(updates)
        self.low_obs_tracker.update_params(updates)

    def step(self, ranges_180, valid_180, dt, sim_t, tl_dets=None, frame_bgr=None,
             odom=None, odom_valid=False, cam_deadend=None, cam_drive=None,
             cam_wall_rays=None, cam_wall_angles=None, cam_low_obs=None,
             road_logits=None, ctrl=None):
        gate = self.tl_gate.update(tl_dets or [], dt, sim_t, frame_bgr=frame_bgr)
        # Dong bo nhat ky su kien den vao lidar_nav.event_log de hien chung 1 bang nhat ky!
        if len(self.tl_gate.event_log) > self._last_tl_ev_n:
            for ev in self.tl_gate.event_log[self._last_tl_ev_n:]:
                self.lidar_nav._log(ev['t'], ev['msg'])
            self._last_tl_ev_n = len(self.tl_gate.event_log)

        if cam_deadend is None and frame_bgr is not None and float(self.tl_gate.params.get('use_cam_deadend', 1.0)) >= 0.5:
            cam_deadend = detect_cam_deadend_from_frame(frame_bgr, params=self.tl_gate.params)
        self.last_cam_deadend = cam_deadend

        if cam_low_obs is None and frame_bgr is not None and float(self.low_obs_tracker.params.get('use_cam_low_obs', 1.0)) >= 0.5:
            cam_low_obs = detect_cam_low_obstacles_from_frame(
                frame_bgr, road_logits=road_logits, ctrl=ctrl, params=self.low_obs_tracker.params
            )
        self.last_cam_low_obs = list(cam_low_obs or [])

        # Hop nhat VAT CAN THAP do Camera thay (ke ca trong vung mu <22cm) vao mang tia 180 truoc khi chay DWA/FTG!
        fused_r, fused_v, cam_obs_veh = self.low_obs_tracker.update_and_fuse(
            self.last_cam_low_obs, ranges_180, valid_180, self.lidar_nav.est_pose, sim_t,
            max_range_m=float(self.lidar_nav.params.get('max_range_m', 4.0)),
        )

        lidar_out = self.lidar_nav.step(
            fused_r, fused_v, dt, sim_t,
            odom=odom, odom_valid=odom_valid,
            external_stop=gate['stop'],
            external_speed_cap=gate['speed_cap'],
            external_mode=gate['mode'] if gate['state'] != 'GO' else None,
            cam_deadend=cam_deadend,
        )
        out = self.arb.arbitrate(
            self.lidar_nav, lidar_out, gate, dt, sim_t,
            cam_drive=cam_drive,
            cam_wall_rays=cam_wall_rays,
            cam_wall_angles=cam_wall_angles,
            cam_low_obs_veh=cam_obs_veh,
        )
        out['tl_state'] = gate['state']
        out['tl_color'] = gate['light_color']
        out['tl_stop_count'] = gate['stop_count']
        out['tl_dist_m'] = gate['dist_m']
        out['tl_det'] = gate['det']
        out['cam_deadend'] = cam_deadend
        out['cam_low_obs_veh'] = cam_obs_veh
        out['cam_low_obs_rays'] = int(self.low_obs_tracker.last_injected_rays)
        return out
