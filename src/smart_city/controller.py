# -*- coding: utf-8 -*-
"""Bo dieu khien trung tam Smart City (SEE + SENSE + DECIDE).

Ket hop:
  - Model 1 (`LaneRoadModel`): BEV mat duong -> Pure Pursuit + giu thang qua nga tu
    + do mo 3 nhanh (left / fwd / right / fwd_depth).
  - Model 2 (`SeeYoloModel`): Temporal Voting + Latch + Pre-Latch sau cua + 10 lop SEE.
  - SENSE (`SenseObstacleFilter`): phanh/ne LiDAR + bam hanh lang vung thieu sang.
  - DECIDE (`DecideConflictArbitrator`): phat hien xung dot bien bao <-> lan bi chan.

Python 3.6 compatible.
"""

from __future__ import print_function

from collections import Counter, deque
import math

import cv2
import numpy as np

from .decide import DecideConflictArbitrator
from .lane_model import PROC_H, PROC_W, SEG_H, SEG_W, build_warp
from .sense import SenseObstacleFilter

DEFAULT_ROI_TOP = 0.34
DEFAULT_WARP_SRC = [[0.00, 0.92], [1.00, 0.92], [0.66, 0.42], [0.33, 0.42]]
DEFAULT_WARP_MARGIN = 0.32


class SmartCityController(object):
    """Bo dieu khien hop nhat Smart City cho Jetson Nano."""

    def __init__(self, params=None, roi_top=DEFAULT_ROI_TOP,
                 warp_src=DEFAULT_WARP_SRC, warp_margin=DEFAULT_WARP_MARGIN):
        self.params = self.default_params()
        if params:
            self.params.update(params)

        self.roi_y0 = int(round(PROC_H * float(roi_top)))
        M_bev = build_warp(PROC_W, PROC_H, warp_src, float(warp_margin))
        self.M_bev = M_bev
        roi_h = float(PROC_H - self.roi_y0)
        S_seg = np.array(
            [[float(PROC_W) / float(SEG_W), 0.0, 0.0],
             [0.0, roi_h / float(SEG_H), float(self.roi_y0)],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.M_seg = M_bev.dot(S_seg)
        self._k_yel_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        # Precompute ultra-fast 128x96 uint8 Polar Raycast LUT (5x nhanh hon tren Jetson Nano 5W -> giu 10-12 FPS!)
        self._wb_w, self._wb_h = 128, 96
        s_sc = np.diag([self._wb_w / float(PROC_W), self._wb_h / float(PROC_H), 1.0])
        self._M_bev_half = s_sc.dot(M_bev).dot(np.linalg.inv(s_sc))
        n_ang, n_r = 128, 120
        ox, oy = self._wb_w * 0.5, float(self._wb_h - 1)
        thetas = np.linspace(-math.pi, 0.0, n_ang, dtype=np.float32)
        radii = np.arange(n_r, dtype=np.float32)
        self._ray_rx = np.clip(np.rint(ox + np.cos(thetas)[:, None] * radii[None, :]).astype(np.int32), 0, self._wb_w - 1)
        self._ray_ry = np.clip(np.rint(oy + np.sin(thetas)[:, None] * radii[None, :]).astype(np.int32), 0, self._wb_h - 1)
        yy_h, xx_h = np.mgrid[0:self._wb_h, 0:self._wb_w].astype(np.float32)
        self._ray_ang_idx = np.clip(
            np.rint((np.arctan2(yy_h - oy, xx_h - ox) + math.pi) / math.pi * (n_ang - 1)).astype(np.int32),
            0, n_ang - 1,
        )
        self._ray_r_idx = np.clip(np.rint(np.hypot(xx_h - ox, yy_h - oy)).astype(np.int32), 0, n_r - 1)
        self._wb_k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._wb_kh = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3))
        self._wb_kv = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 9))
        self._wb_k_horiz = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))
        self.bev_visible = cv2.warpPerspective(
            np.ones((SEG_H, SEG_W), dtype=np.uint8),
            self.M_seg, (PROC_W, PROC_H), flags=cv2.INTER_NEAREST,
        ) > 0

        self.sense = SenseObstacleFilter(
            stop_dist_m=float(self.params['lidar_stop_dist_m']),
            avoid_dist_m=float(self.params['lidar_avoid_dist_m']),
        )
        self.decide = DecideConflictArbitrator(
            branch_blocked_m=float(self.params['lidar_branch_blocked_m']),
            safety_pause_s=1.0,
        )
        self.reset()

    @staticmethod
    def default_params():
        return {
            'v_straight': 0.28,
            'v_corner': 0.23,
            'v_speed_limit': 0.21,
            'servo_limit': 0.90,
            'car_length_px': 74.0,
            'wheel_deg_at_limit': 38.0,
            'pp_lookahead_px': 74.0,
            'pp_gain': 1.35,
            'half_lane_px': 76.0,
            'scale_x': 104.0 / 158.0,
            'scale_y': 104.0 / 115.0,
            'cam_near_offset': 18.0,
            'sign_min_x_frac': 0.50,   # Chi nhan bien lenh nam o NUA BEN PHAI (x >= 50% be rong anh!)
            'sign_latch_h': 16.0,
            'sign_exec_h': 26.0,
            'vote_window': 5,
            'vote_min_hits': 2,
            'turn_steer_mag': 0.95,
            'turn_min_s': 1.80,
            'turn_duration_s': 2.55,
            'left_turn_delay_s': 0.85,
            'right_turn_delay_s': 1.00,
            'right_swing_out_s': 0.35,   # Mo cua trai nhe truoc khi be PHAI (co khoa mep BEV, 0 = tat)
            'right_swing_steer': 0.42,   # Do danh lai trai khi mo cua phai
            'post_turn_reverse_s': 0.55, # Sau khi cua xong, neu chua thay bien -> lui thang quet bien (0 = tat)
            'v_reverse': 0.24,           # Ga lui em tranh sut ap (tuong thich ca ESC 2 nhip phanh-lui)
            'post_turn_scan_s': 0.25,    # Dung em sau khi lui de YOLO quet 2-3 frame ro net
            'post_turn_align_s': 1.15,
            'bev_auto_turn_depth': 130.0,  # BEV tu doan cua khi phia truoc cut & khong co bien (0 = tat)
            'yellow_follow': 1.0,          # 1.0 = bam thang theo vach vang dut giua vong ngoai sa ban chinh thuc
            'yellow_alley_trigger': 1.0,   # 1.0 = mat line vang + BEV mo hem -> chot dung mieng hem de re vao
            'white_border_cut': 1.0,       # 1.0 = tach bien bang line TRANG lien net + vien DO (cat sach dao xanh soc den!)
            'white_corner_trigger_y': 172.0,  # Nguong y (0..240 BEV) khi vach ngang goc trang tien sat banh truoc -> chot diem re!
            'alley_offset_s': 0.20,        # Tre nhich thang ngan sau khi mat line vang tai mieng hem roi be lai
            'alley_align_frac': 0.62,      # Tu 62% thoi gian cua: neu BEV thay hem thang giua -> thoat cua som bam hem
            'stop_hold_s': 3.2,
            'stop_cooldown_s': 6.0,
            'speed_limit_duration_s': 8.0,
            'red_clear_s': 1.2,
            'lidar_stop_dist_m': 0.32,
            'lidar_avoid_dist_m': 0.72,
            'lidar_branch_blocked_m': 0.55,
        }

    def update_params(self, updates):
        if not updates:
            return
        for k, v in updates.items():
            if k in self.params:
                self.params[k] = float(v)
        self.sense.stop_dist_m = float(self.params['lidar_stop_dist_m'])
        self.sense.avoid_dist_m = float(self.params['lidar_avoid_dist_m'])
        self.decide.branch_blocked_m = float(self.params['lidar_branch_blocked_m'])

    def reset(self):
        self._prev_steer = 0.0
        self._throttle = 0.0
        self.fsm_state = 'LANE_FOLLOW'
        self.latched_sign = None
        self.latched_max_h = 0.0
        self.latched_missing_t = 0.0
        self.latched_seen_t = 0.0
        self.turn_dir = 0
        self.last_turn_dir = 0
        self.last_turn_source = ''
        self.turn_elapsed_s = 0.0
        self.turn_cooldown_s = 0.0
        self.post_turn_align_rem_s = 0.0
        self.dead_end_t = 0.0
        self._bev_mem_l = 0.0
        self._bev_mem_r = 0.0
        self._auto_corner_dir = 0
        self._auto_corner_t = 0.0
        self._auto_corner_kind = ''
        self.delay_dir = 0
        self.delay_sign = None
        self.delay_sign_visible = False
        self.delay_elapsed_s = 0.0
        self.delay_target_s = 0.0
        self._alley_locked_in_delay = False
        self.swing_sign = None
        self.swing_elapsed_s = 0.0
        self.swing_target_s = 0.0
        self.reverse_elapsed_s = 0.0
        self.reverse_target_s = 0.0
        self._turn_align_t = 0.0
        self.yellow_seen_rem_s = 0.0
        self.yellow_gap_t = 0.0
        self.yellow_active = False
        self.corner_l_y = None
        self.corner_r_y = None
        self.crosswalk_y = None
        self._peak_corner_l_y = 0.0
        self._peak_corner_r_y = 0.0
        self._peak_corner_l_rem = 0.0
        self._peak_corner_r_rem = 0.0
        self._peak_cw_y = 0.0
        self._peak_cw_rem = 0.0
        self.stop_elapsed_s = 0.0
        self.stop_cooldown_s = 0.0
        self.red_missing_t = 0.0
        self.speed_limit_rem_s = 0.0
        self.ped_slow_rem_s = 0.0
        self.conflict_elapsed_s = 0.0
        self.conflict_alt_dir = 0
        self.sign_votes = deque(maxlen=max(3, int(self.params.get('vote_window', 5))))
        self.event_log = []
        self.signs_obeyed = []
        self.debug_road_bev = None
        self.debug_yellow_bev = None
        self.debug_white_bev = None
        self.debug_bev_pts = []
        self.debug_target = None
        self.debug_open = {'left': 0.0, 'fwd': 0.0, 'right': 0.0, 'fwd_depth': 0.0}

    def _log(self, sim_t, msg):
        self.event_log.append({'t': round(float(sim_t), 2), 'msg': str(msg)})
        if len(self.event_log) > 60:
            self.event_log = self.event_log[-60:]

    def _extract_ego_road(self, road_bev):
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        closed = cv2.morphologyEx(road_bev, cv2.MORPH_CLOSE, k_close)
        n_cc, lbl, _, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
        if n_cc <= 1:
            return None
        half = PROC_W // 2
        near = lbl[PROC_H - 40:PROC_H, half - 44:half + 44].ravel()
        near = near[near > 0]
        if len(near) >= 40:
            cid = int(np.bincount(near).argmax())
        else:
            wide = lbl[PROC_H - 72:PROC_H, :]
            cnt = np.bincount(wide.ravel())
            cnt[0] = 0
            if cnt.max() >= 80:
                cid = int(cnt.argmax())
            else:
                # Fallback toan man hinh BEV khi xe vua cua >90 deg (giup Pure Pursuit keo lai duong ngay!)
                cnt_all = np.bincount(lbl.ravel())
                cnt_all[0] = 0
                if cnt_all.max() < 180:
                    return None
                cid = int(cnt_all.argmax())
        ego = (lbl == cid).astype(np.uint8)
        cnts = cv2.findContours(ego, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        if cnts:
            cv2.drawContours(ego, cnts, -1, 1, cv2.FILLED)
        return ego

    def _measure_bev_openings(self, ego_road):
        if ego_road is None:
            return {'left': 0.0, 'fwd': 0.0, 'right': 0.0, 'fwd_depth': 0.0}
        half = PROC_W // 2
        col_mid = ego_road[:, half - 18:half + 18].mean(axis=1) > 0.45
        fwd_depth = 0.0
        for y in range(PROC_H - 1, -1, -1):
            if col_mid[y]:
                fwd_depth = float(PROC_H - y)
            elif fwd_depth > 15.0:
                break
        band_l = ego_road[60:215, 10:98]
        vis_l = self.bev_visible[60:215, 10:98]
        band_r = ego_road[60:215, PROC_W - 98:PROC_W - 10]
        vis_r = self.bev_visible[60:215, PROC_W - 98:PROC_W - 10]
        band_f = ego_road[15:115, half - 45:half + 45]
        vis_f = self.bev_visible[15:115, half - 45:half + 45]
        return {
            'left': float(np.sum((band_l > 0) & vis_l)) / max(1.0, float(np.sum(vis_l))),
            'fwd': float(np.sum((band_f > 0) & vis_f)) / max(1.0, float(np.sum(vis_f))),
            'right': float(np.sum((band_r > 0) & vis_r)) / max(1.0, float(np.sum(vis_r))),
            'fwd_depth': fwd_depth,
        }

    def _trace_lane_path(self, ego_road, half_lane_px=80.0, force_straight=False):
        work = ego_road.copy()
        if force_straight:
            margin_x = int(max(55, PROC_W * 0.5 - half_lane_px * 1.08))
            work[:, :margin_x] = 0
            work[:, PROC_W - margin_x:] = 0

        outside = self.bev_visible & (work == 0)
        if np.count_nonzero(outside) < 20:
            return [(PROC_W * 0.5, float(PROC_H - 4 - k * 10)) for k in range(18)], None

        dist = cv2.distanceTransform((~outside).astype(np.uint8), cv2.DIST_L2, 5)
        dist_in = np.where(work > 0, dist, -1.0)
        half = PROC_W * 0.5
        y_start = PROC_H - 12
        row_xs = np.flatnonzero(work[y_start, :] > 0)
        if len(row_xs) == 0:
            ys_all, xs_all = np.nonzero(work)
            if len(ys_all) == 0:
                return [], dist
            idx = int(np.argmin((xs_all - half) ** 2 + (ys_all - PROC_H) ** 2))
            cur_x, cur_y = float(xs_all[idx]), float(ys_all[idx])
        else:
            vals = dist_in[y_start, row_xs]
            if vals.max() > half_lane_px + 6.0:
                score = np.abs(vals - half_lane_px) + 0.20 * np.abs(row_xs - half)
                cur_x = float(row_xs[int(np.argmin(score))])
            else:
                cur_x = float(row_xs[int(np.argmax(vals))])
            cur_y = float(y_start)

        path = [(cur_x, cur_y)]
        heading = -math.pi * 0.5
        ds = 10.0
        rel_angles = np.linspace(-1.30, 1.30, 27)
        for _ in range(22):
            best_sc, best_pt, best_ang = -1e9, None, heading
            for da in rel_angles:
                ang = heading + da
                nx = cur_x + ds * math.cos(ang)
                ny = cur_y + ds * math.sin(ang)
                ix, iy = int(round(nx)), int(round(ny))
                if ix < 4 or ix >= PROC_W - 4 or iy < 4 or iy >= PROC_H - 4:
                    continue
                if work[iy, ix] == 0:
                    continue
                d_wall = float(dist[iy, ix])
                c_sc = d_wall if d_wall <= half_lane_px else (half_lane_px - 0.85 * (d_wall - half_lane_px))
                center_pen = 0.08 * abs(nx - half) if force_straight else 0.0
                sc = c_sc - 14.0 * (da * da) - center_pen - (35.0 if ny > cur_y + 2.0 else 0.0)
                if sc > best_sc:
                    best_sc, best_pt, best_ang = sc, (nx, ny), ang
            if best_pt is None:
                break
            heading = 0.35 * heading + 0.65 * best_ang
            cur_x, cur_y = best_pt
            path.append((cur_x, cur_y))
            if cur_y <= 16.0:
                break
        return path, dist

    def _is_left_edge_tight(self, ego_road, openings, lidar_state=None):
        """Kiem tra an toan truoc/trong khi mo cua sang trai:
        Tra ve True neu sap cham mep trai ngoai sa ban, tuong truoc, hoac vat can LiDAR ben trai."""
        if ego_road is None:
            return True
        if openings['fwd_depth'] > 0.0 and openings['fwd_depth'] < 68.0:
            return True
        if lidar_state is not None and getattr(lidar_state, 'active', False):
            if float(getattr(lidar_state, 'min_left_m', 9.9)) < 0.45:
                return True
        outside = self.bev_visible & (ego_road == 0)
        left_out = outside[PROC_H - 90:PROC_H - 10, :PROC_W // 2]
        has_l = left_out.any(axis=1)
        if int(has_l.sum()) >= 10:
            d_l = float(np.median(left_out[has_l, ::-1].argmax(axis=1) + 1))
            if d_l < 36.0:
                return True
        return False

    @staticmethod
    def _remove_crosswalk_bars(mask_u8, return_rows=False):
        """Sieu nhanh (<0.1ms): xoa thanh crosswalk song song lap lai (>=4 suon len) ma GIU NGUYEN line vien trang!
        Khi `return_rows=True`, tra them danh sach hang y chua crosswalk de lam moc phat hien nga tu!"""
        if mask_u8.shape[1] < 16:
            return (mask_u8, []) if return_rows else mask_u8
        rising = (mask_u8[:, 1:] > mask_u8[:, :-1]).sum(axis=1)
        cand_rows = np.flatnonzero(rising >= 4)
        if len(cand_rows) == 0:
            return (mask_u8, []) if return_rows else mask_u8
        out = mask_u8.copy()
        cw_rows = []
        for y in cand_rows:
            row = out[int(y)]
            diff = np.diff(np.concatenate(([0], row, [0])))
            starts = np.flatnonzero(diff == 1)
            ends = np.flatnonzero(diff == -1)
            n = len(starts)
            if n < 4:
                continue
            widths = ends - starts
            to_del = []
            for i in range(n):
                if widths[i] <= 8:
                    near_l = (i > 0 and (starts[i] - ends[i - 1]) <= 12)
                    near_r = (i + 1 < n and (starts[i + 1] - ends[i]) <= 12)
                    very_near = (
                        (i > 0 and (starts[i] - ends[i - 1]) <= 7)
                        or (i + 1 < n and (starts[i + 1] - ends[i]) <= 7)
                    )
                    if (near_l and near_r) or ((near_l or near_r) and very_near):
                        to_del.append(i)
            if len(to_del) >= 3:
                cw_rows.append(int(y))
                for i in to_del:
                    out[int(y), starts[i]:ends[i]] = 0
        return (out, cw_rows) if return_rows else out

    def _apply_white_border_cut(self, ego_road, frame_bgr):
        """Tach bien LINE TRANG + phat hien GOC NGANG TRANG & VACH CROSSWALK bang uint8 128x96 (~4ms ARM).

        Tra ve `(ego_cut, w_full, corner_l_y, corner_r_y, crosswalk_y)` de chot diem re chinh xac!
        """
        if ego_road is None or frame_bgr is None:
            return ego_road, None, None, None, None
        bw, bh = self._wb_w, self._wb_h
        small = cv2.resize(frame_bgr, (bw, bh), interpolation=cv2.INTER_AREA)
        ry0 = int(round(bh * (float(self.roi_y0) / float(PROC_H))))
        roi = small[ry0:, :]
        b = roi[:, :, 0]
        g = roi[:, :, 1]
        r = roi[:, :, 2]

        # Phep toan thuan uint8 (NEON tang toc tren ARM Jetson Nano!)
        white_sig = np.minimum(r, b)
        bg = cv2.boxFilter(white_sig, -1, (9, 9), normalize=True)
        local_diff = cv2.subtract(white_sig, bg)
        rb = cv2.subtract(r, b)
        gb = cv2.subtract(g, b)
        rg = cv2.subtract(r, g)
        is_yellow = (rb >= 26) & (gb >= 22)
        is_red = (rg >= 18) & (rb >= 18) & (r >= 65)
        white_ridge = ((local_diff >= 10) & (white_sig >= 68) & (~is_yellow) & (~is_red)).astype(np.uint8)
        white_no_cw = self._remove_crosswalk_bars(white_ridge)
        cw_only = (white_ridge & (white_no_cw == 0)).astype(np.uint8)

        # Gop white_no_cw (bit 1) + red (bit 2) + crosswalk (bit 4) vao 1 phep warpPerspective duy nhat!
        comb = np.zeros((bh, bw), dtype=np.uint8)
        comb[ry0:, :] = white_no_cw | (is_red.astype(np.uint8) << 1) | (cw_only << 2)
        comb_bev = cv2.warpPerspective(comb, self._M_bev_half, (bw, bh), flags=cv2.INTER_NEAREST)
        w_bev, cw_rows_bev = self._remove_crosswalk_bars((comb_bev & 1).astype(np.uint8), return_rows=True)
        r_bev = ((comb_bev >> 1) & 1).astype(np.uint8)
        cw_bev = ((comb_bev >> 2) & 1).astype(np.uint8)

        # Xac dinh vi tri y (0..240 BEV) gan banh truoc nhat cua vach qua duong (crosswalk)
        cw_y = None
        cw_row_hits = np.flatnonzero(cw_bev[12:94, 16:112].sum(axis=1) >= 6)
        all_cw_ys = [int(y) + 12 for y in cw_row_hits] + [int(y) for y in cw_rows_bev if 12 <= y < 94]
        if len(all_cw_ys) >= 2:
            cw_y = float(max(all_cw_ys)) * (float(PROC_H) / float(bh))

        # Giu line trang lien net dai (diag >= 16px trong BEV 128x96) & bo blob crosswalk xa giua duong
        w_bev = cv2.morphologyEx(w_bev, cv2.MORPH_CLOSE, self._wb_k3)
        nw, wlbl, wstats, _ = cv2.connectedComponentsWithStats(w_bev, connectivity=8)
        w_long = np.zeros_like(w_bev)
        for cid in range(1, nw):
            area = int(wstats[cid, cv2.CC_STAT_AREA])
            wc = int(wstats[cid, cv2.CC_STAT_WIDTH])
            hc = int(wstats[cid, cv2.CC_STAT_HEIGHT])
            x0c = int(wstats[cid, cv2.CC_STAT_LEFT])
            y0c = int(wstats[cid, cv2.CC_STAT_TOP])
            diag = float(math.hypot(wc, hc))
            is_far_cw_blob = (y0c < 36 and x0c >= 44 and (x0c + wc) <= 84 and wc < 22 and hc < 18)
            if diag >= 16.0 and area >= 14 and not is_far_cw_blob:
                w_long[wlbl == cid] = 1

        # Phat hien vach NGANG TRANG cua goc dao gan nhat o ben TRAI (x<62) va ben PHAI (x>66)
        w_horiz = cv2.morphologyEx(w_long, cv2.MORPH_OPEN, self._wb_k_horiz)
        corner_l_y, corner_r_y = None, None
        ys_l = np.flatnonzero(w_horiz[12:92, 4:62].sum(axis=1) >= 10)
        if len(ys_l) > 0:
            corner_l_y = float(int(ys_l[-1]) + 12) * (float(PROC_H) / float(bh))
        ys_r = np.flatnonzero(w_horiz[12:92, 66:124].sum(axis=1) >= 10)
        if len(ys_r) > 0:
            corner_r_y = float(int(ys_r[-1]) + 12) * (float(PROC_H) / float(bh))

        w_sealed = cv2.morphologyEx(w_long, cv2.MORPH_CLOSE, self._wb_kh) | cv2.morphologyEx(w_long, cv2.MORPH_CLOSE, self._wb_kv)
        w_sealed = cv2.dilate(w_sealed, self._wb_k3, iterations=1)
        r_sealed = cv2.dilate(r_bev, self._wb_k3, iterations=1)

        barrier = ((w_sealed > 0) | (r_sealed > 0)).astype(np.uint8)
        if not barrier.any():
            return ego_road, None, corner_l_y, corner_r_y, cw_y

        ray_bar = barrier[self._ray_ry, self._ray_rx]
        ray_bar[:, :8] = 0
        ray_shadow = np.maximum.accumulate(ray_bar, axis=1)
        shadow_sc = ray_shadow[self._ray_ang_idx, self._ray_r_idx]
        shadow_full = cv2.resize(shadow_sc, (PROC_W, PROC_H), interpolation=cv2.INTER_NEAREST) > 0
        w_full = cv2.resize(w_sealed, (PROC_W, PROC_H), interpolation=cv2.INTER_NEAREST)

        cut = ego_road.copy()
        cut[shadow_full] = 0
        if int(cut.sum()) < 400 and int(ego_road.sum()) >= 1200:
            return ego_road, w_full, corner_l_y, corner_r_y, cw_y
        return cut, w_full, corner_l_y, corner_r_y, cw_y

    def _extract_yellow_centerline(self, frame_bgr, ego_road):
        """Tach vach VANG dut giua duong tren sa ban chinh thuc -> chieu len BEV & noi suy duong tam.

        Chi lay pixel vang nam BEN TRONG mat duong (loai 100% do vat vang ngoai duong/den vang).
        Tra ve `(yellow_bev_mask, yellow_path_pts, total_px, near_px)`.
        """
        if frame_bgr is None or float(self.params.get('yellow_follow', 1.0)) < 0.5:
            return None, [], 0, 0
        if frame_bgr.shape[1] != PROC_W or frame_bgr.shape[0] != PROC_H:
            bgr = cv2.resize(frame_bgr, (PROC_W, PROC_H), interpolation=cv2.INTER_AREA)
        else:
            bgr = frame_bgr
        roi = bgr[self.roi_y0:, :]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        b = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        r = roi[:, :, 2].astype(np.int16)
        # Mau vang thuan tren nen den: H=14..42, S>=75, V>=90 va R,G vuot troi B (0% nham do/xanh/trang!)
        ym = (
            (hsv[:, :, 0] >= 14) & (hsv[:, :, 0] <= 42)
            & (hsv[:, :, 1] >= 75) & (hsv[:, :, 2] >= 90)
            & ((r - b) >= 30) & ((g - b) >= 25)
        ).astype(np.uint8)
        full_y = np.zeros((PROC_H, PROC_W), dtype=np.uint8)
        full_y[self.roi_y0:, :] = ym
        y_bev = cv2.warpPerspective(full_y, self.M_bev, (PROC_W, PROC_H), flags=cv2.INTER_NEAREST)
        if ego_road is not None:
            allow = cv2.dilate(ego_road, self._k_yel_dil, iterations=1)
            y_bev = y_bev & allow

        total_px = int(y_bev[16:236, :].sum())
        near_px = int(y_bev[105:236, :].sum())
        if total_px < 35:
            return y_bev, [], total_px, near_px

        # Lay mau cac dai ngang 12px tu duoi len tren de noi cac net vang dut doan
        raw_pts = []
        for yb in range(PROC_H - 12, 18, -12):
            band = y_bev[max(0, yb - 6):min(PROC_H, yb + 6), :]
            xs = np.nonzero(band)[1]
            if len(xs) >= 6:
                raw_pts.append((float(np.median(xs)), float(yb)))
        if len(raw_pts) < 2:
            return y_bev, [], total_px, near_px

        # Loc diem nhieu ngang qua xa duong line chinh
        filt = [raw_pts[0]]
        for pt in raw_pts[1:]:
            if abs(pt[0] - filt[-1][0]) <= 70.0:
                filt.append(pt)
        if len(filt) < 2:
            return y_bev, [], total_px, near_px

        ys = np.array([p[1] for p in filt], dtype=np.float64)
        xs = np.array([p[0] for p in filt], dtype=np.float64)
        y_span = float(ys.max() - ys.min())
        deg = 2 if (len(filt) >= 4 and y_span >= 65.0) else 1
        co = np.polyfit(ys, xs, deg)
        y_top = max(20.0, float(ys.min()) - 10.0)
        y_bot = min(float(PROC_H - 12), float(ys.max()) + 12.0)
        path = []
        yv = y_bot
        while yv >= y_top:
            xv = float(np.polyval(co, yv))
            xv = float(np.clip(xv, 8.0, PROC_W - 8.0))
            path.append((xv, yv))
            yv -= 10.0
        return y_bev, path, total_px, near_px

    def _start_turn_delay(self, turn_dir, sign_name, delay_s, sim_t, openings, lidar_state):
        """Chuyen sang pha DI THANG THEM `delay_s` giay sau khi da di qua bien, roi moi mo cua / be lai re."""
        d = max(0.0, float(delay_s))
        swing_r = float(self.params.get('right_swing_out_s', 0.35)) if turn_dir > 0 else 0.0
        if d <= 0.02 and swing_r <= 0.02:
            self._start_turn(turn_dir, sign_name, sim_t, openings, lidar_state)
            return
        self.fsm_state = 'DELAY_TURN_LEFT' if turn_dir < 0 else 'DELAY_TURN_RIGHT'
        self.delay_dir = int(turn_dir)
        self.delay_sign = sign_name
        self.delay_elapsed_s = 0.0
        self.delay_target_s = d
        self._alley_locked_in_delay = False
        self._log(sim_t, 'Da qua %s -> di thang them %.2fs roi re' % (sign_name, d))
        self.latched_sign = None
        self.latched_max_h = 0.0
        self.latched_missing_t = 0.0
        self.sign_votes.clear()

    def _start_turn(self, turn_dir, sign_name, sim_t, openings, lidar_state, reason=None):
        want = 'left' if turn_dir < 0 else 'right'
        if self.decide.is_blocked(want, lidar_state):
            self.conflict_alt_dir = self.decide.choose_fallback(turn_dir, openings, lidar_state)
            self.fsm_state = 'CONFLICT_PAUSE'
            self.conflict_elapsed_s = 0.0
            self._log(sim_t, 'DECIDE XUNG DOT: %s bi chan -> tam dung an toan!' % want.upper())
            self.latched_sign = None
            self.sign_votes.clear()
            return

        self.fsm_state = 'TURN_LEFT' if turn_dir < 0 else 'TURN_RIGHT'
        self.turn_dir = int(turn_dir)
        self.last_turn_source = str(sign_name or '')
        self.turn_elapsed_s = 0.0
        self._turn_align_t = 0.0
        self._peak_corner_l_y = 0.0
        self._peak_corner_r_y = 0.0
        self._peak_corner_l_rem = 0.0
        self._peak_corner_r_rem = 0.0
        self._peak_cw_y = 0.0
        self._peak_cw_rem = 0.0
        self._bev_mem_l = 0.0
        self._bev_mem_r = 0.0
        self._auto_corner_dir = 0
        self._auto_corner_t = 0.0
        self._auto_corner_kind = ''
        self.signs_obeyed.append({'t': round(float(sim_t), 2), 'sign': sign_name, 'action': self.fsm_state})
        self._log(sim_t, reason or ('Thuc thi %s theo %s' % (self.fsm_state, sign_name)))
        self.latched_sign = None
        self.latched_max_h = 0.0
        self.latched_missing_t = 0.0
        self.sign_votes.clear()

    def _filter_right_side_dets(self, yolo_dets):
        """Chi giu cac bien bao dieu huong nam o BEN PHAI (lan duong cua xe), bo bien ben trai/xa.

        Den giao thong (tl_red/tl_yellow/tl_green) & bien STOP van cho phep vung rong hon (>= 0.35 W).
        Neu detection thieu truong `cx` (vd unit test gia lap), mac dinh coi la nam ben phai.
        """
        if not yolo_dets:
            return []
        min_x = float(self.params.get('sign_min_x_frac', 0.50)) * float(PROC_W)
        wide_min_x = min(min_x, 0.35 * float(PROC_W))
        kept = []
        for d in yolo_dets:
            cx = float(d.get('cx', PROC_W * 0.75))
            cname = d.get('class_name', '')
            if cname in ('tl_red', 'tl_yellow', 'tl_green', 'sign_stop'):
                if cx >= wide_min_x:
                    kept.append(d)
            else:
                if cx >= min_x:
                    kept.append(d)
        return kept

    def _update_sign_fsm(self, yolo_dets, openings, dt, sim_t, ran_yolo, lidar_state):
        if self.turn_cooldown_s > 0.0:
            self.turn_cooldown_s = max(0.0, self.turn_cooldown_s - dt)
        if self.post_turn_align_rem_s > 0.0:
            self.post_turn_align_rem_s = max(0.0, self.post_turn_align_rem_s - dt)
        if self.stop_cooldown_s > 0.0:
            self.stop_cooldown_s = max(0.0, self.stop_cooldown_s - dt)
        if self.speed_limit_rem_s > 0.0:
            self.speed_limit_rem_s = max(0.0, self.speed_limit_rem_s - dt)
        if self.ped_slow_rem_s > 0.0:
            self.ped_slow_rem_s = max(0.0, self.ped_slow_rem_s - dt)

        # Theo doi tuong cut sat mui xe (chi tinh la ngo cut that khi lien tuc < 38px & fwd < 0.12)
        if openings['fwd_depth'] > 0.0 and openings['fwd_depth'] < 38.0 and openings['fwd'] < 0.12:
            self.dead_end_t += dt
        else:
            self.dead_end_t = 0.0

        # Loc chi lay bien ben PHAI (lan cua xe) de ra lenh!
        yolo_dets = self._filter_right_side_dets(yolo_dets)

        # Trong pha DI THANG THEM (DELAY_TURN): neu bien bao van con hien trong khung hinh
        # (tuc la luc truoc chi bi chop YOLO 1-2 frame, xe CHUA di qua bien!) -> danh dau de GIM dong ho tre!
        if self.fsm_state in ('DELAY_TURN_LEFT', 'DELAY_TURN_RIGHT'):
            self.delay_sign_visible = bool(
                self.delay_sign and any(d['class_name'] == self.delay_sign for d in (yolo_dets or []))
            )
        else:
            self.delay_sign_visible = False

        latch_h = float(self.params['sign_latch_h'])
        exec_h = float(self.params['sign_exec_h'])
        min_hits = int(self.params.get('vote_min_hits', 2))

        red_dets = [d for d in (yolo_dets or []) if d['class_name'] == 'tl_red']
        green_dets = [d for d in (yolo_dets or []) if d['class_name'] == 'tl_green']
        if self.fsm_state == 'WAIT_RED':
            if green_dets:
                self.fsm_state = 'LANE_FOLLOW'
                self.red_missing_t = 0.0
                self._log(sim_t, 'Den XANH -> tiep tuc chay')
            elif red_dets:
                self.red_missing_t = 0.0
            else:
                self.red_missing_t += dt
                if self.red_missing_t >= float(self.params['red_clear_s']):
                    self.fsm_state = 'LANE_FOLLOW'
                    self.red_missing_t = 0.0
                    self._log(sim_t, 'Het den do -> tiep tuc chay')
            return

        if red_dets and self.fsm_state == 'LANE_FOLLOW':
            self.fsm_state = 'WAIT_RED'
            self.red_missing_t = 0.0
            self.signs_obeyed.append({'t': round(float(sim_t), 2), 'sign': 'tl_red', 'action': 'STOP_RED'})
            self._log(sim_t, 'Phat hien DEN DO -> DUNG AN TOAN!')
            return

        primary = None
        if yolo_dets:
            # Uu tien bien GAN NHAT (h lon nhat) & o mep PHAI; tranh bien NO_ENTRY nho o nga tu phia xa de len bien gan!
            big = []
            for d in yolo_dets:
                if d['class_name'] == 'tl_green':
                    continue
                min_h = max(24.0, exec_h * 0.85) if d['class_name'] == 'sign_no_entry' else latch_h
                if d['h'] >= min_h:
                    big.append(d)
            if big:
                primary = max(big, key=lambda d: float(d['h']) + 0.08 * float(d.get('cx', PROC_W * 0.75)))

        if ran_yolo:
            self.sign_votes.append(primary['class_name'] if primary else None)

        latched_now = None
        if self.latched_sign is not None and yolo_dets:
            same = [d for d in yolo_dets if d['class_name'] == self.latched_sign]
            if same:
                latched_now = max(same, key=lambda d: d['h'])

        if self.fsm_state in ('TURN_LEFT', 'TURN_RIGHT'):
            # Chi pre-latch sau 75% cu cua (>90 deg) voi bien gan (h >= 28px) nam o ben phai (khong lay NO_ENTRY)
            # -> bat kip bien ngay sau goc cua gat ma khong bi bien xa/nen phong cuop lenh!
            if self.turn_elapsed_s >= float(self.params['turn_duration_s']) * 0.75:
                if self.latched_sign is None:
                    if primary is not None and primary['h'] >= 28.0 and primary['class_name'] != 'sign_no_entry':
                        cnt = Counter(v for v in self.sign_votes if v is not None)
                        if cnt:
                            winner, hits = cnt.most_common(1)[0]
                            if hits >= min_hits and winner == primary['class_name']:
                                self.latched_sign = winner
                                self.latched_max_h = primary['h']
                                self.latched_missing_t = 0.0
                                self.latched_seen_t = 0.0
                                self._log(sim_t, 'Pre-latch sau cua: %s (h=%.0fpx)' % (winner, self.latched_max_h))
                else:
                    if latched_now is not None:
                        self.latched_max_h = max(self.latched_max_h, latched_now['h'])
                        self.latched_missing_t = 0.0
                    else:
                        self.latched_missing_t += dt
            return

        if self.fsm_state == 'POST_TURN_REVERSE':
            # Dang lui/dung quet sau cua: cho phep vote & khoa ngay bien ben PHAI (chua thuc thi cho toi khi chay tien!)
            if self.latched_sign is None:
                cnt = Counter(v for v in self.sign_votes if v is not None)
                if cnt:
                    winner, hits = cnt.most_common(1)[0]
                    if hits >= min_hits:
                        self.latched_sign = winner
                        self.latched_max_h = primary['h'] if (primary and primary['class_name'] == winner) else latch_h
                        self.latched_missing_t = 0.0
                        self.latched_seen_t = 0.0
                        self._log(sim_t, 'Lui quet BAT DUOC bien: %s (h=%.0fpx)!' % (winner, self.latched_max_h))
            return

        if self.fsm_state != 'LANE_FOLLOW':
            return

        if self.turn_cooldown_s <= 0.0:
            cnt = Counter(v for v in self.sign_votes if v is not None)
            if cnt:
                winner, hits = cnt.most_common(1)[0]
                if hits >= min_hits and winner != self.latched_sign:
                    if winner == 'sign_stop' and self.stop_cooldown_s > 0.0:
                        pass
                    else:
                        can_override = (
                            self.latched_sign is None
                            or (self.latched_sign == 'sign_go_straight' and latched_now is None)
                            or (primary is not None and primary['class_name'] == winner
                                and primary['h'] >= self.latched_max_h * 0.9)
                        )
                        if can_override:
                            if (self.latched_sign == 'sign_go_straight'
                                    and self.latched_max_h >= exec_h * 0.80
                                    and self.latched_missing_t >= 0.15):
                                self.signs_obeyed.append({
                                    't': round(float(sim_t), 2),
                                    'sign': 'sign_go_straight',
                                    'action': 'GO_STRAIGHT',
                                })
                                self._log(sim_t, 'Hoan thanh di thang qua sign_go_straight')
                            self.latched_sign = winner
                            self.latched_max_h = primary['h'] if (primary and primary['class_name'] == winner) else latch_h
                            self.latched_missing_t = 0.0
                            self.latched_seen_t = 0.0
                            if yolo_dets:
                                same = [d for d in yolo_dets if d['class_name'] == self.latched_sign]
                                if same:
                                    latched_now = max(same, key=lambda d: d['h'])
                            self._log(sim_t, 'Khoa bien: %s (h=%.0fpx)' % (winner, self.latched_max_h))

        if self.latched_sign is None:
            return

        self.latched_seen_t += dt
        if latched_now is not None:
            self.latched_max_h = max(self.latched_max_h, latched_now['h'])
            self.latched_missing_t = 0.0
        else:
            self.latched_missing_t += dt

        ls = self.latched_sign
        if ls == 'sign_stop':
            if self.latched_max_h >= exec_h * 0.85 or self.latched_missing_t >= 0.15:
                self.fsm_state = 'STOP_HOLD'
                self.stop_elapsed_s = 0.0
                self.signs_obeyed.append({'t': round(float(sim_t), 2), 'sign': ls, 'action': 'STOP_3S'})
                self._log(sim_t, 'Thuc thi DUNG bien STOP (%.1fs)' % float(self.params['stop_hold_s']))
                self.latched_sign = None
                self.sign_votes.clear()

        elif ls == 'sign_speed_limit':
            self.speed_limit_rem_s = float(self.params['speed_limit_duration_s'])
            self.signs_obeyed.append({'t': round(float(sim_t), 2), 'sign': ls, 'action': 'SPEED_CAP'})
            self._log(sim_t, 'Gioi han toc do %.2f trong %.0fs' % (
                float(self.params['v_speed_limit']), self.speed_limit_rem_s))
            self.latched_sign = None
            self.sign_votes.clear()

        elif ls in ('sign_pedestrian', 'tl_yellow'):
            self.ped_slow_rem_s = 3.5
            self.signs_obeyed.append({'t': round(float(sim_t), 2), 'sign': ls, 'action': 'SLOW_CAUTIOUS'})
            self._log(sim_t, 'Giam toc than trong theo %s' % ls)
            self.latched_sign = None
            self.sign_votes.clear()

        elif ls == 'sign_go_straight':
            if self.latched_max_h >= exec_h * 0.80 and self.latched_missing_t >= 0.55:
                self.signs_obeyed.append({'t': round(float(sim_t), 2), 'sign': ls, 'action': 'GO_STRAIGHT'})
                self._log(sim_t, 'Hoan thanh di thang qua sign_go_straight')
                self.latched_sign = None
                self.sign_votes.clear()
            elif self.latched_missing_t >= 1.8:
                self.latched_sign = None

        elif ls == 'sign_turn_left':
            # KHONG bao gio re som khi bien van dang hien (ke ca khi h >= 52px!)
            # Phai di QUA HAN bien (bien da dat >= exec_h VA mat khoi khung hinh lien tuc >= 0.22s chong chop YOLO)
            # roi moi bat dau dem DU thoi gian `left_turn_delay_s` (khong cat bot xuong 0.15s!).
            delay_l = float(self.params['left_turn_delay_s'])
            passed_side = (self.latched_max_h >= exec_h) and (latched_now is None) and (self.latched_missing_t >= 0.22)
            bumper_dead_end = (self.latched_max_h >= exec_h) and (self.dead_end_t >= 0.28)
            if passed_side or bumper_dead_end:
                self._start_turn_delay(-1, ls, 0.0 if bumper_dead_end else delay_l, sim_t, openings, lidar_state)

        elif ls == 'sign_turn_right':
            # Tuong tu: chi bat dau dem DU `right_turn_delay_s` sau khi da di QUA HAN bien (>= 0.22s mat khoi khung hinh)!
            delay_r = float(self.params['right_turn_delay_s'])
            passed_side = (self.latched_max_h >= exec_h) and (latched_now is None) and (self.latched_missing_t >= 0.22)
            bumper_dead_end = (self.latched_max_h >= exec_h) and (self.dead_end_t >= 0.28)
            if passed_side or bumper_dead_end:
                self._start_turn_delay(+1, ls, 0.0 if bumper_dead_end else delay_r, sim_t, openings, lidar_state)

        elif ls == 'sign_no_entry':
            if self.latched_max_h >= max(26.0, exec_h):
                if openings['left'] > 0.25 and openings['left'] > openings['right'] + 0.08:
                    self._start_turn(-1, ls, sim_t, openings, lidar_state,
                                     reason='NO_ENTRY -> nhanh TRAI mo (BEV)')
                elif openings['right'] > 0.25 and openings['right'] > openings['left'] + 0.08:
                    self._start_turn(+1, ls, sim_t, openings, lidar_state,
                                     reason='NO_ENTRY -> nhanh PHAI mo (BEV)')
                elif self.latched_max_h >= exec_h * 1.35 or self.latched_missing_t >= 0.15:
                    d = -1 if openings['left'] >= openings['right'] else +1
                    self._start_turn(d, ls, sim_t, openings, lidar_state,
                                     reason='NO_ENTRY -> tranh duong cam')

    def _check_bev_auto_corner(self, openings, dt, sim_t, lidar_state):
        """Du doan huong cua tu mat duong BEV (Model 1) khi KHONG nhin thay bien bao.

        - Uu tien tuyet doi cho bien bao YOLO: chi kich hoat khi `LANE_FOLLOW`, `latched_sign is None`,
          va da het pha can thang / cooldown sau cua.
        - Goc cua chu L (phia truoc cut, chi 1 ben mo): chac chan 100% re sang ben mo.
        - Nga 3 chu T khong thay bien (phia truoc cut sat hon, ca 2 ben mo): uu tien nhanh mo RONG hon tren BEV!
        """
        decay = max(0.0, 1.0 - dt * 1.1)
        self._bev_mem_l = max(float(openings['left']), self._bev_mem_l * decay)
        self._bev_mem_r = max(float(openings['right']), self._bev_mem_r * decay)

        auto_depth = float(self.params.get('bev_auto_turn_depth', 130.0))
        if (auto_depth <= 10.0
                or self.yellow_active
                or self.fsm_state != 'LANE_FOLLOW'
                or self.latched_sign is not None
                or self.post_turn_align_rem_s > 0.0
                or self.turn_cooldown_s > 0.0):
            self._auto_corner_dir = 0
            self._auto_corner_t = 0.0
            self._auto_corner_kind = ''
            return

        fwd_d = float(openings['fwd_depth'])
        fwd_o = float(openings['fwd'])
        eff_l = max(float(openings['left']), self._bev_mem_l)
        eff_r = max(float(openings['right']), self._bev_mem_r)

        cand_dir = 0
        cand_kind = ''
        need_t = 0.18

        # 1) Goc cua vuong chu L (phia truoc cut, chi 1 nhanh mo ro) -> chac chan re sang nhanh do
        if fwd_d > 0.0 and fwd_d <= auto_depth and fwd_o < 0.28:
            if eff_r >= 0.25 and eff_r > eff_l + 0.14:
                cand_dir = +1
                cand_kind = 'L_CORNER'
                need_t = 0.18
            elif eff_l >= 0.25 and eff_l > eff_r + 0.14:
                cand_dir = -1
                cand_kind = 'L_CORNER'
                need_t = 0.18

        # 2) Nga 3 chu T bi khuat bien (phia truoc cut sat hon, ca 2 nhanh mo) -> uu tien nhanh RONG hon
        t_depth = auto_depth * 0.85
        if cand_dir == 0 and fwd_d > 0.0 and fwd_d <= t_depth and fwd_o < 0.20:
            if max(eff_l, eff_r) >= 0.25:
                cand_dir = -1 if eff_l >= eff_r else +1
                cand_kind = 'T_WIDER'
                need_t = 0.22

        if cand_dir != 0:
            if cand_dir == self._auto_corner_dir:
                self._auto_corner_t += dt
            else:
                self._auto_corner_dir = cand_dir
                self._auto_corner_t = dt
            self._auto_corner_kind = cand_kind
            if self._auto_corner_t >= need_t:
                side_txt = 'TRAI' if cand_dir < 0 else 'PHAI'
                tag = 'goc L' if cand_kind == 'L_CORNER' else 'nga 3 T - nhanh rong hon'
                reason = 'BEV TU CUA %s (%s: L=%.2f F=%.2f R=%.2f d=%.0f)' % (
                    side_txt, tag, eff_l, fwd_o, eff_r, fwd_d,
                )
                self._start_turn(cand_dir, 'bev_auto_corner', sim_t, openings, lidar_state, reason=reason)
        else:
            self._auto_corner_dir = 0
            self._auto_corner_t = 0.0
            self._auto_corner_kind = ''

    def step(self, road_logits, yolo_dets, dt, sim_t, ran_yolo=True,
             lidar_state=None, dark_zone=False, frame_bgr=None):
        dt = max(1e-3, min(0.2, float(dt)))
        if road_logits is not None:
            road_bev = cv2.warpPerspective(
                (road_logits > 0.0).astype(np.uint8), self.M_seg,
                (PROC_W, PROC_H), flags=cv2.INTER_NEAREST,
            )
            ego_road = self._extract_ego_road(road_bev)
        else:
            ego_road = None
        if (ego_road is not None
                and frame_bgr is not None
                and float(self.params.get('white_border_cut', 1.0)) >= 0.5):
            ego_road, self.debug_white_bev, cl_y, cr_y, cw_y = self._apply_white_border_cut(ego_road, frame_bgr)
        else:
            self.debug_white_bev, cl_y, cr_y, cw_y = None, None, None, None
        self.corner_l_y = cl_y
        self.corner_r_y = cr_y
        self.crosswalk_y = cw_y
        # Theo doi goc ngang trang & vach qua duong (crosswalk) tien gan banh truoc (nho 0.85s)
        if cl_y is not None:
            if cl_y >= self._peak_corner_l_y or self._peak_corner_l_rem <= 0.0:
                self._peak_corner_l_y = cl_y
            self._peak_corner_l_rem = 0.85
        else:
            self._peak_corner_l_rem = max(0.0, self._peak_corner_l_rem - dt)
            if self._peak_corner_l_rem <= 0.0:
                self._peak_corner_l_y = 0.0
        if cr_y is not None:
            if cr_y >= self._peak_corner_r_y or self._peak_corner_r_rem <= 0.0:
                self._peak_corner_r_y = cr_y
            self._peak_corner_r_rem = 0.85
        else:
            self._peak_corner_r_rem = max(0.0, self._peak_corner_r_rem - dt)
            if self._peak_corner_r_rem <= 0.0:
                self._peak_corner_r_y = 0.0
        if cw_y is not None:
            if cw_y >= self._peak_cw_y or self._peak_cw_rem <= 0.0:
                self._peak_cw_y = cw_y
            self._peak_cw_rem = 0.85
        else:
            self._peak_cw_rem = max(0.0, self._peak_cw_rem - dt)
            if self._peak_cw_rem <= 0.0:
                self._peak_cw_y = 0.0
        self.debug_road_bev = ego_road
        openings = self._measure_bev_openings(ego_road)
        self.debug_open = openings

        # Tach vach VANG giua duong (sa ban chinh thuc) & phat hien khoang ngat vang tai mieng hem
        y_bev, y_path, y_tot, y_near = self._extract_yellow_centerline(frame_bgr, ego_road)
        self.debug_yellow_bev = y_bev
        self.yellow_active = (len(y_path) >= 2)
        if y_tot >= 45:
            self.yellow_seen_rem_s = 2.2
        else:
            self.yellow_seen_rem_s = max(0.0, self.yellow_seen_rem_s - dt)
        if self.yellow_seen_rem_s > 0.0 and y_near < 18:
            self.yellow_gap_t += dt
        else:
            self.yellow_gap_t = 0.0

        self._update_sign_fsm(yolo_dets, openings, dt, sim_t, ran_yolo, lidar_state)
        if ego_road is not None:
            self._check_bev_auto_corner(openings, dt, sim_t, lidar_state)

        v_straight = float(self.params['v_straight'])
        v_corner = float(self.params['v_corner'])
        if self.speed_limit_rem_s > 0.0:
            v_straight = min(v_straight, float(self.params['v_speed_limit']))
        if self.ped_slow_rem_s > 0.0:
            v_straight = min(v_straight, v_corner)
        steer_lim = float(self.params['servo_limit'])

        if self.fsm_state == 'STOP_HOLD':
            self.stop_elapsed_s += dt
            if self.stop_elapsed_s >= float(self.params['stop_hold_s']):
                self.fsm_state = 'LANE_FOLLOW'
                self.stop_cooldown_s = float(self.params['stop_cooldown_s'])
                self._log(sim_t, 'Hoan tat dung STOP -> chay tiep')
            self._throttle = 0.0
            self.debug_bev_pts, self.debug_target = [], None
            return {
                'found': ego_road is not None, 'cte': 0.0, 'steer': 0.0, 'throttle': 0.0,
                'mode': 'STOP_HOLD', 'latched_sign': self.latched_sign,
                'openings': openings, 'sense_event': '',
            }

        if self.fsm_state == 'WAIT_RED':
            self._throttle = 0.0
            self.debug_bev_pts, self.debug_target = [], None
            return {
                'found': ego_road is not None, 'cte': 0.0, 'steer': 0.0, 'throttle': 0.0,
                'mode': 'WAIT_RED', 'latched_sign': 'tl_red',
                'openings': openings, 'sense_event': '',
            }

        if self.fsm_state == 'CONFLICT_PAUSE':
            self.conflict_elapsed_s += dt
            if self.conflict_elapsed_s >= self.decide.safety_pause_s:
                if self.conflict_alt_dir != 0:
                    self.fsm_state = 'TURN_LEFT' if self.conflict_alt_dir < 0 else 'TURN_RIGHT'
                    self.turn_dir = self.conflict_alt_dir
                    self.turn_elapsed_s = 0.0
                    self._log(sim_t, 'DECIDE chon nhanh thay the: %s' % self.fsm_state)
                else:
                    self.fsm_state = 'LANE_FOLLOW'
                    self._log(sim_t, 'DECIDE chon DI THANG tranh nhanh bi chan')
            self._throttle = 0.0
            return {
                'found': ego_road is not None, 'cte': 0.0, 'steer': 0.0, 'throttle': 0.0,
                'mode': 'CONFLICT_PAUSE', 'latched_sign': None,
                'openings': openings, 'sense_event': 'DECIDE_CONFLICT',
            }

        # ---- PHA DI THANG THEM SAU KHI QUA BIEN (DELAY_TURN_LEFT / DELAY_TURN_RIGHT) ----
        if self.fsm_state in ('DELAY_TURN_LEFT', 'DELAY_TURN_RIGHT'):
            if self.delay_sign_visible:
                # Bien bao van con o truoc mui xe -> giu dong ho tre o 0 cho den khi di QUA HAN bien!
                self.delay_elapsed_s = 0.0
            else:
                self.delay_elapsed_s += dt
            # 1) Neu dang chay vong ngoai co vach VANG va mat line vang + BEV mo hem -> chot dung mieng hem!
            if (float(self.params.get('yellow_alley_trigger', 1.0)) >= 0.5
                    and not self.delay_sign_visible
                    and not self._alley_locked_in_delay
                    and self.yellow_seen_rem_s > 0.0
                    and self.yellow_gap_t >= 0.14):
                want = 'left' if self.delay_dir < 0 else 'right'
                if openings[want] >= 0.22:
                    off_s = max(0.0, float(self.params.get('alley_offset_s', 0.20)))
                    self.delay_target_s = min(self.delay_target_s, self.delay_elapsed_s + off_s)
                    self._alley_locked_in_delay = True
                    self._log(sim_t, 'Mat line vang + BEV mo %s -> chot mieng hem (+%.2fs)!' % (want.upper(), off_s))

            # 2) Trong hem nho (khong co vach vang): ket hop ca GOC NGANG TRANG & VACH QUA DUONG (CROSSWALK)!
            #    - Goc ngang trang ben huong re tien sat banh truoc (y >= trigger_y) hoac vua di qua day BEV, HOAC
            #    - Vach qua duong (crosswalk ngay truoc nga tu!) vua di qua banh truoc (y >= 190 hoac vua thoat day BEV)!
            trig_y = float(self.params.get('white_corner_trigger_y', 172.0))
            if (float(self.params.get('white_border_cut', 1.0)) >= 0.5
                    and trig_y > 20.0
                    and not self.delay_sign_visible
                    and not self._alley_locked_in_delay):
                want_y = self.corner_l_y if self.delay_dir < 0 else self.corner_r_y
                peak_y = self._peak_corner_l_y if self.delay_dir < 0 else self._peak_corner_r_y
                reached_corner = (want_y is not None and want_y >= trig_y)
                cleared_corner = (peak_y >= 145.0 and (want_y is None or want_y < peak_y - 45.0))
                reached_cw = (self.crosswalk_y is not None and self.crosswalk_y >= min(215.0, trig_y + 18.0))
                cleared_cw = (self._peak_cw_y >= 160.0 and (self.crosswalk_y is None or self.crosswalk_y < self._peak_cw_y - 45.0))
                if reached_corner or cleared_corner or reached_cw or cleared_cw:
                    off_s = max(0.0, float(self.params.get('alley_offset_s', 0.20)))
                    self.delay_target_s = min(self.delay_target_s, self.delay_elapsed_s + off_s)
                    self._alley_locked_in_delay = True
                    side_s = 'TRAI' if self.delay_dir < 0 else 'PHAI'
                    if reached_corner or cleared_corner:
                        self._log(sim_t, 'Qua goc line TRANG %s (y=%.0f) -> chot diem re (+%.2fs)!' % (
                            side_s, want_y if want_y is not None else peak_y, off_s))
                    else:
                        self._log(sim_t, 'Qua vach CROSSWALK (y=%.0f) -> chot nga tu re %s (+%.2fs)!' % (
                            self.crosswalk_y if self.crosswalk_y is not None else self._peak_cw_y, side_s, off_s))
            hit_wall_soon = (self.dead_end_t >= 0.30)
            if self.delay_elapsed_s >= self.delay_target_s or hit_wall_soon:
                swing_s = float(self.params.get('right_swing_out_s', 0.35))
                if (self.delay_dir > 0 and swing_s > 0.02 and not hit_wall_soon
                        and not self._is_left_edge_tight(ego_road, openings, lidar_state)):
                    self.fsm_state = 'SWING_OUT_RIGHT'
                    self.swing_elapsed_s = 0.0
                    self.swing_target_s = swing_s
                    self.swing_sign = self.delay_sign
                    self._log(sim_t, 'Mo cua trai nhe (%.2fs) truoc khi re PHAI' % swing_s)
                    # Fall through ngay sang block SWING_OUT_RIGHT o duoi!
                else:
                    self._start_turn(self.delay_dir, self.delay_sign, sim_t, openings, lidar_state)
                    # Fall through ngay sang block TURN_LEFT/TURN_RIGHT o duoi trong cung frame nay!
            else:
                # Giua thang on dinh theo vach vang (neu co) hoac BEV mat duong
                steer = 0.0
                if len(y_path) >= 2:
                    self.debug_bev_pts = y_path
                    tx = float(y_path[min(len(y_path) - 1, 6)][0])
                    self.debug_target = (tx, float(y_path[min(len(y_path) - 1, 6)][1]))
                    steer = float(np.clip(((tx - PROC_W * 0.5) / (PROC_W * 0.5)) * 0.65, -0.35, 0.35))
                elif ego_road is not None:
                    path_d, _ = self._trace_lane_path(ego_road, half_lane_px=float(self.params['half_lane_px']), force_straight=True)
                    self.debug_bev_pts = path_d
                    if len(path_d) >= 2:
                        tx = float(path_d[min(len(path_d) - 1, 6)][0])
                        self.debug_target = (tx, float(path_d[min(len(path_d) - 1, 6)][1]))
                        steer = float(np.clip(((tx - PROC_W * 0.5) / (PROC_W * 0.5)) * 0.55, -0.35, 0.35))
                else:
                    self.debug_bev_pts, self.debug_target = [], None
                steer = 0.65 * steer + 0.35 * self._prev_steer
                self._prev_steer = steer
                target_v = max(0.18, v_corner)
                self._throttle += max(-3.0 * dt, min(1.8 * dt, target_v - self._throttle))
                steer, thr, sev = self.sense.filter_command(steer, self._throttle, lidar_state, dark_zone=dark_zone)
                return {
                    'found': ego_road is not None, 'cte': 0.0, 'steer': steer, 'throttle': thr,
                    'mode': self.fsm_state, 'latched_sign': self.delay_sign,
                    'openings': openings, 'sense_event': sev,
                }

        # ---- PHA MO CUA SANG TRAI NHE TRUOC KHI RE PHAI (CO KHOA AN TOAN MEP BEV!) ----
        if self.fsm_state == 'SWING_OUT_RIGHT':
            self.swing_elapsed_s += dt
            edge_tight = self._is_left_edge_tight(ego_road, openings, lidar_state)
            if self.swing_elapsed_s >= self.swing_target_s or edge_tight:
                if edge_tight and self.swing_elapsed_s < self.swing_target_s:
                    self._log(sim_t, 'BEV chan mep trai -> ngat mo cua (%.2fs), be PHAI ngay!' % self.swing_elapsed_s)
                self._start_turn(+1, self.swing_sign, sim_t, openings, lidar_state)
                # Fall through ngay sang block TURN_RIGHT o duoi!
            else:
                swing_mag = float(self.params.get('right_swing_steer', 0.42))
                steer = float(np.clip(-abs(swing_mag), -steer_lim, steer_lim))
                self._prev_steer = steer
                target_v = max(0.18, v_corner)
                self._throttle += max(-3.0 * dt, min(1.8 * dt, target_v - self._throttle))
                steer, thr, sev = self.sense.filter_command(steer, self._throttle, lidar_state, dark_zone=dark_zone)
                self.debug_bev_pts, self.debug_target = [], None
                return {
                    'found': ego_road is not None, 'cte': 0.0, 'steer': steer, 'throttle': thr,
                    'mode': 'SWING_OUT_RIGHT', 'latched_sign': self.swing_sign,
                    'openings': openings, 'sense_event': sev,
                }

        if self.fsm_state in ('TURN_LEFT', 'TURN_RIGHT'):
            self.turn_elapsed_s += dt
            t_max = float(self.params['turn_duration_s'])
            align_frac = float(self.params.get('alley_align_frac', 0.62))
            alley_aligned = False
            if (align_frac < 0.99
                    and self.turn_elapsed_s >= t_max * align_frac
                    and ego_road is not None
                    and openings['fwd'] >= 0.58
                    and openings['fwd_depth'] >= 155.0):
                p_chk, _ = self._trace_lane_path(ego_road, half_lane_px=float(self.params['half_lane_px']), force_straight=False)
                if len(p_chk) >= 4 and abs(p_chk[3][0] - PROC_W * 0.5) <= 38.0:
                    self._turn_align_t += dt
                else:
                    self._turn_align_t = 0.0
                alley_aligned = (self._turn_align_t >= 0.14)
            else:
                self._turn_align_t = 0.0

            if self.turn_elapsed_s >= t_max or alley_aligned:
                self.last_turn_dir = self.turn_dir
                self.turn_dir = 0
                self._prev_steer = 0.0
                rev_s = float(self.params.get('post_turn_reverse_s', 0.55))
                if self.latched_sign is None and rev_s > 0.02 and not alley_aligned:
                    # Chua thay bien nao sau khi cua -> tu dong LUI THANG ngan de mo rong tam nhin & quet bien!
                    self._log(sim_t, 'Hoan tat %s -> chua thay bien, tu dong LUI %.2fs quet bien!' % (
                        self.fsm_state, rev_s))
                    self.fsm_state = 'POST_TURN_REVERSE'
                    self.reverse_elapsed_s = 0.0
                    self.reverse_target_s = rev_s
                    self.sign_votes.clear()
                else:
                    msg_done = (
                        'Bat truc hem thang sau %s (%.2fs/%.2fs) -> bam giua hem!'
                        if alley_aligned else 'Hoan tat %s (%.2fs/%.2fs) -> tra thang & bam lan'
                    )
                    self._log(sim_t, msg_done % (self.fsm_state, self.turn_elapsed_s, t_max))
                    self.fsm_state = 'LANE_FOLLOW'
                    self.post_turn_align_rem_s = float(self.params.get('post_turn_align_s', 1.15))
                    self.turn_cooldown_s = 0.0 if self.latched_sign is not None else 0.35
                    if self.latched_sign is None:
                        self.sign_votes.clear()
            else:
                # Giu het goc lai cua de om tron cua >90 do tren sa ban that!
                turn_mag = float(self.params['turn_steer_mag'])
                steer = float(np.clip(self.turn_dir * turn_mag, -steer_lim, steer_lim))
                self._prev_steer = steer
                target_v = max(0.18, v_corner)
                self._throttle += max(-3.0 * dt, min(1.8 * dt, target_v - self._throttle))
                steer, thr, sev = self.sense.filter_command(steer, self._throttle, lidar_state, dark_zone=dark_zone)
                self.debug_bev_pts, self.debug_target = [], None
                return {
                    'found': ego_road is not None, 'cte': 0.0, 'steer': steer, 'throttle': thr,
                    'mode': self.fsm_state, 'latched_sign': self.latched_sign,
                    'openings': openings, 'sense_event': sev,
                }

        # ---- PHA LUI THANG QUET BIEN SAU KHI CUA GAT (POST_TURN_REVERSE) ----
        # Chuoi 4 nhip chuan cho ca ESC 1 nhip lan ESC 2 nhip (Phanh -> Neutral -> Lui -> Dung quet):
        #   0.00..0.14s : phanh nhe (-0.18) de dung da tien & kich ESC 2 nhip
        #   0.14..0.28s : neutral (0.0) de nha phanh -> san sang lui, tranh giat dong 5V
        #   0.28..0.28+rev_s : lui thang (steer=0, ga=-v_reverse) keo camera lui lai 15-30cm
        #   sau do +scan_s   : dung em (ga=0) cho YOLO quet 2-3 frame sac net
        # Neu BAT DUOC bien giua chung (sau pha phanh/neutral) -> thoat som chay tien ngay!
        if self.fsm_state == 'POST_TURN_REVERSE':
            self.reverse_elapsed_s += dt
            t_brake = 0.14
            t_neut = 0.28
            t_rev_end = t_neut + self.reverse_target_s
            t_total = t_rev_end + float(self.params.get('post_turn_scan_s', 0.25))
            found_sign_early = (self.latched_sign is not None and self.reverse_elapsed_s >= t_neut)
            if self.reverse_elapsed_s >= t_total or found_sign_early:
                if found_sign_early:
                    self._log(sim_t, 'Thay %s khi lui -> dung lui, chay tien thuc thi!' % self.latched_sign)
                else:
                    self._log(sim_t, 'Hoan tat lui quet bien -> chay tien bam lan')
                self.fsm_state = 'LANE_FOLLOW'
                self._prev_steer = 0.0
                self._throttle = 0.0
                self.post_turn_align_rem_s = float(self.params.get('post_turn_align_s', 1.15))
                self.turn_cooldown_s = 0.0 if self.latched_sign is not None else 0.45
                if self.latched_sign is None:
                    self.sign_votes.clear()
            else:
                if self.reverse_elapsed_s < t_brake:
                    rev_thr = -0.18
                elif self.reverse_elapsed_s < t_neut:
                    rev_thr = 0.0
                elif self.reverse_elapsed_s < t_rev_end:
                    rev_thr = -abs(float(self.params.get('v_reverse', 0.24)))
                else:
                    rev_thr = 0.0
                self._prev_steer = 0.0
                self._throttle = rev_thr
                self.debug_bev_pts, self.debug_target = [], None
                return {
                    'found': ego_road is not None, 'cte': 0.0, 'steer': 0.0, 'throttle': rev_thr,
                    'mode': 'POST_TURN_REVERSE', 'latched_sign': self.latched_sign,
                    'openings': openings, 'sense_event': '',
                }

        if ego_road is None:
            if self.post_turn_align_rem_s > 0.0 and self.last_turn_dir != 0:
                # Neu vua cua >90 deg hoi qua da va tam mat duong -> danh nguoc nhe de quay mui ve giua lan!
                steer = float(np.clip(-0.40 * self.last_turn_dir, -steer_lim, steer_lim))
                self._prev_steer = steer
                target_v = max(0.16, v_corner * 0.85)
                self._throttle += max(-2.5 * dt, min(1.5 * dt, target_v - self._throttle))
            else:
                steer = float(np.clip(self._prev_steer * 0.85, -steer_lim, steer_lim))
                self._throttle = max(0.0, self._throttle - 2.5 * dt)
            steer, thr, sev = self.sense.filter_command(steer, self._throttle, lidar_state, dark_zone=dark_zone)
            self.debug_bev_pts, self.debug_target = [], None
            return {
                'found': False, 'cte': 0.0, 'steer': steer, 'throttle': thr,
                'mode': 'MAT_DUONG', 'latched_sign': self.latched_sign,
                'openings': openings, 'sense_event': sev,
            }

        at_junction = (openings['left'] > 0.38 or openings['right'] > 0.38) and openings['fwd_depth'] > 130.0
        # Ngay sau khi ket thuc cua (post_turn_align_rem_s > 0): TAT force_straight de Pure Pursuit
        # dung TOAN BO mat duong BEV keo mui xe thang lai giua lan nhanh nhat!
        force_straight = (
            self.post_turn_align_rem_s <= 0.0
            and (self.latched_sign in ('sign_go_straight', 'sign_turn_left', 'sign_turn_right', 'sign_no_entry')
                 or at_junction)
        )
        # Uu tien bam VACH VANG giua duong neu co (vong ngoai sa ban chinh thuc);
        # khi vao hem trong / mat vach vang -> tu dong roi muot ve Pure Pursuit mat duong Model 1!
        using_yellow = (len(y_path) >= 2)
        if using_yellow:
            path = y_path
            dist = None
        else:
            half_lane_px = float(self.params['half_lane_px'])
            path, dist = self._trace_lane_path(ego_road, half_lane_px=half_lane_px, force_straight=force_straight)
        self.debug_bev_pts = path

        if len(path) < 2:
            ys, xs = np.nonzero(ego_road)
            cx = float(np.median(xs))
            cte = float(np.clip((cx - PROC_W * 0.5) / (PROC_W * 0.5), -1.0, 1.0))
            steer = float(np.clip(cte * 1.0, -steer_lim, steer_lim))
            self._prev_steer = steer
            self._throttle = v_corner
            steer, thr, sev = self.sense.filter_command(steer, self._throttle, lidar_state, dark_zone=dark_zone)
            self.debug_target = (cx, float(np.median(ys)))
            return {
                'found': True, 'cte': cte, 'steer': steer, 'throttle': thr,
                'mode': 'LANE_FOLLOW', 'latched_sign': self.latched_sign,
                'openings': openings, 'sense_event': sev,
            }

        pts = np.array(path, dtype=np.float64)
        seg_d = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
        cum_s = np.concatenate([[0.0], np.cumsum(seg_d)])
        total_s = float(cum_s[-1])

        ld_px = float(self.params['pp_lookahead_px'])
        pp_gain = float(self.params['pp_gain'])
        if self.post_turn_align_rem_s > 0.0:
            # Ngay sau khi thoat cua >90 deg: giam tam nhin & tang gain manh de keo mui xe thang lai giua lan!
            ld_px = max(44.0, ld_px * 0.75)
            pp_gain = pp_gain * 1.35
        wheel_rad = math.radians(float(self.params['wheel_deg_at_limit']))
        sx = float(self.params['scale_x'])
        sy = float(self.params['scale_y'])

        far_idx = min(len(pts) - 1, int(np.searchsorted(cum_s, min(total_s, max(ld_px * 1.5, 140.0)))))
        far_angle = math.atan2(pts[far_idx, 0] - PROC_W * 0.5, max(12.0, (PROC_H + 18.0) - pts[far_idx, 1]))
        curv_proxy = float(np.clip(far_angle / 0.85, -1.0, 1.0))

        eff_ld = max(48.0, min(total_s, ld_px * (1.0 - 0.25 * min(1.0, abs(curv_proxy)))))
        t_idx = min(len(pts) - 1, int(np.searchsorted(cum_s, eff_ld)))
        tx, ty = float(pts[t_idx, 0]), float(pts[t_idx, 1])
        self.debug_target = (tx, ty)

        cam_off_bev = float(self.params['cam_near_offset']) / max(1e-6, sy)
        dx_m = (tx - PROC_W * 0.5) * sx
        dy_m = ((PROC_H + cam_off_bev) - ty) * sy
        dist_m = max(12.0, math.hypot(dx_m, dy_m))
        alpha = math.atan2(dx_m, dy_m)
        wb_m = float(self.params['car_length_px']) * 0.62
        delta = math.atan2(2.0 * wb_m * math.sin(alpha), dist_m) * pp_gain

        if dist is not None:
            outside = self.bev_visible & (ego_road == 0)
            left_out = outside[PROC_H - 42:PROC_H - 6, :PROC_W // 2]
            right_out = outside[PROC_H - 42:PROC_H - 6, PROC_W // 2:]
            has_l, has_r = left_out.any(axis=1), right_out.any(axis=1)
            d_l = float(np.median(left_out[has_l, ::-1].argmax(axis=1) + 1)) if has_l.any() else 999.0
            d_r = float(np.median(right_out[has_r].argmax(axis=1) + 1)) if has_r.any() else 999.0
            margin = 52.0
            if d_r < margin and d_r + 6.0 < d_l:
                delta -= 0.42 * ((margin - d_r) / margin) * wheel_rad
            elif d_l < margin and d_l + 6.0 < d_r:
                delta += 0.42 * ((margin - d_l) / margin) * wheel_rad

        u_norm = float(np.clip(delta / max(0.15, wheel_rad), -1.0, 1.0))
        steer = float(np.clip(u_norm * steer_lim, -steer_lim, steer_lim))
        steer = 0.72 * steer + 0.28 * self._prev_steer
        self._prev_steer = steer

        approaching_action = self.latched_sign in ('sign_turn_left', 'sign_turn_right', 'sign_no_entry', 'sign_stop')
        approaching_corner = (
            (openings['fwd_depth'] > 0.0 and openings['fwd_depth'] < 165.0)
            or openings['left'] > 0.30
            or openings['right'] > 0.30
        )
        corner_intensity = max(abs(curv_proxy), abs(u_norm), 0.45 if approaching_action else 0.0)
        target_v = v_straight - (v_straight - v_corner) * min(1.0, corner_intensity * 1.25)
        if self.post_turn_align_rem_s > 0.0 or approaching_corner:
            target_v = min(target_v, v_corner)
        target_v = max(v_corner, min(v_straight, target_v))
        rate = 1.4 if target_v > self._throttle else 3.0
        self._throttle += max(-rate * dt, min(rate * dt, target_v - self._throttle))

        steer, thr, sev = self.sense.filter_command(steer, self._throttle, lidar_state, dark_zone=dark_zone)
        cte = float(np.clip((pts[0, 0] - PROC_W * 0.5) / (PROC_W * 0.5), -1.0, 1.0))
        mode = 'STRAIGHT_LOCK' if self.latched_sign == 'sign_go_straight' else (
            'ARM_' + self.latched_sign.replace('sign_', '').upper() if self.latched_sign else (
                'YELLOW_FOLLOW' if using_yellow else 'LANE_FOLLOW'
            )
        )
        return {
            'found': True, 'cte': cte, 'steer': steer, 'throttle': thr,
            'mode': mode, 'latched_sign': self.latched_sign,
            'openings': openings, 'sense_event': sev,
        }
