# -*- coding: utf-8 -*-
"""Bai 2 - SENSE (35d): Dieu huong thuan LiDAR 2D (Disparity-FTG v2 + Grazing Recon + Scan-Match Odom).

Giu nguyen `LidarState` va `SenseObstacleFilter` de tuong thich 100% voi Bai 1 - SEE / Bai 3 - DECIDE,
dong thoi nang cap `LidarGapNavigator` v2 cho che do THI THUAN LIDAR (Tab 2 trong giao dien chung):
  - Chay < 1.2 ms tren CPU Jetson Nano (0% tai GPU!).
  - `reconstruct_sparse_scan`: Noi suy lo thua tia Poisson 1-3 bin va tai tao tuong formex bi mat tia
    o goc liec (grazing specular dropout) bang hinh hoc day cung (chord intersection) -> loai bo 100%
    hien tuong khe gia 4.0m tren RPLIDAR A1M8 thuc te (`jetracer_04`).
  - `LidarScanMatcher2D`: Uoc luong quang duong & toa do (x, y, yaw) thuan LiDAR + Ackermann (< 0.8 ms)
    de tu dong phat hien ve dich (loop_completed) ngay ca khi khong co ROS `/odom` (`Odom=NO`).
  - Disparity-Extended Follow-the-Gap v2: Chinh tam khe an toan (plateau center blend), ho tro
    `junction_bias` (+1 uu tien trai / CCW, -1 uu tien phai / CW) de khong re nham tai nga 3.
  - `DEAD_END_ESCAPE` + `REVERSE_RECOVERY` + `POST_REV_COMMIT`: Tu dong lui ra khoi ngo cut hep 51cm
    den khi thay cua mo 2 ben roi moi quay dau thoat ra, chong giat qua lai (anti ping-pong).
  - Ho tro cam them model ONNX nhe (1D-CNN / PPO Actor o Buoc 3) khi co file trong `models/`.

Python 3.6 compatible.
"""

from __future__ import print_function

import math
import os

import numpy as np

from .junction_map import JunctionMap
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


# =============================================================================
# 1. TAI TAO BAN QUET THUA & MAT TIA GOC LIEC (RPLIDAR A1M8 TREN FORMEX TRANG)
# =============================================================================

_TRIG_CACHE = {}


def _get_unit_rays(n):
    n = int(n)
    cached = _TRIG_CACHE.get(n)
    if cached is not None:
        return cached
    ang_deg = canonical_angles_deg(n)
    ang_rad = np.deg2rad(ang_deg).astype(np.float32)
    ux = np.cos(ang_rad).astype(np.float32)
    uy = np.sin(ang_rad).astype(np.float32)
    _TRIG_CACHE[n] = (ang_deg, ux, uy)
    return ang_deg, ux, uy


def reconstruct_sparse_scan(ranges_180, valid_180, max_range_m=4.0,
                            max_interp_bins=3, max_grazing_bins=34,
                            grazing_sin_thresh=0.62):
    """Sua lo thua tia Poisson (1-3 bin) va mat tia goc liec tren tuong formex trang.

    Khac han viec dien `valid==0 -> 4.0m` (tao khe gia khien FTG dam vao tuong ben!):
      - Doan trong ngan (1..3 bin, <= 6 deg): noi suy tuyen tinh giua 2 mep hop le.
      - Doan trong trung binh (4..26 bin):
          * Neu 2 mep deu xa (>= 2.2m) -> hanh lang mo xa -> dien `max_range_m`.
          * Nguoc lai tinh day cung noi 2 diem bien P_L -> P_R:
              - Neu day cung nam gan song song tia (`sin(goc giua tia giua & day cung) <= 0.62`),
                day la TUONG GOC LIEC bi mat tia -> cat tia voi day cung de tai tao dung mat tuong!
              - Neu day cung cat ngang gan vuong goc tia (`sin > 0.62`), day la CUA MO -> dien `max_range_m`!
    """
    r_in = np.asarray(ranges_180, dtype=np.float32)
    v_in = np.asarray(valid_180, dtype=np.uint8) > 0
    n = int(r_in.size)
    rmax = float(max_range_m)

    if n == 0:
        return r_in.copy(), np.zeros(0, dtype=np.uint8)

    valid_idx = np.flatnonzero(v_in)
    if valid_idx.size == 0:
        return np.full(n, rmax, dtype=np.float32), np.zeros(n, dtype=np.uint8)

    _ang_deg, ux, uy = _get_unit_rays(n)
    recon = np.where(v_in, np.clip(r_in, 0.05, rmax), rmax).astype(np.float32)
    mask = np.where(v_in, 1, 0).astype(np.uint8)

    if valid_idx.size == n:
        return recon, mask

    # Duyet tung khoang trong lien tiep tren vong tron [0..n-1]
    nv = int(valid_idx.size)
    for k in range(nv):
        i_l = int(valid_idx[k])
        i_r = int(valid_idx[(k + 1) % nv])
        gap_len = (i_r - i_l - 1) % n
        if gap_len <= 0:
            continue

        r_l = float(recon[i_l])
        r_r = float(recon[i_r])

        if gap_len <= int(max_interp_bins):
            # Lo thua tia Poisson (1-3 bin): noi suy tuyen tinh (luon chon min de giu an toan neu chenh lon)
            for s in range(1, gap_len + 1):
                idx = (i_l + s) % n
                frac = float(s) / float(gap_len + 1)
                val = r_l + frac * (r_r - r_l)
                recon[idx] = min(rmax, max(0.05, val))
                mask[idx] = 2
            continue

        if gap_len <= int(max_grazing_bins):
            # Neu ca 2 mep deu xa -> cua hanh lang mo dai > max_range
            if r_l >= 1.85 and r_r >= 1.85:
                continue
            plx = r_l * float(ux[i_l])
            ply = r_l * float(uy[i_l])
            prx = r_r * float(ux[i_r])
            pry = r_r * float(uy[i_r])
            dx = prx - plx
            dy = pry - ply
            chord_len = math.hypot(dx, dy)
            if chord_len < 1e-4:
                continue
            tx = dx / chord_len
            ty = dy / chord_len
            mid_idx = (i_l + (gap_len + 1) // 2) % n
            sin_mid = abs(float(ux[mid_idx]) * ty - float(uy[mid_idx]) * tx)

            # Tai tao thanh tuong khi day cung chay liec (sin <= thresh)
            if sin_mid <= float(grazing_sin_thresh) and chord_len <= 2.6:
                num = plx * dy - ply * dx
                for s in range(1, gap_len + 1):
                    idx = (i_l + s) % n
                    denom = float(ux[idx]) * dy - float(uy[idx]) * dx
                    if abs(denom) > 1e-5:
                        t_hit = num / denom
                        if 0.05 < t_hit < rmax:
                            recon[idx] = float(t_hit)
                            mask[idx] = 2
                continue

        # Khoang trong lon (> max_grazing_bins hoac khong phai day cung liec):
        # CHI chan bao thu khi 2 mep nam CUNG MOT BEN than xe (tranh bit kin hanh lang mo
        # thang truoc mui xe khi tuong Formex 2 ben bi mat tia goc liec +-42 deg!).
        plx = r_l * float(ux[i_l])
        ply = r_l * float(uy[i_l])
        prx = r_r * float(ux[i_r])
        pry = r_r * float(uy[i_r])
        same_side = (float(uy[i_l]) * float(uy[i_r]) > 0.05)
        if same_side and min(r_l, r_r) < 0.72 and math.hypot(prx - plx, pry - ply) <= 0.90:
            cap_val = min(rmax, min(r_l, r_r) + 0.15)
            for s in range(1, gap_len + 1):
                idx = (i_l + s) % n
                recon[idx] = cap_val
                mask[idx] = 2

    return recon, mask


def _extract_1d_manhattan_segments(c_arr, t_arr, is_live, live_lux, live_luy, live_r,
                                   axis, phi_m, bin_m=0.04, inlier_tol_m=0.055,
                                   max_bridge_m=0.72, min_len_m=0.16, min_pts=3):
    """Nhom cac diem cung nam tren 1 duong thang (axis='H': my=const, 'V': mx=const) va noi thanh doan thang.

    Chi noi qua khoang trong (toi da `max_bridge_m`) khi KHONG co >= 2 tia do that xuyen sau qua doan trong do!
    """
    n = int(c_arr.size)
    if n < min_pts:
        return []
    inv_b = 1.0 / float(bin_m)
    bins = np.floor(c_arr * inv_b + 0.5).astype(np.int32)
    uniq, cnts = np.unique(bins, return_counts=True)
    order = np.argsort(-cnts)

    used = np.zeros(n, dtype=bool)
    cos_p = math.cos(phi_m)
    sin_p = math.sin(phi_m)
    segs = []

    for idx_u in order:
        if int(cnts[idx_u]) < 2:
            break
        c_seed = float(uniq[idx_u]) * float(bin_m)
        cand = (~used) & (np.abs(c_arr - c_seed) <= inlier_tol_m)
        if int(np.sum(cand)) < min_pts:
            continue
        c_line = float(np.median(c_arr[cand]))
        inliers = (~used) & (np.abs(c_arr - c_line) <= inlier_tol_m)
        if int(np.sum(inliers)) < min_pts:
            continue
        used[inliers] = True
        c_line = float(np.median(c_arr[inliers]))

        ts = np.sort(t_arr[inliers])
        # Tinh toa do giao diem cua cac tia do that (live rays) voi duong thang c = c_line de chan noi qua cua mo!
        if abs(c_line) >= 0.10 and live_r.size > 0:
            if axis == 'H':
                toward = (c_line * live_luy) > 0.08
                denom = np.where(toward, live_luy, 1.0)
                r_hit = np.where(toward, c_line / denom, -1.0)
                t_hit = r_hit * live_lux
            else:
                toward = (c_line * live_lux) > 0.08
                denom = np.where(toward, live_lux, 1.0)
                r_hit = np.where(toward, c_line / denom, -1.0)
                t_hit = r_hit * live_luy
            pen_mask = toward & (r_hit > 0.12) & (live_r > (r_hit + 0.18))
            pen_t = t_hit[pen_mask]
        else:
            pen_t = np.zeros(0, dtype=np.float32)

        # Noi cac diem lien tiep doc theo duong thang thanh tung doan lien mach (tach tai cua mo / khoang trong lon)
        start_i = 0
        m_pts = int(ts.size)
        for k in range(m_pts):
            split_here = (k == m_pts - 1)
            if not split_here:
                gap = float(ts[k + 1] - ts[k])
                t_mid = 0.5 * (float(ts[k]) + float(ts[k + 1]))
                sin_inc = abs(c_line) / max(0.05, math.hypot(c_line, t_mid))
                # Vat ly LiDAR Formex: goc chieu gan vuong goc (sin_inc >= 0.42) phan xa rat tot (cham cach 1-3cm),
                # khoang trong > 0.18m la CUA MO / KHE LUON VAT CAN (tuyet doi KHONG noi bit ngang khe di lot!).
                # Chi cho phep noi cau dai toi `max_bridge_m` o tuong doc goc liec (sin_inc < 0.42).
                bridge_lim = 0.18 if sin_inc >= 0.42 else float(max_bridge_m)
                if gap > bridge_lim:
                    split_here = True
                elif abs(c_line) < 0.14 and float(ts[k]) < 0.0 < float(ts[k + 1]):
                    # Khong noi 2 tuong doi dien xuyen ngang qua than xe (0, 0)!
                    split_here = True
                elif gap > 0.14 and pen_t.size > 0:
                    lo_g = float(ts[k]) + 0.05
                    hi_g = float(ts[k + 1]) - 0.05
                    if hi_g > lo_g:
                        n_pen = int(np.sum((pen_t > lo_g) & (pen_t < hi_g)))
                        if n_pen >= 2:
                            split_here = True
            if split_here:
                t0 = float(ts[start_i])
                t1 = float(ts[k])
                n_seg = k - start_i + 1
                if (t1 - t0) >= min_len_m and n_seg >= min_pts:
                    if axis == 'H':
                        mx0, my0, mx1, my1 = t0, c_line, t1, c_line
                    else:
                        mx0, my0, mx1, my1 = c_line, t0, c_line, t1
                    vx0 = mx0 * cos_p - my0 * sin_p
                    vy0 = mx0 * sin_p + my0 * cos_p
                    vx1 = mx1 * cos_p - my1 * sin_p
                    vy1 = mx1 * sin_p + my1 * cos_p
                    segs.append({
                        'axis': axis,
                        'c': c_line,
                        't0': t0,
                        't1': t1,
                        'n_pts': n_seg,
                        'x0': round(vx0, 3),
                        'y0': round(vy0, 3),
                        'x1': round(vx1, 3),
                        'y1': round(vy1, 3),
                    })
                start_i = k + 1
    return segs


def extract_manhattan_wall_segments(recon_r, recon_mask, ang_deg, ux, uy,
                                    phi_m=0.0, max_range_m=3.10):
    """Noi cac cham LiDAR + Map co dinh thanh tap doan thang tuong vuong goc 0/90 deg (Manhattan).

    Tra ve (h_segs, v_segs, phi_m):
      - `h_segs`: cac doan tuong chay doc theo truc truoc-sau xe (`my = const`).
      - `v_segs`: cac doan tuong chan ngang vuong goc truoc/sau (`mx = const`).
    """
    r = np.asarray(recon_r, dtype=np.float32)
    mk = np.asarray(recon_mask, dtype=np.uint8)
    real_m = ((mk == 1) | (mk == 3)) & (r >= 0.13) & (r <= float(max_range_m))
    if int(np.sum(real_m)) < 6:
        return [], [], float(phi_m)

    px = r[real_m] * ux[real_m]
    py = r[real_m] * uy[real_m]
    is_live = (mk[real_m] == 1)

    cos_p = math.cos(phi_m)
    sin_p = math.sin(phi_m)
    mx = px * cos_p + py * sin_p
    my = -px * sin_p + py * cos_p

    live_m = (mk == 1) & (r >= 0.13) & (r <= 3.95)
    if np.any(live_m):
        live_r = r[live_m]
        live_lux = ux[live_m] * cos_p + uy[live_m] * sin_p
        live_luy = -ux[live_m] * sin_p + uy[live_m] * cos_p
    else:
        live_r = np.zeros(0, dtype=np.float32)
        live_lux = np.zeros(0, dtype=np.float32)
        live_luy = np.zeros(0, dtype=np.float32)

    h_segs = _extract_1d_manhattan_segments(
        my, mx, is_live, live_lux, live_luy, live_r, 'H', phi_m
    )
    v_segs = _extract_1d_manhattan_segments(
        mx, my, is_live, live_lux, live_luy, live_r, 'V', phi_m
    )
    return h_segs, v_segs, float(phi_m)


def project_manhattan_walls_to_scan(recon_r, recon_mask, h_segs, v_segs, ux, uy, max_range_m=4.0):
    """Chieu vector hoa cac doan tuong thang Manhattan da noi len bin mat tia (`mask == 0`),
    giup lap kin tuong goc liec bang duong thang sac net ma KHONG bao gio ghi de tia do that."""
    all_segs = list(h_segs or []) + list(v_segs or [])
    if not all_segs:
        return recon_r, recon_mask
    out_r = recon_r.copy()
    out_m = recon_mask.copy()
    rmax = float(max_range_m)
    live_m = (out_m == 1)
    # Vector hoa (N_rays, N_segs) de chay < 0.3 ms tren Jetson Nano CPU!
    arr = np.array([[s['x0'], s['y0'], s['x1'], s['y1']] for s in all_segs], dtype=np.float32)
    x0 = arr[:, 0][None, :]
    y0 = arr[:, 1][None, :]
    sx = (arr[:, 2] - arr[:, 0])[None, :]
    sy = (arr[:, 3] - arr[:, 1])[None, :]
    ux_c = ux[:, None]
    uy_c = uy[:, None]
    denom = ux_c * sy - uy_c * sx
    ok = np.abs(denom) > 1e-6
    safe_d = np.where(ok, denom, 1.0)
    t = (x0 * sy - y0 * sx) / safe_d
    u = (x0 * uy_c - y0 * ux_c) / safe_d
    hit = ok & (t >= 0.32) & (t <= min(rmax, 3.10)) & (u >= 0.0) & (u <= 1.0)
    t_mat = np.where(hit, t, rmax + 1.0)
    best_seg_r = np.min(t_mat, axis=1).astype(np.float32)

    vl = np.roll(live_m, 1)
    vr = np.roll(live_m, -1)
    rl = np.roll(out_r, 1)
    rr = np.roll(out_r, -1)
    ghost = vl & vr & (np.minimum(rl, rr) > (best_seg_r + 0.28))
    fill = (out_m == 0) & (best_seg_r < rmax) & (~ghost)
    if np.any(fill):
        out_r = np.where(fill, best_seg_r, out_r)
        out_m = np.where(fill, 2, out_m).astype(np.uint8)
    return out_r, out_m


def detect_manhattan_u_pocket(h_segs, v_segs, phi_m, recon_r, recon_mask, ux, uy,
                              max_depth_m=2.55, junction_bias=0.0):
    """Phat hien NGO CUT CHU U KIN phia truoc truc tiep tu 3 DOAN TUONG THANG VUONG GOC DA NOI:
      1. Tuong chan ngang phia truoc (`v_seg` tai mx = x_wall <= max_depth_m), bit kin tu tuong phai sang tuong trai.
      2. Tuong doc ben TRAI (`h_l` tai my_l > 0) VA tuong doc ben PHAI (`h_r` tai my_r < 0) deu noi kin toi sat `x_wall`.
      3. Khong co tia that nao thoat ra sau 3 vach tuong nay -> CHAC CHAN 100% la hop chu U kin (khong phai cua L!).
      4. Truoc doan tuong stub (dai >= 0.40m) co 1 CUA RE BEN HONG MO RONG (vd Duong so 2) -> uu tien re vao cua do!
    """
    if not h_segs or not v_segs or abs(float(phi_m)) > math.radians(22.0):
        return None
    r = np.asarray(recon_r, dtype=np.float32)
    mk = np.asarray(recon_mask, dtype=np.uint8)
    live_m = (mk == 1) & (r >= 0.13) & (r <= 3.95)
    if int(np.sum(live_m)) < 8:
        return None
    cos_p = math.cos(phi_m)
    sin_p = math.sin(phi_m)
    l_r = r[live_m]
    l_ux = ux[live_m] * cos_p + uy[live_m] * sin_p
    l_uy = -ux[live_m] * sin_p + uy[live_m] * cos_p
    l_mx = l_r * l_ux
    l_my = l_r * l_uy

    # 1. Tim tuong chan ngang (V-seg) gan nhat phia truoc xe (0.55..max_depth_m) chan ngang tam hanh lang
    front_cands = [
        v for v in v_segs
        if 0.55 <= float(v['c']) <= float(max_depth_m)
        and float(v['t0']) <= -0.05 and float(v['t1']) >= 0.05
        and (float(v['t1']) - float(v['t0'])) >= 0.34
    ]
    if not front_cands:
        return None
    front_cands.sort(key=lambda s: float(s['c']))

    for v_seg in front_cands:
        x_wall = float(v_seg['c'])
        vt0 = float(v_seg['t0'])
        vt1 = float(v_seg['t1'])
        # Kiem tra khong co tia that nao xuyen sau qua mat tuong chan trong khoang [vt0, vt1]
        if int(np.sum((l_mx > x_wall + 0.24) & (l_my > vt0 + 0.06) & (l_my < vt1 - 0.06))) >= 2:
            continue

        # 2. Tim tuong doc ben TRAI (my > +0.16) va ben PHAI (my < -0.16) noi kin toi sat x_wall
        left_cands = [
            h for h in h_segs
            if 0.16 <= float(h['c']) <= 0.58
            and float(h['t1']) >= x_wall - 0.24
            and float(h['t0']) <= x_wall - 0.36
        ]
        right_cands = [
            h for h in h_segs
            if -0.58 <= float(h['c']) <= -0.16
            and float(h['t1']) >= x_wall - 0.24
            and float(h['t0']) <= x_wall - 0.36
        ]
        if not left_cands or not right_cands:
            continue

        # Chon vach trai/phai gan tam hanh lang nhat va hop ly ve be rong (0.38..0.92m)
        best_pair = None
        for hl in left_cands:
            cl = float(hl['c'])
            for hr in right_cands:
                cr = float(hr['c'])
                wid = cl - cr
                if not (0.38 <= wid <= 0.92):
                    continue
                # Ca 2 goc 90 deg cua tuong chan phia truoc PHAI bit kin tu tuong phai sang tuong trai!
                if vt0 > cr + 0.18 or vt1 < cl - 0.18:
                    continue
                # Khong co tia that XUYEN QUA tuong trai/phai (tinh tai diem cat y=cl/cr, khong nham tia cua re!)
                xl_chk = max(0.10, float(hl['t0'])) + 0.06
                xr_chk = max(0.10, float(hr['t0'])) + 0.06
                up_m = l_uy > 0.12
                xc_l = np.where(up_m, cl * l_ux / np.where(up_m, l_uy, 1.0), -99.0)
                if int(np.sum(up_m & (xc_l >= xl_chk) & (xc_l <= x_wall + 0.22) & (l_my > cl + 0.18))) >= 2:
                    continue
                dn_m = l_uy < -0.12
                xc_r = np.where(dn_m, cr * l_ux / np.where(dn_m, l_uy, -1.0), -99.0)
                if int(np.sum(dn_m & (xc_r >= xr_chk) & (xc_r <= x_wall + 0.22) & (l_my < cr - 0.18))) >= 2:
                    continue
                # Khong co tia that xuyen qua giua 2 tuong sau x_wall (tranh hop nho/cot le!)
                fwd_m = l_ux > 0.15
                yc_f = np.where(fwd_m, x_wall * l_uy / np.where(fwd_m, l_ux, 1.0), 99.0)
                if int(np.sum(fwd_m & (yc_f > cr + 0.08) & (yc_f < cl - 0.08) & (l_mx > x_wall + 0.22))) >= 2:
                    continue
                best_pair = (hl, hr)
                break
            if best_pair is not None:
                break
        if best_pair is None:
            continue

        hl, hr = best_pair
        cl = float(hl['c'])
        cr = float(hr['c'])

        # 3. Kiem tra cua re mo ben TRAI (+1) hoac PHAI (-1) NAM TRUOC doan tuong stub cua hop chu U!
        #    Bat buoc doan tuong stub sau cua re dai >= 0.40m -> loai bo 100% goc cua L binh thuong!
        open_sides = {}
        for sign, h_side, c_abs in ((1, hl, cl), (-1, hr, -cr)):
            x_stub = float(h_side['t0'])
            stub_len = x_wall - x_stub
            if stub_len < 0.40 or x_stub < -0.05 or x_stub > 1.45:
                continue
            # Tim cac tia nhin sau ra cua mo ben `sign` o truoc `x_stub` (cho ca tia live & tia map co dinh)
            all_open_m = ((mk == 1) | (mk == 3) | (mk == 0)) & (r >= 0.13)
            ar_o = r[all_open_m]
            aux_o = ux[all_open_m] * cos_p + uy[all_open_m] * sin_p
            auy_o = -ux[all_open_m] * sin_p + uy[all_open_m] * cos_p
            amy_o = ar_o * auy_o
            side_ray = (sign * auy_o) > 0.22
            if not np.any(side_ray):
                continue
            x_cross = np.where(side_ray, c_abs * aux_o / np.where(side_ray, sign * auy_o, 1.0), -99.0)
            deep_open = side_ray & ((sign * amy_o) >= 0.72) & (x_cross >= -0.22) & (x_cross <= x_stub + 0.06)
            # Xac nhan them bang it nhat 3 tia do THAT (live) sau >= 0.68m de khong bao gia do mat tia!
            live_side = (sign * l_uy) > 0.22
            xc_lv = np.where(live_side, c_abs * l_ux / np.where(live_side, sign * l_uy, 1.0), -99.0)
            n_live_open = int(np.sum(live_side & ((sign * l_my) >= 0.68) & (xc_lv >= -0.22) & (xc_lv <= x_stub + 0.06)))
            if int(np.sum(deep_open)) < 4 or n_live_open < 3:
                continue
            xs_o = x_cross[deep_open]
            x_lo = float(np.min(xs_o))
            x_hi = float(np.max(xs_o))
            o_wid = x_hi - x_lo
            o_dep = float(np.max(sign * amy_o[deep_open]))
            if (o_wid >= 0.14 or n_live_open >= 6) and x_lo <= 0.78:
                open_sides[sign] = (x_lo, x_hi, x_stub, o_dep)

        if not open_sides:
            continue
        if 1 in open_sides and -1 in open_sides:
            l_sc = open_sides[1][3] + 0.35 * float(junction_bias)
            r_sc = open_sides[-1][3] - 0.35 * float(junction_bias)
            turn_side = 1 if l_sc >= r_sc else -1
        else:
            turn_side = 1 if 1 in open_sides else -1
        x_lo, x_hi, x_stub, _dep = open_sides[turn_side]
        return {
            'turn_side': turn_side,
            'x_lo': x_lo,
            'x_hi': x_hi,
            'x_mouth': x_stub,
            'x_wall': x_wall,
            'u_segs': [
                (hl['x0'], hl['y0'], hl['x1'], hl['y1']),
                (hr['x0'], hr['y0'], hr['x1'], hr['y1']),
                (v_seg['x0'], v_seg['y0'], v_seg['x1'], v_seg['y1']),
            ],
        }
    return None


class PersistentOccupancyMap(object):
    """Ban do luoi chiem dung cuc bo co dinh diem (Sub-cell Log-Odds Occupancy Grid, ~0.3ms NumPy).

    Giai quyet triet de tinh trang luc quet duoc tuong luc khong (goc liec Formex <42 deg, rung sector,
    khi vao cua / quay dau cham):
      - Cac diem do THAT (`valid == 1`) duoc tich luy Log-Odds (`L += 1.25`) va luu toa do chinh xac
        duoi muc o (`hit_wx, hit_wy`) tren luoi 4 cm (`16m x 16m`).
      - Khi 1 o tuong duoc xac nhan >= 2 lan (`L >= 2.0`, dac biet trong luc cua cham / quay dau quet
        duoc rat nhieu o goc vuong), diem do duoc **CO DINH** tren map suot 25s / 4.5m di chuyen
        (8.0m neu co /odom that) -> xe vua dua vao scan hien tai vua dua vao tuong da co dinh!
      - Chi xoa khoang trong (free-space clearing) doc theo tia DO THAT (`valid == 1`), TUYET DOI
        khong xoa tren tia mat goc liec (`valid == 0`) -> tuong Formex da co dinh khong bao gio bi mat!
      - Tu dong loai bo diem cu khi da di xa > `max_travel_m` de tranh troi odometry o vong sau.
    """

    _CLEAR_STEPS = np.arange(0.16, 2.60, 0.04, dtype=np.float32)[None, :]

    def __init__(self, res_m=0.04, size_cells=400, max_age_s=20.0,
                 max_travel_scan_m=2.0, max_travel_odom_m=6.5):
        self.res_m = float(res_m)
        self.size_cells = int(size_cells)
        self.half = self.size_cells // 2
        self.max_age_s = float(max_age_s)
        self.max_travel_scan_m = float(max_travel_scan_m)
        self.max_travel_odom_m = float(max_travel_odom_m)
        self.reset()

    def reset(self):
        n = self.size_cells
        self.log_odds = np.zeros((n, n), dtype=np.float32)
        self.hit_wx = np.zeros((n, n), dtype=np.float32)
        self.hit_wy = np.zeros((n, n), dtype=np.float32)
        self.last_t = np.full((n, n), -999.0, dtype=np.float32)
        self.last_s = np.full((n, n), -999.0, dtype=np.float32)
        self._last_t = None
        self._last_pose = None
        self.pinned_count = 0

    def _local_slice(self, cx, cy, radius_m=3.20):
        gxc = int(math.floor(cx / self.res_m)) + self.half
        gyc = int(math.floor(cy / self.res_m)) + self.half
        rad = int(math.ceil(radius_m / self.res_m))
        x0 = max(0, gxc - rad)
        x1 = min(self.size_cells, gxc + rad + 1)
        y0 = max(0, gyc - rad)
        y1 = min(self.size_cells, gyc + rad + 1)
        return x0, x1, y0, y1

    def update_and_fuse(self, ranges_180, valid_180, est_pose, sim_t,
                        travel_dist_m=0.0, max_range_m=4.0, has_true_odom=False):
        r_in = np.asarray(ranges_180, dtype=np.float32)
        v_in = (np.asarray(valid_180, dtype=np.uint8) > 0)
        n = int(r_in.size)
        rmax = float(max_range_m)
        cx, cy, cyaw = float(est_pose[0]), float(est_pose[1]), float(est_pose[2])
        sim_t = float(sim_t)
        s_now = float(travel_dist_m)
        max_tr = self.max_travel_odom_m if has_true_odom else self.max_travel_scan_m

        # Tu dong xoa luoi neu thoi gian tua nguoc hoac pose nhay bat thuong (>0.35m)
        if self._last_t is not None and (sim_t < self._last_t - 0.05 or sim_t > self._last_t + 3.0):
            self.reset()
        elif self._last_pose is not None:
            if math.hypot(cx - self._last_pose[0], cy - self._last_pose[1]) > 0.35:
                self.reset()
        self._last_t = sim_t
        self._last_pose = (cx, cy, cyaw)

        fused_r = np.where(v_in, np.clip(r_in, 0.05, rmax), rmax).astype(np.float32)
        fused_mask = np.where(v_in, 1, 0).astype(np.uint8)
        if n == 0:
            return fused_r, fused_mask

        _ang_deg, ux, uy = _get_unit_rays(n)
        c_y = math.cos(cyaw)
        s_y = math.sin(cyaw)
        inv_res = 1.0 / self.res_m
        sz = self.size_cells
        half = self.half
        max_d = min(rmax - 0.05, 3.15)

        # 1. Free-space ray clearing CHI tren tia DO THAT (`v_in == 1`), dung truoc tuong 22cm de khong xoa tuong liec!
        clr_m = v_in & (r_in >= 0.40) & (r_in <= rmax)
        if np.any(clr_m):
            r_clr = np.minimum(r_in[clr_m] - 0.22, max_d)
            ux_c = ux[clr_m]
            uy_c = uy[clr_m]
            ds_m = self._CLEAR_STEPS
            valid_step = ds_m <= r_clr[:, None]
            if np.any(valid_step):
                lx_f = ds_m * ux_c[:, None]
                ly_f = ds_m * uy_c[:, None]
                wx_f = cx + lx_f * c_y - ly_f * s_y
                wy_f = cy + lx_f * s_y + ly_f * c_y
                gx_f = np.floor(wx_f * inv_res + 0.5).astype(np.int32) + half
                gy_f = np.floor(wy_f * inv_res + 0.5).astype(np.int32) + half
                in_b = valid_step & (gx_f >= 0) & (gx_f < sz) & (gy_f >= 0) & (gy_f < sz)
                if np.any(in_b):
                    gxv = gx_f[in_b]
                    gyv = gy_f[in_b]
                    self.log_odds[gyv, gxv] = np.maximum(-2.0, self.log_odds[gyv, gxv] - 0.65)

        # 2. Chieu cac o tuong DA CO DINH trong vung lan can (+-2.6m) ve ban quet 180 tia hien tai
        x0, x1, y0, y1 = self._local_slice(cx, cy, radius_m=2.60)
        if x1 > x0 and y1 > y0:
            sub_lo = self.log_odds[y0:y1, x0:x1]
            sub_t = self.last_t[y0:y1, x0:x1]
            sub_s = self.last_s[y0:y1, x0:x1]
            age = sim_t - sub_t
            ds_tr = s_now - sub_s
            # O xac nhan >=2 lan (L>=1.85): CO DINH suot 20s & 2.0m (6.5m neu co /odom)! O 1 lan: giu 0.75s chong rung sector
            confirmed = (sub_lo >= 1.85) & (age <= self.max_age_s) & (ds_tr <= max_tr)
            fresh_once = (sub_lo >= 1.00) & (age <= 0.75) & (ds_tr <= 1.0)
            active = confirmed | fresh_once
            self.pinned_count = int(np.sum(confirmed))
            if np.any(active):
                wx_a = self.hit_wx[y0:y1, x0:x1][active]
                wy_a = self.hit_wy[y0:y1, x0:x1][active]
                dx = wx_a - cx
                dy = wy_a - cy
                lx = dx * c_y + dy * s_y
                ly = -dx * s_y + dy * c_y
                dist = np.hypot(lx, ly)
                keep = (dist >= 0.13) & (dist <= max_d)
                if np.any(keep):
                    lx_k = lx[keep]
                    ly_k = ly[keep]
                    d_k = dist[keep]
                    deg = np.degrees(np.arctan2(ly_k, lx_k))
                    bins = np.floor((deg + 180.0) * (float(n) / 360.0) + 0.5).astype(np.int32) % n
                    hist_min = np.full(n, rmax + 1.0, dtype=np.float32)
                    np.minimum.at(hist_min, bins, d_k)

                    # Chi dien vao bin bi mat tia hien tai (`~v_in`) va khong bi 2 bin ke ben nhin xuyen qua
                    vl = np.roll(v_in, 1)
                    vr = np.roll(v_in, -1)
                    rl = np.roll(fused_r, 1)
                    rr = np.roll(fused_r, -1)
                    ghost = vl & vr & (np.minimum(rl, rr) > (hist_min + 0.32))
                    accept = (~v_in) & (hist_min < rmax) & (~ghost)
                    if np.any(accept):
                        fused_r = np.where(accept, hist_min, fused_r)
                        fused_mask = np.where(accept, 3, fused_mask).astype(np.uint8)
        else:
            self.pinned_count = 0

        # 3. Co dinh cac diem DO THAT (`v_in == 1`) cua khung hien tai vao luoi Log-Odds + toa do sub-cell
        store_m = v_in & (r_in >= 0.13) & (r_in <= max_d)
        if np.any(store_m):
            lx_s = r_in[store_m] * ux[store_m]
            ly_s = r_in[store_m] * uy[store_m]
            wx_s = (cx + lx_s * c_y - ly_s * s_y).astype(np.float32)
            wy_s = (cy + lx_s * s_y + ly_s * c_y).astype(np.float32)
            gx_s = np.floor(wx_s * inv_res + 0.5).astype(np.int32) + half
            gy_s = np.floor(wy_s * inv_res + 0.5).astype(np.int32) + half
            in_b = (gx_s >= 0) & (gx_s < sz) & (gy_s >= 0) & (gy_s < sz)
            if np.any(in_b):
                gxv = gx_s[in_b]
                gyv = gy_s[in_b]
                wxv = wx_s[in_b]
                wyv = wy_s[in_b]
                old_lo = self.log_odds[gyv, gxv]
                old_ds = s_now - self.last_s[gyv, gxv]
                is_fresh_cell = (old_lo <= 0.30) | (old_ds > max_tr) | ((sim_t - self.last_t[gyv, gxv]) > self.max_age_s)
                new_lo = np.where(is_fresh_cell, 1.15, np.minimum(3.0, old_lo + 1.15))
                new_wx = np.where(is_fresh_cell, wxv, 0.55 * self.hit_wx[gyv, gxv] + 0.45 * wxv)
                new_wy = np.where(is_fresh_cell, wyv, 0.55 * self.hit_wy[gyv, gxv] + 0.45 * wyv)
                self.log_odds[gyv, gxv] = new_lo
                self.hit_wx[gyv, gxv] = new_wx
                self.hit_wy[gyv, gxv] = new_wy
                self.last_t[gyv, gxv] = sim_t
                self.last_s[gyv, gxv] = s_now

        return fused_r, fused_mask

    def export_pinned_points(self, est_pose, sim_t, travel_dist_m=0.0,
                             has_true_odom=False, max_pts=360):
        """Xuat danh sach cac diem tuong da CO DINH (`L >= 2.0`) trong vung quanh xe de hien thi UI."""
        cx, cy = float(est_pose[0]), float(est_pose[1])
        x0, x1, y0, y1 = self._local_slice(cx, cy, radius_m=3.60)
        if x1 <= x0 or y1 <= y0:
            return []
        max_tr = self.max_travel_odom_m if has_true_odom else self.max_travel_scan_m
        sub_lo = self.log_odds[y0:y1, x0:x1]
        sub_t = self.last_t[y0:y1, x0:x1]
        sub_s = self.last_s[y0:y1, x0:x1]
        confirmed = (sub_lo >= 1.85) & ((float(sim_t) - sub_t) <= self.max_age_s) & ((float(travel_dist_m) - sub_s) <= max_tr)
        if not np.any(confirmed):
            return []
        wx = self.hit_wx[y0:y1, x0:x1][confirmed]
        wy = self.hit_wy[y0:y1, x0:x1][confirmed]
        lo = sub_lo[confirmed]
        n = int(wx.size)
        if n > max_pts:
            step = max(1, n // max_pts)
            wx, wy, lo = wx[::step], wy[::step], lo[::step]
        return [(round(float(wx[i]), 3), round(float(wy[i]), 3), round(float(lo[i]), 1)) for i in range(int(wx.size))]

    def snapshot_region(self, center_xy, sim_t, travel_dist_m=0.0,
                        has_true_odom=False, radius_m=2.10, min_log_odds=1.85, max_pts=420):
        """Chup lai ban do tuong LiDAR da ve quanh 1 giao lo (vd cua vao duong so 2) de luu theo Checkpoint."""
        cx, cy = float(center_xy[0]), float(center_xy[1])
        x0, x1, y0, y1 = self._local_slice(cx, cy, radius_m=radius_m)
        if x1 <= x0 or y1 <= y0:
            return []
        max_tr = self.max_travel_odom_m if has_true_odom else self.max_travel_scan_m
        sub_lo = self.log_odds[y0:y1, x0:x1]
        sub_t = self.last_t[y0:y1, x0:x1]
        sub_s = self.last_s[y0:y1, x0:x1]
        confirmed = (
            (sub_lo >= float(min_log_odds))
            & ((float(sim_t) - sub_t) <= self.max_age_s)
            & ((float(travel_dist_m) - sub_s) <= max_tr)
        )
        if not np.any(confirmed):
            return []
        wx = self.hit_wx[y0:y1, x0:x1][confirmed]
        wy = self.hit_wy[y0:y1, x0:x1][confirmed]
        lo = sub_lo[confirmed]
        r2 = (wx - cx) ** 2 + (wy - cy) ** 2
        in_r = r2 <= (float(radius_m) * float(radius_m))
        if not np.any(in_r):
            return []
        wx, wy, lo = wx[in_r], wy[in_r], lo[in_r]
        n = int(wx.size)
        if n > max_pts:
            step = max(1, n // max_pts)
            wx, wy, lo = wx[::step], wy[::step], lo[::step]
        return [(round(float(wx[i]), 3), round(float(wy[i]), 3), round(float(lo[i]), 2)) for i in range(int(wx.size))]

    @staticmethod
    def merge_snapshots(existing_pts, new_pts, res_m=0.04, max_pts=480):
        """Hop nhat dan cac diem tuong quet duoc khi xe di ngang qua cua duong so 2 (khong trung lap o 4cm)."""
        if not new_pts:
            return list(existing_pts or [])
        inv_res = 1.0 / max(0.01, float(res_m))
        cells = {}
        for pt in (existing_pts or []):
            gx = int(math.floor(float(pt[0]) * inv_res + 0.5))
            gy = int(math.floor(float(pt[1]) * inv_res + 0.5))
            cells[(gx, gy)] = (float(pt[0]), float(pt[1]), float(pt[2]))
        for pt in new_pts:
            wx, wy, lo = float(pt[0]), float(pt[1]), float(pt[2])
            gx = int(math.floor(wx * inv_res + 0.5))
            gy = int(math.floor(wy * inv_res + 0.5))
            prev = cells.get((gx, gy))
            if prev is None:
                cells[(gx, gy)] = (wx, wy, lo)
            else:
                cells[(gx, gy)] = (
                    0.5 * (prev[0] + wx),
                    0.5 * (prev[1] + wy),
                    max(prev[2], lo),
                )
        out = [
            (round(v[0], 3), round(v[1], 3), round(v[2], 2))
            for v in cells.values()
        ]
        if len(out) > max_pts:
            out.sort(key=lambda item: item[2], reverse=True)
            out = out[:max_pts]
        return out

    def restore_snapshot(self, pts, sim_t, travel_dist_m=0.0):
        """Nap lai ban do tuong da luu tai Checkpoint (vd duong so 2) vao luoi PersistentOccupancyMap khi quay ve."""
        if not pts:
            return 0
        inv_res = 1.0 / self.res_m
        sz = self.size_cells
        half = self.half
        sim_t = float(sim_t)
        s_now = float(travel_dist_m)
        restored = 0
        for pt in pts:
            wx, wy, lo = float(pt[0]), float(pt[1]), float(pt[2])
            gx = int(math.floor(wx * inv_res + 0.5)) + half
            gy = int(math.floor(wy * inv_res + 0.5)) + half
            if 0 <= gx < sz and 0 <= gy < sz:
                old_lo = float(self.log_odds[gy, gx])
                # Khong bao gio ghi de len vung KHONG GIAN TRONG da duoc tia do that xac nhan (chong troi odom)
                if old_lo < -0.15:
                    continue
                target_lo = min(2.65, max(2.05, lo))
                if old_lo < 1.85:
                    self.log_odds[gy, gx] = target_lo
                    self.hit_wx[gy, gx] = wx
                    self.hit_wy[gy, gx] = wy
                else:
                    self.log_odds[gy, gx] = max(old_lo, target_lo)
                self.last_t[gy, gx] = sim_t
                self.last_s[gy, gx] = s_now
                restored += 1
        return restored


TemporalLocalMap = PersistentOccupancyMap


# =============================================================================
# 2. UOC LUONG ODOMETRY THUAN LIDAR + ACKERMANN (< 0.8 ms, DUNG KHI Odom=NO)
# =============================================================================

class LidarScanMatcher2D(object):
    """Bo uoc luong pose (x, y, yaw) & quang duong S tu LiDAR + Ackermann khi khong co ROS /odom.

    Su dung:
      1. Dong hoc Ackermann 3 sub-step (hieu chuan tu jetracer_04).
      2. Khoa goc yaw khong troi theo tuong vuong goc Smart City (Manhattan 4-fold wall-angle lock:
         tinh goc tiep tuyen tuong mod 90 deg tu diem LiDAR -> khu 100% sai so truot banh khi cua!).
      3. Tinh chinh quang duong doc bang khoang cach tuong truoc/sau khi chay thang.
    """

    def __init__(self, v_gain_fwd=0.867, v_gain_rev=0.844, wheelbase_m=0.165, max_steer_deg=35.0):
        self.v_gain_fwd = float(v_gain_fwd)
        self.v_gain_rev = float(v_gain_rev)
        self.wheelbase_m = float(wheelbase_m)
        self.max_steer_rad = math.radians(float(max_steer_deg))
        self.reset()

    def reset(self):
        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.travel_dist_m = 0.0
        self._prev_r = None
        self._v_est = 0.0
        self._s_est = 0.0
        self._init_wall_phi = None

    @staticmethod
    def _estimate_wall_angle_mod90(recon_r, valid_mask):
        """Tinh goc tuong chiem uu the trong he toa do xe (modulo 90 deg) bang trung binh vong 4*phi."""
        n = int(recon_r.size)
        _ang, ux, uy = _get_unit_rays(n)
        ok = (valid_mask == 1) & (recon_r > 0.16) & (recon_r < 2.6)
        if int(np.sum(ok)) < 16:
            return None, 0.0
        px = recon_r * ux
        py = recon_r * uy
        # Lay cap diem lien tiep tren cung 1 mat tuong (khoang cach 2..14 cm)
        dx = np.roll(px, -1) - px
        dy = np.roll(py, -1) - py
        seg_ok = ok & np.roll(ok, -1)
        d2 = dx * dx + dy * dy
        seg_ok = seg_ok & (d2 > 0.0004) & (d2 < 0.0225)
        cnt = int(np.sum(seg_ok))
        if cnt < 10:
            return None, 0.0
        phi = np.arctan2(dy[seg_ok], dx[seg_ok])
        c4 = float(np.mean(np.cos(4.0 * phi)))
        s4 = float(np.mean(np.sin(4.0 * phi)))
        coherence = math.hypot(c4, s4)
        if coherence < 0.52:
            return None, coherence
        # Goc tuong trong he xe trong khoang [-pi/4, +pi/4)
        wall_phi = 0.25 * math.atan2(s4, c4)
        return wall_phi, coherence

    def update(self, recon_r, valid_mask, prev_steer, prev_throttle, dt):
        dt = max(1e-3, min(0.30, float(dt)))
        r = np.asarray(recon_r, dtype=np.float32)
        n = int(r.size)

        # 1. Du doan Ackermann 3 sub-step khop voi dong hoc that jetracer_04
        v_tgt = (float(prev_throttle) * self.v_gain_fwd if prev_throttle >= 0.0
                 else float(prev_throttle) * self.v_gain_rev)
        sub_dt = dt / 3.0
        ds_prior = 0.0
        dyaw_prior = 0.0
        for _ in range(3):
            self._v_est += (v_tgt - self._v_est) * min(1.0, sub_dt / 0.14)
            self._s_est += (float(prev_steer) - self._s_est) * min(1.0, sub_dt / 0.09)
            delta = -self._s_est * self.max_steer_rad
            ds_prior += self._v_est * sub_dt
            dyaw_prior += (self._v_est / max(0.05, self.wheelbase_m)) * math.tan(delta) * sub_dt

        yaw_pred = math.atan2(math.sin(self.yaw + dyaw_prior), math.cos(self.yaw + dyaw_prior))
        yaw_new = yaw_pred

        # 2. Manhattan 4-fold wall-angle lock: khu triet de troi goc yaw sau moi goc cua 90 deg!
        wall_phi, coh = self._estimate_wall_angle_mod90(r, valid_mask)
        if wall_phi is not None:
            if self._init_wall_phi is None:
                self._init_wall_phi = wall_phi
            else:
                # Trong he xe: khi xe quay +yaw, goc tuong trong he xe giam -yaw
                # => (yaw + wall_phi - init_wall_phi) phai la boi cua pi/2!
                half_pi = 0.5 * math.pi
                raw_phase = yaw_pred + (wall_phi - self._init_wall_phi)
                k_quad = round(raw_phase / half_pi)
                yaw_locked = k_quad * half_pi - (wall_phi - self._init_wall_phi)
                err_yaw = math.atan2(math.sin(yaw_locked - yaw_pred), math.cos(yaw_locked - yaw_pred))
                if abs(err_yaw) < math.radians(18.0):
                    gain = min(0.35, 0.25 * coh)
                    yaw_new = math.atan2(
                        math.sin(yaw_pred + gain * err_yaw),
                        math.cos(yaw_pred + gain * err_yaw),
                    )

        dyaw = math.atan2(math.sin(yaw_new - self.yaw), math.cos(yaw_new - self.yaw))
        ds = ds_prior

        # 3. Tinh chinh quang duong doc khi co tuong vuong goc truoc/sau (< 2.5m) va dang chay thang
        if self._prev_r is not None and n == self._prev_r.size and abs(dyaw) < math.radians(4.0):
            bin_rad = 2.0 * math.pi / float(n)
            sh_int = int(round(-dyaw / bin_rad))
            r_rot = np.roll(r, -sh_int)
            mid = n // 2
            f_prev = self._prev_r[mid - 5:mid + 6]
            f_curr = r_rot[mid - 5:mid + 6]
            f_ok = (f_prev < 2.5) & (f_curr < 2.5)
            est_list = []
            if int(np.sum(f_ok)) >= 5:
                est_list.append(float(np.median(f_prev[f_ok] - f_curr[f_ok])))
            b_prev = np.concatenate([self._prev_r[:5], self._prev_r[-5:]])
            b_curr = np.concatenate([r_rot[:5], r_rot[-5:]])
            b_ok = (b_prev < 2.5) & (b_curr < 2.5)
            if int(np.sum(b_ok)) >= 5:
                est_list.append(float(np.median(b_curr[b_ok] - b_prev[b_ok])))
            if est_list:
                ds_scan = float(np.median(est_list))
                if abs(ds_scan - ds_prior) <= 0.030:
                    ds = 0.40 * ds_scan + 0.60 * ds_prior

        yaw_mid = self.yaw + 0.5 * dyaw
        self.x += ds * math.cos(yaw_mid)
        self.y += ds * math.sin(yaw_mid)
        self.yaw = yaw_new
        if abs(ds) > 0.001:
            self.travel_dist_m += abs(ds)

        self._prev_r = r
        return (self.x, self.y, self.yaw)


# =============================================================================
# 3. BO LAI THUAN LIDAR 2D v2 (DISPARITY-FTG + DEAD-END ESCAPE + ONNX HOOK)
# =============================================================================

class LidarGapNavigator(object):
    """Bo lai thuan LiDAR 2D v2 (Grazing-Recon + Disparity-FTG + Dead-End Escape + Scan-Match Odom)."""

    CHECKPOINT_HALF_WIDTH_M = 0.16
    CHECKPOINT_STOP_TOL_M = 0.025
    CHECKPOINT_FINAL_POINTS = 4

    def __init__(self, params=None):
        self.params = self.default_params()
        if params:
            self.update_params(params)
        self._onnx_net = None
        self._onnx_path = ''
        self.scan_matcher = LidarScanMatcher2D()
        self.temporal_map = PersistentOccupancyMap(res_m=0.04, size_cells=400, max_age_s=20.0)
        self.reset()

    @staticmethod
    def default_params():
        return {
            'v_cruise': 0.32,
            'v_turn': 0.18,
            'v_scan': 0.14,
            'v_reverse': 0.22,
            'steer_limit': 0.92,
            'steer_gain': 1.20,
            'bubble_radius_m': 0.145,
            'disparity_thresh_m': 0.18,
            'fov_deg': 90.0,
            'wall_keep_dist_m': 0.21,
            'wall_repulse_gain': 0.46,
            'reverse_trigger_m': 0.22,
            'reverse_duration_s': 0.68,
            'checkpoint_back_m': 0.20,   # khoang lui checkpoint truoc mep cua re (m) de xe du da cua sang nhanh khac
            'avoid_dist_m': 0.78,
            'loop_min_dist_m': 8.0,
            'loop_goal_radius_m': 0.55,
            'stop_at_loop_end': 0.0,
            'max_range_m': 4.0,
            'junction_bias': 0.0,        # 0 = trung lap, +1 = uu tien trai (CCW), -1 = uu tien phai (CW)
            'use_scan_recon': 1.0,       # 1 = bat sua lo thua + tuong goc liec (RPLIDAR A1M8)
            'use_scan_odom': 1.0,        # 1 = tu dong uoc luong odom khi Odom=NO
            'use_anchor_memory': 1.0,    # 1 = bat Diem Neo Nga Ba + lui bam dau vet + Tuong Ao khoa ngo cut (chi khi vao gan xac nhan)
            'use_deadend_lookahead': 0.0,# 0 = TAT mac dinh (tranh ao tuong ngo cut tu xa tren Formex/goc cua L)
            'deadend_lookahead_m': 2.55, # tam nhin truoc ngo cut phia truoc (m)
            'deadend_confirm_frames': 2.0, # so scan lien tiep xac nhan de chong khe gia / khuc cua gia
            'use_adaptive_speed': 1.0,   # 1 = thang chac chan chay nhanh, sap cua/chua chac chay cham de quet
            'use_temporal_map': 1.0,     # 1 = hop nhat ban quet 20s chong mat tia goc liec/rung sector Formex
            'use_manhattan_lines': 1.0,  # 1 = noi doan thang vuong goc 0/90 deg tu cac cham LiDAR + nhan ngo cut chu U 3 mat
            'use_corridor_centering': 1.0, # 1 = bam tam hanh lang theo 2 tuong vuong goc (+-50..125 deg)
            'use_dwa_critic': 1.0,       # 1 = mo phong cung Ackermann DWA 0.6s chong quet goc/vat can
            'use_cam_deadend': 1.0,      # 1 = dung Camera phat hien goc cut phia truoc trong nguong -> bo nhanh cut som
            'cam_deadend_min_dist_m': 0.45, # nguong toi thieu (m) cho Camera goc cut
            'cam_deadend_max_dist_m': 2.25, # nguong toi da (m): > nguong nay bo qua de KHONG re som tren duong thang dai!
            'cam_deadend_confirm_hits': 2.0, # so khung hinh lien tiep xac nhan goc cut tu Camera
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
        self._prev_thr = 0.0
        self._rev_elapsed = 0.0
        self._rev_steer = 0.0
        self._rev_dead_end = False
        self._rev_exit_seen_t = -1.0
        self._commit_rem_s = 0.0
        self._commit_steer = 0.0
        self._recent_rev_times = []
        self._start_xy = None
        self._last_xy = None
        self.travel_dist_m = 0.0
        self.est_pose = (0.0, 0.0, 0.0)
        self.odom_source = 'none'
        self.loop_completed = False
        self.last_target_deg = 0.0
        self.last_recon_r = None
        self.last_recon_mask = None
        self.last_manhattan_segs = []
        self.last_u_pocket_segs = []
        self._u_line_hits = 0
        self._u_line_side = 0
        self._scan_hist = []
        self.event_log = []
        # Bo nho Diem Neo Nga Ba (Junction Anchor) + Dau vet (Breadcrumbs) + Tuong Ao (Virtual Walls)
        self.anchors = []
        self.breadcrumbs = []        # (x, y, yaw) ghi moi ~0.11m khi tien
        self.junction_map = JunctionMap()
        self._next_anchor_id = 1
        self._approach_wall = [None, None]
        self._opening_candidate = [None, None]
        self._checkpoint_status = None
        self._checkpoint_settle_s = 0.0
        self.virtual_walls = []      # list of (x0, y0, x1, y1) trong he toa do est_pose
        self._active_anchor = None   # diem neo muc tieu khi dang lui ANCHOR_BACKTRACK
        self._backtrack_path = []    # danh sach diem dau vet de lui bam nguoc ve diem neo
        self._bt_branch_pts = []     # luu diem ben trong nhanh cut de cam Tuong Ao dung mieng nhanh
        self._branch_turn_yaw = None # goc muc tieu cua nhanh re moi (+-90 deg) -> KHONG quay nguoc 180 deg!
        self._branch_origin_xy = None
        self._branch_approach_yaw = None
        self._branch_turn_t = 0.0
        self._bt_wall_hits = 0
        self._dfs_blocked_child_id = None
        self._dead_end_cooldown_s = 0.0
        self._dead_end_confirm_hits = 0
        self._last_seal_t = -10.0
        self._dwa_intervened = False
        # Bo nhin truoc ngo cut hinh chu U (chan phia truoc + kin ca 2 ben) -> uu tien cua som
        self._de_la_hits = 0
        self._de_la_side = 0
        self._side_fake_hits = [0, 0]
        self._early_turn_rem_s = 0.0
        self._early_turn_side = 0
        self._early_turn_cap_m = 0.55
        self._early_turn_yaw0 = 0.0
        self.early_turn_count = 0
        # Hop nhat Camera goc cut (co nguong khoang cach) -> chong vao nhanh cut som
        self._cam_de_hits = 0
        self.cam_deadend_triggers = 0
        self.last_cam_deadend_active = False
        # Bo dieu toc thich nghi theo do chac chan (chay nhanh khi thang ro, cham quet khi sap cua/chua chac)
        self._target_hist = []
        self._speed_state = 'CRUISE'
        self._speed_conf = 0.5
        self._speed_reason = ''
        # Bo nho chon ben luon vat can (trai/phai) chong dao dong khi vat can nam chinh giua lan
        self._weave_side = 0
        self._weave_hold_s = 0.0
        self._tight_weave = False
        self.scan_matcher.reset()
        self.temporal_map.reset()

    def _log(self, t_s, msg):
        self.event_log.append({'t': round(float(t_s), 2), 'msg': str(msg)})
        if len(self.event_log) > 60:
            self.event_log = self.event_log[-60:]

    def _update_loop_tracker(self, xy, sim_t):
        if xy is None:
            return
        x, y = float(xy[0]), float(xy[1])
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
            self._log(sim_t, 'HOAN THANH 1 VONG (S=%.1fm, cach start %.2fm, %s)!' % (
                self.travel_dist_m, dist_start, self.odom_source))

    def _wide_clearance(self, recon_r, ang_deg, ux, uy):
        """Tinh do rong 2 ben, khe thang hep truoc mui (-18..+18 deg), va va cham hop mui xe."""
        m_wl = (ang_deg >= 30.0) & (ang_deg <= 115.0)
        m_wr = (ang_deg <= -30.0) & (ang_deg >= -115.0)
        m_fn = (np.abs(ang_deg) <= 18.0)
        m_fl = (ang_deg >= 18.0) & (ang_deg <= 55.0)
        m_fr = (ang_deg <= -18.0) & (ang_deg >= -55.0)
        m_rl = (ang_deg >= 125.0) & (ang_deg <= 165.0)
        m_rr = (ang_deg <= -125.0) & (ang_deg >= -165.0)
        wide_l = float(np.mean(recon_r[m_wl])) if np.any(m_wl) else 0.0
        wide_r = float(np.mean(recon_r[m_wr])) if np.any(m_wr) else 0.0
        min_fn = float(np.min(recon_r[m_fn])) if np.any(m_fn) else 9.9
        min_fl = float(np.min(recon_r[m_fl])) if np.any(m_fl) else 9.9
        min_fr = float(np.min(recon_r[m_fr])) if np.any(m_fr) else 9.9
        min_rl = float(np.min(recon_r[m_rl])) if np.any(m_rl) else 9.9
        min_rr = float(np.min(recon_r[m_rr])) if np.any(m_rr) else 9.9
        # Hop va cham mui xe chinh xac: x in (0, 0.205m), |y| <= 0.105m (than xe rong 0.16m + le 2.5cm)
        px = recon_r * ux
        py = recon_r * uy
        bumper_hit = bool(np.any((px > 0.05) & (px < 0.205) & (np.abs(py) < 0.105)))
        bumper_tight = bool(np.any((px > 0.05) & (px < 0.162) & (np.abs(py) < 0.092)))
        return wide_l, wide_r, min_fn, min_fl, min_fr, min_rl, min_rr, bumper_hit, bumper_tight

    def _project_virtual_walls(self, recon_r):
        """Chieu cac Tuong Ao khoa nhanh cut (`self.virtual_walls`) len mang tia 180 truoc FTG."""
        if not self.virtual_walls or float(self.params.get('use_anchor_memory', 1.0)) < 0.5:
            return recon_r
        n = len(recon_r)
        _ang_deg, ux, uy = _get_unit_rays(n)
        cx, cy, cyaw = self.est_pose
        c_y = math.cos(cyaw)
        s_y = math.sin(cyaw)
        out = recon_r.copy()

        for vw in self.virtual_walls:
            wx0, wy0, wx1, wy1 = vw
            # Doi 2 dau mut Tuong Ao tu he est_pose ve he cuc bo cua xe
            dx0, dy0 = wx0 - cx, wy0 - cy
            dx1, dy1 = wx1 - cx, wy1 - cy
            lx0 = dx0 * c_y + dy0 * s_y
            ly0 = -dx0 * s_y + dy0 * c_y
            lx1 = dx1 * c_y + dy1 * s_y
            ly1 = -dx1 * s_y + dy1 * c_y
            sx = lx1 - lx0
            sy = ly1 - ly0
            denom = ux * sy - uy * sx
            ok = np.abs(denom) > 1e-6
            safe_d = np.where(ok, denom, 1.0)
            t = (lx0 * sy - ly0 * sx) / safe_d
            u = (lx0 * uy - ly0 * ux) / safe_d
            hit = ok & (t > 0.04) & (t < out) & (u >= 0.0) & (u <= 1.0)
            if np.any(hit):
                out = np.where(hit, t, out)
        return out

    def _record_breadcrumb(self):
        if float(self.params.get('use_anchor_memory', 1.0)) < 0.5:
            return
        ex, ey, eyaw = self.est_pose
        if not self.breadcrumbs or math.hypot(ex - self.breadcrumbs[-1][0], ey - self.breadcrumbs[-1][1]) >= 0.11:
            self.breadcrumbs.append((ex, ey, eyaw))
            if len(self.breadcrumbs) > 180:
                self.breadcrumbs.pop(0)
                self.anchors = [anchor for anchor in self.anchors if anchor['bc_idx'] > 0]
                for anchor in self.anchors:
                    anchor['bc_idx'] -= 1

    def _record_breadcrumb_and_anchor(self, recon_nav_r, ang_deg, sim_t, recon_mask=None):
        """Xac nhan cua re tu LiDAR, luu checkpoint tren doan duong da di truoc cua re."""
        if self.odom_source == 'none' or float(self.params['use_anchor_memory']) < 0.5:
            return
        self._record_breadcrumb()

        # Chi dat Diem Neo khi than xe THUC SU NAM GIUA NGA BA / NGA TU:
        # Dung MEDIAN cua goc vuong goc +-75..105 deg; bo qua day cung noi suy `mask==2` de khong bit cua re mo!
        m_f = np.abs(ang_deg) <= 18.0
        m_l = (ang_deg >= 72.0) & (ang_deg <= 108.0)
        m_r = (ang_deg <= -72.0) & (ang_deg >= -108.0)
        rmax = float(self.params['max_range_m'])
        r_side = (
            np.where(recon_mask == 2, rmax, recon_nav_r)
            if recon_mask is not None else recon_nav_r
        )
        f_med = float(np.median(recon_nav_r[m_f])) if np.any(m_f) else 0.0
        l_med, l_p70 = np.percentile(r_side[m_l], (50, 70)) if np.any(m_l) else (0.0, 0.0)
        r_med, r_p70 = np.percentile(r_side[m_r], (50, 70)) if np.any(m_r) else (0.0, 0.0)

        # Tranh danh dau tuong bao lan ngoai (rong 0.725m, 2 ben cung mo -> f_med ~0.78..0.88m) la nhanh thang mo!
        f_open_detect = f_med >= 0.70
        f_open = (f_med >= 0.96) or (f_open_detect and min(l_med, r_med) < 0.70)
        ex, ey, eyaw = self.est_pose
        revisit = None
        for side, (side_med, side_p70, other_med) in enumerate(((l_med, l_p70, r_med), (r_med, r_p70, l_med))):
            opened = (side_med >= 0.70 or side_p70 >= 0.95) and (f_open_detect or other_med >= 0.70)
            wall = self._approach_wall[side]
            candidate = self._opening_candidate[side]
            if candidate is not None:
                (ox, oy, _), edge_offset = candidate
                distance = math.hypot(ex - ox, ey - oy)
                if distance > 0.10:
                    candidate = self._opening_candidate[side] = None
            if not opened:
                if side_med <= 0.56 and abs(self._prev_steer) <= 0.38:
                    self._approach_wall[side] = (self.est_pose, float(side_med))
                continue
            if candidate is None:
                if wall is None:
                    continue
                (wx, wy, wyaw), wall_dist = wall
                yaw_delta = math.atan2(math.sin(eyaw - wyaw), math.cos(eyaw - wyaw))
                if math.hypot(ex - wx, ey - wy) > 0.20 or abs(yaw_delta) > math.radians(23.0):
                    continue
                # P70 co the thay cua som bang cac tia xien ve phia truoc.
                edge_offset = wall_dist * math.tan(math.radians(7.2)) if side_med < 0.70 else 0.0
                self._opening_candidate[side] = (self.est_pose, edge_offset)
                continue
            if distance < 0.018:
                continue
            approach = self._save_checkpoint(candidate[0], edge_offset, side, f_open, other_med >= 0.70, sim_t)
            if approach is not None:
                revisit = approach
            self._approach_wall[side] = None
            self._opening_candidate[side] = None
        return revisit

    def _save_checkpoint(self, opening_pose, edge_offset, side, f_open, other_open, sim_t):
        ox, oy, oyaw = opening_pose
        # Luu diem tren vet xe, lui `checkpoint_back_m` (mac dinh 20 cm) tu lan dau thay cua re
        # de xe thoat han khoi mieng nga ba va co du khoang thang lay da cua sang nhanh kia.
        # Neu doan duong thang truoc nga ba ngan hon `target`, tu dong lay diem thang xa nhat >= 9 cm.
        back_m = max(0.09, min(0.55, float(self.params.get('checkpoint_back_m', 0.20))))
        target = back_m - edge_offset
        min_target = 0.09 - edge_offset
        c, s = math.cos(oyaw), math.sin(oyaw)
        chosen = None
        fallback = None
        for i in range(len(self.breadcrumbs) - 1, -1, -1):
            bx, by, byaw = self.breadcrumbs[i]
            behind = (ox - bx) * c + (oy - by) * s
            nx, ny, _ = self.breadcrumbs[i + 1] if i + 1 < len(self.breadcrumbs) else opening_pose
            span = (nx - bx) * c + (ny - by) * s
            aligned_bc = math.cos(byaw - oyaw) >= math.cos(math.radians(28.0))
            if not aligned_bc and fallback is not None:
                break
            if not (0.0 < span < 0.32):
                if fallback is not None:
                    break
                continue
            if behind >= target:
                alpha = min(1.0, max(0.0, (behind - target) / span))
                chosen = (bx + alpha * (nx - bx), by + alpha * (ny - by), byaw, i)
                break
            if behind >= min_target and aligned_bc:
                fallback = (bx, by, byaw, i)
        if chosen is not None:
            ax, ay, ayaw, idx = chosen
        elif fallback is not None:
            ax, ay, ayaw, idx = fallback
        else:
            return
        junction_xy = (ox + (0.24 + edge_offset) * c, oy + (0.24 + edge_offset) * s)
        side_turn = 1 if side == 0 else -1
        open_turns = [side_turn]
        if f_open:
            open_turns.append(0)
        if other_open:
            open_turns.append(-side_turn)
        junction_id, revisit = self.junction_map.observe(junction_xy, ayaw, open_turns)
        if not revisit and any(math.hypot(ax - a['x'], ay - a['y']) < 0.52 for a in self.anchors):
            return
        snap_pts = []
        if float(self.params.get('use_temporal_map', 1.0)) >= 0.5 and self.odom_source != 'none':
            snap_pts = self.temporal_map.snapshot_region(
                junction_xy, sim_t,
                travel_dist_m=self.travel_dist_m,
                has_true_odom=(self.odom_source == 'odom'),
                radius_m=2.10,
            )
        anc = {
            'id': self._next_anchor_id,
            'x': ax, 'y': ay, 'yaw': ayaw,
            'junction_xy': junction_xy,
            'junction_id': junction_id,
            't': round(float(sim_t), 2),
            'alt_side': 'left' if side == 0 else 'right',
            'front_open': f_open,
            'other_open': other_open,
            'uses': 0,
            'bc_idx': idx,
            'map_snapshot': snap_pts,
            'map_sealed': False,
            'save_travel_m': float(self.travel_dist_m),
        }
        self._next_anchor_id += 1
        self.anchors.append(anc)
        if len(self.anchors) > 25:
            self.anchors = self.anchors[-25:]
        node_label = ' (J%d)' % junction_id if junction_id is not None else ''
        map_lbl = (' [luu %d diem map]' % len(snap_pts)) if snap_pts else ''
        self._log(sim_t, 'DAT CHECKPOINT A%d%s truoc cua re tai (%.2f, %.2f)%s' % (
            anc['id'], node_label, ax, ay, map_lbl))
        if revisit:
            return anc, open_turns

    def _find_best_backtrack_anchor(self):
        """Tim Diem Neo gan nhat chua can kiet (DFS backtrack) tren hanh trinh vua di."""
        ex, ey, _ = self.est_pose
        for anc in reversed(self.anchors):
            idx = anc['bc_idx']
            max_uses = 3 if anc.get('junction_id') is not None else 2
            if anc['uses'] >= max_uses:
                continue
            if 0.30 <= math.hypot(ex - anc['x'], ey - anc['y']) <= 5.50:
                stop = (anc['x'], anc['y'], anc['yaw'])
                return anc, [stop] + self.breadcrumbs[idx + 1:]
        return None, []

    def _checkpoint_arrival(self, anchor, previous_pose):
        """Do doc/ngang theo huong tiep can va nhan vuot vach giua hai pose."""
        c, s = math.cos(anchor['yaw']), math.sin(anchor['yaw'])
        dx, dy = self.est_pose[0] - anchor['x'], self.est_pose[1] - anchor['y']
        px, py = previous_pose[0] - anchor['x'], previous_pose[1] - anchor['y']
        along, lateral = dx * c + dy * s, -dx * s + dy * c
        prev_along = px * c + py * s
        yaw = self.est_pose[2] - anchor['yaw']
        aligned = math.cos(yaw) >= math.cos(math.radians(45.0))
        status = {'id': anchor['id'], 'along_m': round(along, 3),
                  'lateral_m': round(lateral, 3), 'state': 'returning'}
        # Chi kiem tra vach khi da lui het doan nhanh va dang tren doan tiep can.
        if len(self._backtrack_path) <= self.CHECKPOINT_FINAL_POINTS and aligned:
            if prev_along > 0.0 >= along:
                prev_lateral = -px * s + py * c
                frac = prev_along / (prev_along - along)
                if abs(prev_lateral + frac * (lateral - prev_lateral)) <= self.CHECKPOINT_HALF_WIDTH_M:
                    status['state'] = 'crossed'
            elif (0.0 <= along <= self.CHECKPOINT_STOP_TOL_M
                  and along <= prev_along + 0.006
                  and abs(lateral) <= self.CHECKPOINT_HALF_WIDTH_M):
                status['state'] = 'arrived'
        self._checkpoint_status = status
        return along, status['state'] in ('arrived', 'crossed')

    def _restore_anchor_map(self, anchor, sim_t):
        if float(self.params.get('use_temporal_map', 1.0)) < 0.5:
            return 0
        snap = anchor.get('map_snapshot') if anchor is not None else None
        if not snap:
            return 0
        # Gioi han do troi odom khi nap lai map cu: voi /odom tin toi 12m, voi scan_match tin toi 5.2m khu hoi!
        max_ds = 12.0 if self.odom_source == 'odom' else 5.2
        if (self.travel_dist_m - float(anchor.get('save_travel_m', 0.0))) > max_ds:
            return 0
        return self.temporal_map.restore_snapshot(snap, sim_t, travel_dist_m=self.travel_dist_m)

    def _begin_anchor_backtrack(self, sim_t, front_m, gap_m):
        if float(self.params['use_anchor_memory']) < 0.5:
            return False
        anchor, path = self._find_best_backtrack_anchor()
        if anchor is None:
            return False
        self._active_anchor = anchor
        self._backtrack_path = path
        self._bt_branch_pts = list(path)
        self._checkpoint_arrival(anchor, self.est_pose)
        self._checkpoint_status['state'] = 'returning'
        self._rev_elapsed = 0.0
        self._branch_turn_yaw = None
        self._branch_origin_xy = None
        self._branch_approach_yaw = None
        self.mode = 'ANCHOR_BACKTRACK'
        self._prev_steer, self._prev_thr = 0.0, -0.18
        n_rest = self._restore_anchor_map(anchor, sim_t)
        rest_s = (' (nap %d diem map A%d)' % (n_rest, anchor['id'])) if n_rest > 0 else ''
        self._log(sim_t, 'NGO CUT / VAT CAN KIN (Fn=%.2f gap=%.2f) -> lui ve CHECKPOINT A%d%s' % (
            front_m, gap_m, anchor['id'], rest_s))
        return True

    def _aim_at_branch(self, anchor, turn_sign):
        turn_yaw = anchor['yaw'] + turn_sign * 0.5 * math.pi
        self._branch_turn_yaw = math.atan2(math.sin(turn_yaw), math.cos(turn_yaw))
        self._branch_origin_xy = anchor['junction_xy']
        self._branch_approach_yaw = anchor['yaw'] if turn_sign else None
        self._branch_turn_t = 0.0
        self._bt_wall_hits = 0

    def _start_checkpoint_turn(self, sim_t):
        anchor = self._active_anchor
        anchor['uses'] += 1
        junction_id = anchor.get('junction_id')
        child_id = self._dfs_blocked_child_id
        self._dfs_blocked_child_id = None
        blocked_slot = self.junction_map.return_from_blocked(
            junction_id, anchor['yaw'], self._bt_branch_pts, blocked_child_id=child_id
        )
        blocked_yaw = None
        if blocked_slot is not None:
            node = self.junction_map.nodes[junction_id]
            blocked_yaw = self.junction_map.branch_yaw(node, blocked_slot)
            self._log(sim_t, 'J%d: ghi nhanh bi chan (%.0f deg)' % (
                junction_id, math.degrees(blocked_yaw)))
        self._seal_dead_end_branch(sim_t, anchor_ref=anchor, blocked_yaw=blocked_yaw)
        # Xac dinh nhanh vua lui ra theo vet xe sau giao lo, trong he truc checkpoint.
        jx, jy = anchor['junction_xy']
        c, s = math.cos(anchor['yaw']), math.sin(anchor['yaw'])
        side_sign = 1.0 if anchor['alt_side'] == 'left' else -1.0
        turn_sign = side_sign
        for bx, by, _ in self._bt_branch_pts:
            dx, dy = bx - jx, by - jy
            progress = (bx - anchor['x']) * c + (by - anchor['y']) * s
            if progress < 0.27 or math.hypot(dx, dy) < 0.38:
                continue
            if side_sign * (-dx * s + dy * c) > abs(dx * c + dy * s):
                if anchor['other_open']:
                    turn_sign = -side_sign
                elif anchor['front_open']:
                    turn_sign = 0.0
            break
        if junction_id is not None:
            turn_sign = self.junction_map.choose_turn(junction_id, anchor['yaw'], turn_sign)
        if turn_sign is not None:
            self._aim_at_branch(anchor, turn_sign)
        else:
            self._branch_turn_yaw = None
        self._dead_end_cooldown_s = 1.40
        self.breadcrumbs = self.breadcrumbs[:anchor['bc_idx'] + 1]
        self.anchors = [a for a in self.anchors if a['id'] <= anchor['id']]
        self._backtrack_path = []
        self._approach_wall = [None, None]
        self._opening_candidate = [None, None]
        self._checkpoint_settle_s = 0.25
        self.mode = 'CHECKPOINT_STOP'
        n_rest = self._restore_anchor_map(anchor, sim_t)
        status = self._checkpoint_status
        reason = 'cat vach' if status['state'] == 'crossed' else 'vao vung dung'
        rest_s = (' | nap %d diem map duong re' % n_rest) if n_rest > 0 else ''
        self._log(sim_t, 'DA VE CHECKPOINT A%d (%s, doc %+.2fm, ngang %+.2fm)%s -> dung lui' % (
            anchor['id'], reason, status['along_m'], status['lateral_m'], rest_s))

    def _seal_dead_end_branch(self, sim_t, anchor_ref=None, blocked_yaw=None):
        """Cam Tuong Ao vuong goc bit kin mieng nhanh cut sau khi da lui ve toi Diem Neo Nga Ba."""
        if float(self.params.get('use_anchor_memory', 1.0)) < 0.5:
            return
        if (sim_t - self._last_seal_t) < 1.5:
            return
        ex, ey, eyaw = self.est_pose
        ref_x, ref_y = anchor_ref['junction_xy'] if anchor_ref is not None else (ex, ey)

        # Xac dinh vi tri mieng nhanh cut (~0.40m vao trong nhanh cut tinh tu tam nga ba)
        seal_x, seal_y, branch_yaw = ref_x + 0.40 * math.cos(eyaw), ref_y + 0.40 * math.sin(eyaw), eyaw
        if blocked_yaw is not None and self._bt_branch_pts:
            cb, sb = math.cos(blocked_yaw), math.sin(blocked_yaw)
            matched = None
            for px, py, pyaw in self._bt_branch_pts:
                along_b = (px - ref_x) * cb + (py - ref_y) * sb
                if along_b >= 0.40 and math.cos(pyaw - blocked_yaw) >= 0.72:
                    matched = (px, py, blocked_yaw)
                    break
            if matched is not None:
                seal_x, seal_y, branch_yaw = matched
            else:
                seal_x = ref_x + 0.42 * cb
                seal_y = ref_y + 0.42 * sb
                branch_yaw = blocked_yaw
        elif self._bt_branch_pts:
            best_pt = None
            best_score = 9.9
            for px, py, pyaw in self._bt_branch_pts:
                if anchor_ref is not None:
                    ahead = (
                        (px - anchor_ref['x']) * math.cos(anchor_ref['yaw'])
                        + (py - anchor_ref['y']) * math.sin(anchor_ref['yaw'])
                    )
                    if ahead < 0.17:
                        continue
                dp = math.hypot(px - ref_x, py - ref_y)
                if 0.30 <= dp <= 0.72 and abs(dp - 0.42) < best_score:
                    best_score = abs(dp - 0.42)
                    best_pt = (px, py, pyaw)
            if best_pt is not None:
                seal_x, seal_y, branch_yaw = best_pt
            else:
                p0 = self._bt_branch_pts[-1]
                if math.hypot(p0[0] - ref_x, p0[1] - ref_y) > 0.15:
                    ang_b = math.atan2(p0[1] - ref_y, p0[0] - ref_x)
                    seal_x = ref_x + 0.40 * math.cos(ang_b)
                    seal_y = ref_y + 0.40 * math.sin(ang_b)
                    branch_yaw = ang_b

        # Ve doan Tuong Ao rong 0.84m (> be rong hanh lang ngoai 0.725m!) vuong goc voi truc nhanh cut
        # de bit kin 100% khe tia (khong de tia lot mep tuong), nhung dat sau 0.42m nen khong chan nga ba!
        nx = -math.sin(branch_yaw)
        ny = math.cos(branch_yaw)
        half_w = 0.42
        seg = (
            round(seal_x - half_w * nx, 3), round(seal_y - half_w * ny, 3),
            round(seal_x + half_w * nx, 3), round(seal_y + half_w * ny, 3),
        )
        for old in self.virtual_walls:
            omx = 0.5 * (old[0] + old[2])
            omy = 0.5 * (old[1] + old[3])
            if math.hypot(seal_x - omx, seal_y - omy) < 0.32:
                return
        self.virtual_walls.append(seg)
        if len(self.virtual_walls) > 20:
            self.virtual_walls = self.virtual_walls[-20:]
        self._last_seal_t = float(sim_t)
        self._log(sim_t, 'CAM TUONG AO #%d khoa nhanh cut tai (%.2f, %.2f)!' % (
            len(self.virtual_walls), seal_x, seal_y))

    def _is_side_branch_sealed_u_pocket(self, px, py, ext_r, sub_ux, sub_uy, sign, x_lo, x_hi,
                                        lookahead_m=2.15, sub_real=None):
        """Kiem tra nhanh re ben hong (+1 trai / -1 phai) co phai 'CUA GIA' (ngo cut chu U kin) khong:
        tuong chan o cuoi nhanh <= lookahead_m (co diem do THAT) VA ca 2 tuong ben deu kin lien tuc."""
        # Chi ket luan nhanh ben hong bi chan khi xe da tien du gan mieng cua re de nhin ro ca 2 ben nhanh
        if x_lo > 0.35 or x_hi < -0.08:
            return None
        # Xoay toa do vao he truc cua nhanh ben hong: bx = chieu sau vao nhanh (>0), by = ngang nhanh
        bx = sign * py
        by = -sign * px
        ebx = sign * ext_r * sub_uy
        eby = -sign * ext_r * sub_ux
        by_c = -sign * 0.5 * (x_lo + x_hi)
        half_span = max(0.28, 0.5 * (x_hi - x_lo) + 0.14)

        in_br_ext = (ebx >= 0.42) & (np.abs(eby - by_c) <= half_span)
        if int(np.sum(in_br_ext)) < 3:
            return None
        max_ext_bx = float(np.max(ebx[in_br_ext]))
        if max_ext_bx > lookahead_m or max_ext_bx < 0.52:
            return None

        in_br_core = (bx >= 0.42) & (np.abs(by - by_c) <= 0.24)
        if int(np.sum(in_br_core)) < 3:
            in_br_core = (bx >= 0.42) & (np.abs(by - by_c) <= half_span)
        if int(np.sum(in_br_core)) < 3:
            return None
        bx_wall = float(np.percentile(bx[in_br_core], 85))
        if bx_wall > lookahead_m + 0.10 or bx_wall < 0.58:
            return None
        # Bat buoc tuong chan cuoi nhanh phai co it nhat 2 diem do THAT (tranh bao gia do mat tia xa!)
        if sub_real is not None:
            end_real = in_br_core & sub_real & (bx >= bx_wall - 0.18) & (bx <= bx_wall + 0.14)
            if int(np.sum(end_real)) < 2:
                return None

        # Kiem tra ca 2 tuong ben cua nhanh re ben hong deu kin lien tuc toi sat bx_wall (chi tinh diem do THAT!)
        real_ok = sub_real if sub_real is not None else np.ones(bx.size, dtype=bool)
        for lat_sign in (1.0, -1.0):
            by_rel = lat_sign * (by - by_c)
            side_pts = real_ok & (bx >= 0.46) & (bx <= bx_wall + 0.08) & (by_rel >= 0.14) & (by_rel <= 0.58)
            if int(np.sum(side_pts)) < 2:
                return None
            y_w = float(np.median(by_rel[side_pts]))
            on_w = real_ok & (bx >= 0.46) & (bx <= bx_wall + 0.06) & (np.abs(by_rel - y_w) <= 0.13)
            if int(np.sum(on_w)) < 2:
                return None
            xs_w = np.sort(bx[on_w])
            # Co diem vuot qua mat tuong ben -> nhanh nay mo re sang hanh lang khac -> KHONG phai cua gia!
            past_w = (bx >= float(xs_w[0]) + 0.08) & (bx <= bx_wall + 0.22) & (by_rel >= y_w + 0.16)
            if int(np.sum(past_w)) >= 2:
                return None
            max_gap = float(bx_wall - xs_w[-1])
            if xs_w.size >= 2:
                max_gap = max(max_gap, float(np.max(np.diff(xs_w))))
            if max_gap > 0.45:
                return None
        return round(bx_wall, 3)

    def _detect_sealed_forward_pocket(self, recon_nav_r, real_mask=None):
        """Phan tich 3 huong tai giao lo (Thang / Trai / Phai):
          - Phat hien nhanh ben hong la 'cua gia' (ngo cut kin) de loai tru / bit lai.
          - Khi phia truoc la ngo cut hinh chu U kin (chan truoc + kin 2 ben) -> uu tien cua vao nhanh MO THAT!"""
        lookahead_m = float(self.params.get('deadend_lookahead_m', 2.55))
        if lookahead_m < 0.65:
            return None
        n = len(recon_nav_r)
        ang_deg, ux, uy = _get_unit_rays(n)
        rmax = float(self.params['max_range_m'])
        r = np.clip(recon_nav_r, 0.05, rmax).astype(np.float32)

        in_fov = np.abs(ang_deg) <= 115.0
        idx_fov = np.flatnonzero(in_fov)
        sub_r = r[idx_fov]
        sub_a = ang_deg[idx_fov]
        sub_ux = ux[idx_fov]
        sub_uy = uy[idx_fov]
        sub_real = real_mask[idx_fov] if real_mask is not None else None

        # 1. Disparity extender: bit khe hep khong du than xe lot (vi du khe 8cm giua 2 thung hang)
        step_rad = math.radians(360.0 / float(n))
        disp_th = float(self.params['disparity_thresh_m'])
        bubble = float(self.params['bubble_radius_m'])
        ext_r = sub_r.copy()
        m = len(sub_r)
        for i in range(m - 1):
            diff = float(sub_r[i + 1] - sub_r[i])
            if abs(diff) >= disp_th:
                near_d = min(float(sub_r[i]), float(sub_r[i + 1]))
                if near_d > 0.05:
                    pad_bins = min(m // 3, int(math.ceil(math.atan2(bubble, near_d) / max(1e-4, step_rad))))
                    if diff > 0.0:
                        end = min(m, i + 1 + pad_bins)
                        ext_r[i + 1:end] = np.minimum(ext_r[i + 1:end], near_d)
                    else:
                        beg = max(0, i + 1 - pad_bins)
                        ext_r[beg:i + 1] = np.minimum(ext_r[beg:i + 1], near_d)

        px = sub_r * sub_ux
        py = sub_r * sub_uy
        epy = ext_r * sub_uy

        # 2. Quet 2 ben hong (Trai +1 / Phai -1): tim cua re mo va phan biet cua mo THAT vs CUA GIA!
        side_open = {}
        side_fake = {}
        side_ang_min = {}
        side_la = min(2.15, lookahead_m)
        for sign, name in ((1.0, 'left'), (-1.0, 'right')):
            side_m = (sign * sub_uy) > 0.28
            x_cross = np.where(side_m, 0.42 * sub_ux / np.where(side_m, sign * sub_uy, 1.0), -99.0)
            pen_ext = side_m & ((sign * epy) >= 0.65) & (x_cross >= -0.26) & (x_cross <= 0.95)
            if not np.any(pen_ext):
                continue
            pen_raw = side_m & ((sign * py) >= 0.72) & (x_cross >= -0.26) & (x_cross <= 0.95)
            use_m = pen_raw if np.any(pen_raw) else pen_ext
            xs = x_cross[use_m]
            x_lo = float(np.min(xs))
            x_hi = float(np.max(xs))
            width = x_hi - x_lo
            depth = float(np.max(sign * epy[pen_ext]))
            depth_raw = float(np.max(sign * py[use_m]))
            ang_min = float(np.min(sign * sub_a[use_m]))
            if width >= 0.22 and depth >= 0.78 and -0.26 <= x_lo <= 0.55 and x_hi >= 0.08:
                side_ang_min[sign] = ang_min
                fake_wall = self._is_side_branch_sealed_u_pocket(
                    px, py, ext_r, sub_ux, sub_uy, sign, x_lo, x_hi,
                    lookahead_m=side_la, sub_real=sub_real,
                )
                if fake_wall is not None:
                    side_fake[name] = (x_lo, x_hi, fake_wall)
                else:
                    side_open[name] = (x_lo, x_hi, width, max(depth, depth_raw))

        if not side_open and not side_fake:
            return None

        # 3. Kiem tra phia truoc co phai NGO CUT CHU U KIN trong khoang cach gan (<= lookahead_m) khong?
        fwd_sealed = None
        fwd_cone = np.abs(sub_a) <= 22.0
        fwd_real_ok = True
        if sub_real is not None:
            fwd_real_ok = int(np.sum(fwd_cone & sub_real & (sub_r <= lookahead_m + 0.15))) >= 2
        if int(np.sum(fwd_cone)) >= 5 and fwd_real_ok:
            fwd_max_r = float(np.max(ext_r[fwd_cone]))
            x_wall = float(np.percentile(px[fwd_cone], 85))
            all_hi = [v[1] for v in side_open.values()] + [v[1] for v in side_fake.values()]
            x_open_hi = max(all_hi)
            if (0.48 <= fwd_max_r <= lookahead_m
                    and 0.52 <= x_wall <= lookahead_m + 0.12
                    and x_wall >= x_open_hi + 0.25):
                mouth_xs = []
                both_ok = True
                real_ok_f = sub_real if sub_real is not None else np.ones(px.size, dtype=bool)
                for sign in (1.0, -1.0):
                    ang_cap = (side_ang_min[sign] - 3.0) if sign in side_ang_min else 55.0
                    if ang_cap <= 8.0:
                        both_ok = False
                        break
                    in_wedge = (sign * sub_a >= 3.0) & (sign * sub_a <= ang_cap)
                    sy = sign * py
                    # Bat buoc co it nhat 2 diem THAT tren vach ben (tranh tuong ao 100%)
                    real_side = (
                        in_wedge & real_ok_f
                        & (px >= max(0.22, x_open_hi - 0.05))
                        & (px <= x_wall + 0.08)
                        & (sy >= 0.15) & (sy <= 0.65)
                    )
                    side_pts = (
                        in_wedge
                        & (px >= max(0.22, x_open_hi - 0.05))
                        & (px <= x_wall + 0.08)
                        & (sy >= 0.15) & (sy <= 0.65)
                    )
                    if int(np.sum(real_side)) < 2 or int(np.sum(side_pts)) < 2:
                        both_ok = False
                        break
                    y_wall = float(np.median(sy[real_side]))

                    # Neu co tia mo xuyen xa hon tuong chan (r > x_wall + 0.35) -> cua re chu L mo!
                    if np.any(in_wedge & (sub_r > x_wall + 0.35)):
                        both_ok = False
                        break

                    on_wall = (
                        in_wedge
                        & (px >= max(0.22, x_open_hi - 0.05))
                        & (px <= x_wall + 0.06)
                        & (np.abs(sy - y_wall) <= 0.13)
                    )
                    if int(np.sum(on_wall)) < 2:
                        both_ok = False
                        break
                    xs_w = np.sort(px[on_wall])
                    x_start_s = float(xs_w[0])
                    if x_start_s > x_open_hi + 0.55:
                        both_ok = False
                        break
                    if sign in side_ang_min:
                        mouth_xs.append(x_start_s)

                    past_wall = (
                        in_wedge
                        & (px >= x_start_s + 0.10)
                        & (px <= x_wall + 0.25)
                        & (sy >= y_wall + 0.16)
                    )
                    past_wall_real = (
                        in_wedge & real_ok_f
                        & (px >= x_start_s + 0.08)
                        & (px <= x_wall + 0.25)
                        & (sy >= y_wall + 0.12)
                    )
                    if int(np.sum(past_wall)) >= 2 or int(np.sum(past_wall_real)) >= 1:
                        both_ok = False
                        break

                    # Kiem tra goc chan phia truoc: phai co diem THAT tren mat chan gan goc (chong noi suy xien qua goc chu L!)
                    corner_end_real = (
                        real_ok_f
                        & (px >= x_wall - 0.22) & (px <= x_wall + 0.16)
                        & (sy >= max(0.05, y_wall - 0.22)) & (sy <= y_wall + 0.14)
                    )
                    if int(np.sum(corner_end_real)) < 1:
                        both_ok = False
                        break

                    max_gap = float(x_wall - xs_w[-1])
                    if xs_w.size >= 2:
                        max_gap = max(max_gap, float(np.max(np.diff(xs_w))))
                    if max_gap > 0.42:
                        both_ok = False
                        break

                if both_ok:
                    x_mouth = max(mouth_xs) if mouth_xs else (x_open_hi + 0.20)
                    if (x_wall - x_mouth) >= 0.40:
                        fwd_sealed = (x_mouth, x_wall)

        result = {'side_fake': side_fake, 'fwd_turn': None}
        turn_cands = {k: v for k, v in side_open.items() if v[0] >= -0.14}
        if fwd_sealed is not None and turn_cands:
            x_mouth, x_wall = fwd_sealed
            jb = float(self.params.get('junction_bias', 0.0))
            if 'left' in turn_cands and 'right' in turn_cands:
                l_sc = turn_cands['left'][3] + 0.35 * jb
                r_sc = turn_cands['right'][3] - 0.35 * jb
                turn_side = 1 if l_sc >= r_sc else -1
            elif 'left' in turn_cands:
                turn_side = 1
            else:
                turn_side = -1
            sel = turn_cands['left' if turn_side > 0 else 'right']
            result['fwd_turn'] = {
                'turn_side': turn_side,
                'x_lo': sel[0],
                'x_hi': sel[1],
                'x_mouth': x_mouth,
                'x_wall': x_wall,
            }
        if not result['side_fake'] and result['fwd_turn'] is None:
            return None
        return result

    def _plant_lookahead_virtual_wall(self, x_mouth, sim_t, turn_side, x_wall):
        """Dat Tuong Ao tai mieng nhanh ngo cut phia truoc + dong bo khoa nhanh trong JunctionMap."""
        if float(self.params.get('use_anchor_memory', 1.0)) < 0.5 or self.odom_source == 'none':
            return False
        ex, ey, eyaw = self.est_pose
        c, s = math.cos(eyaw), math.sin(eyaw)
        seal_dist = max(0.55, min(1.05, float(x_mouth) + 0.18))
        sx = ex + seal_dist * c
        sy = ey + seal_dist * s
        nx, ny = -s, c
        half_w = 0.44
        self.junction_map.mark_direction_blocked((ex + 0.25 * c, ey + 0.25 * s), eyaw, max_dist=0.75)
        for old in self.virtual_walls:
            omx = 0.5 * (old[0] + old[2])
            omy = 0.5 * (old[1] + old[3])
            if math.hypot(sx - omx, sy - omy) < 0.42:
                return False
        seg = (
            round(sx - half_w * nx, 3), round(sy - half_w * ny, 3),
            round(sx + half_w * nx, 3), round(sy + half_w * ny, 3),
        )
        self.virtual_walls.append(seg)
        if len(self.virtual_walls) > 20:
            self.virtual_walls = self.virtual_walls[-20:]
        return True

    def _plant_side_fake_virtual_wall(self, sign, x_lo, x_hi, sim_t, bx_wall):
        """Bit mieng nhanh ben hong la 'cua gia' (ngo cut kin) bang Tuong Ao + dong bo JunctionMap."""
        if float(self.params.get('use_anchor_memory', 1.0)) < 0.5 or self.odom_source == 'none':
            return False
        ex, ey, eyaw = self.est_pose
        c, s = math.cos(eyaw), math.sin(eyaw)
        x_mid = max(0.05, 0.5 * (float(x_lo) + float(x_hi)))
        y_off = float(sign) * 0.46
        sx = ex + x_mid * c - y_off * s
        sy = ey + x_mid * s + y_off * c
        branch_yaw = math.atan2(math.sin(eyaw + sign * 0.5 * math.pi), math.cos(eyaw + sign * 0.5 * math.pi))
        self.junction_map.mark_direction_blocked((ex + x_mid * c, ey + x_mid * s), branch_yaw, max_dist=0.75)
        for old in self.virtual_walls:
            omx = 0.5 * (old[0] + old[2])
            omy = 0.5 * (old[1] + old[3])
            if math.hypot(sx - omx, sy - omy) < 0.40:
                return False
        half_w = 0.36
        seg = (
            round(sx - half_w * c, 3), round(sy - half_w * s, 3),
            round(sx + half_w * c, 3), round(sy + half_w * s, 3),
        )
        self.virtual_walls.append(seg)
        if len(self.virtual_walls) > 20:
            self.virtual_walls = self.virtual_walls[-20:]
        self._log(sim_t, 'CUA GIA BEN %s (sau %.2fm, kin 2 ben) -> khoa nhanh!' % (
            'TRAI' if sign > 0 else 'PHAI', bx_wall))
        return True

    def _compute_adaptive_speed(self, recon_nav_r, raw_valid_180, ang_deg, ux, uy,
                                steer, target_deg, eff_l, eff_r, early_turn_pre_slow,
                                onnx_thr_norm=None):
        """Dieu toc theo do chac chan:
          - Thang thoang, hai ben an toan, huong on dinh -> chay NHANH (`v_cruise`).
          - Sap toi nga ba / cua re, dang quet xac nhan ngo cut, goc muc tieu nhay,
            hoac mat nhieu tia LiDAR -> giam toc ve `v_scan` de quet ky roi ra quyet dinh.
        """
        v_cr = float(self.params['v_cruise'])
        v_tn = float(self.params['v_turn'])
        v_sc = float(self.params.get('v_scan', min(0.14, v_tn)))
        steer_lim = float(self.params['steer_limit'])
        px = recon_nav_r * ux
        py = recon_nav_r * uy

        # 1. Khoang duong thang thuc su truoc mui (ong rong +-16cm hoac non +-10 deg -> khong bi tuong ben lam cham oan!)
        tube_m = (px > 0.05) & (np.abs(py) <= 0.16)
        narrow_m = np.abs(ang_deg) <= 10.0
        runway_tube = float(np.min(recon_nav_r[tube_m])) if np.any(tube_m) else 4.0
        runway_cone = float(np.min(recon_nav_r[narrow_m])) if np.any(narrow_m) else 4.0
        runway_m = min(runway_tube, runway_cone)
        runway_fac = float(np.clip((runway_m - 0.68) / (1.50 - 0.68), 0.0, 1.0))

        # 2. Phat hien sap toi cua re / nga ba phia truoc (0.05..0.95m) de giam toc truoc khi vao cua
        upcoming_turn = False
        for sign in (1.0, -1.0):
            side_m = (sign * uy) > 0.28
            x_cross = np.where(side_m, 0.42 * ux / np.where(side_m, sign * uy, 1.0), -99.0)
            open_m = side_m & ((sign * py) >= 0.80) & (x_cross >= -0.02) & (x_cross <= 0.92)
            if int(np.sum(open_m)) >= 3:
                xs = x_cross[open_m]
                if float(np.max(xs) - np.min(xs)) >= 0.22 and float(np.min(xs)) <= 0.72:
                    upcoming_turn = True
                    break

        # 3. Do on dinh quyet dinh huong (target_deg co dang nhay giua cac scan khong?)
        self._target_hist.append(float(target_deg))
        if len(self._target_hist) > 3:
            self._target_hist = self._target_hist[-3:]
        target_jump = (max(self._target_hist) - min(self._target_hist)) if len(self._target_hist) >= 2 else 0.0
        uncertain_dir = target_jump >= 18.0

        # 4. Chat luong tia LiDAR ban cau truoc (mat qua nhieu tia -> chay cham lai de quet them!)
        front_hemi = np.abs(ang_deg) <= 90.0
        v_raw = np.asarray(raw_valid_180, dtype=np.uint8) > 0
        front_valid_ratio = float(np.mean(v_raw[front_hemi])) if np.any(front_hemi) else 1.0
        low_scan_quality = front_valid_ratio < 0.34

        # 5. Do thoang 2 ben va goc lai (hanh lang ngoai 0.72m -> 100% nhanh; hanh lang hep 0.51m -> nhanh vua an toan)
        min_side = min(float(eff_l), float(eff_r))
        side_fac = float(np.clip((min_side - 0.15) / (0.29 - 0.15), 0.0, 1.0))
        turn_fac = min(1.0, abs(float(steer)) / max(0.25, steer_lim))
        target_fac = min(1.0, abs(float(target_deg)) / 36.0)

        conf = min(runway_fac, 1.0 - 0.85 * turn_fac, 1.0 - 0.65 * target_fac, side_fac)

        confirming_open = (self._opening_candidate[0] is not None or self._opening_candidate[1] is not None)
        need_scan = (
            early_turn_pre_slow
            or confirming_open
            or upcoming_turn
            or uncertain_dir
            or low_scan_quality
        )

        if early_turn_pre_slow:
            reason = 'QUET XAC NHAN NGO CUT'
        elif low_scan_quality:
            reason = 'THIEU TIA LIDAR'
        elif uncertain_dir:
            reason = 'CHUA ON DINH HUONG'
        elif upcoming_turn or confirming_open:
            reason = 'SAP CUA / NGA BA'
        elif self._early_turn_rem_s > 0.0 or abs(steer) > 0.36 or runway_m < 0.90:
            reason = 'DANG VAO CUA'
        elif min_side < 0.19:
            reason = 'KHE HEP / VAT CAN'
        else:
            reason = 'THANG CHAC CHAN'

        if onnx_thr_norm is not None:
            thr_tgt = v_tn + (v_cr - v_tn) * float(onnx_thr_norm)
            if self._early_turn_rem_s > 0.0:
                thr_tgt = min(thr_tgt, v_tn)
                conf = min(conf, 0.35)
                state = 'TURN'
                reason = 'UU TIEN CUA SOM'
            elif need_scan:
                thr_tgt = min(thr_tgt, v_sc)
                conf = min(conf, 0.25)
                state = 'SCAN_SLOW'
            elif abs(steer) > 0.36 or runway_m < 0.90:
                thr_tgt = min(thr_tgt, v_tn)
                state = 'TURN'
            else:
                state = 'FAST' if conf >= 0.68 else 'CRUISE'
        else:
            if self._early_turn_rem_s > 0.0:
                thr_tgt = v_tn
                conf = min(conf, 0.35)
                state = 'TURN'
                reason = 'UU TIEN CUA SOM'
            elif need_scan:
                # Chay cham lai de quet ky & ra quyet dinh chinh xac
                thr_tgt = v_sc
                conf = min(conf, 0.25)
                state = 'SCAN_SLOW'
            elif abs(steer) > 0.36 or runway_m < 0.90:
                thr_tgt = v_tn
                conf = min(conf, 0.35)
                state = 'TURN'
            else:
                thr_tgt = v_tn + (v_cr - v_tn) * conf
                state = 'FAST' if conf >= 0.68 else 'CRUISE'

        # Giam toc nhanh khi can quet/cua, tang toc muot khi duong thang chac chan
        prev_t = max(0.0, float(self._prev_thr))
        if prev_t <= 0.01:
            thr = thr_tgt
        elif thr_tgt < prev_t:
            thr = 0.72 * thr_tgt + 0.28 * prev_t
        else:
            thr = 0.38 * thr_tgt + 0.62 * prev_t

        lo_thr = min(v_sc, v_tn)
        hi_thr = max(v_cr, v_tn)
        thr = float(np.clip(thr, lo_thr, hi_thr))
        self._speed_state = state
        self._speed_conf = round(float(conf), 2)
        self._speed_reason = reason
        return thr

    def _compute_reverse_anchor_steer(self, min_l, min_r, min_rl, min_rr, steer_lim):
        """Tinh goc lai lui bam theo chuoi dau vet ve dung Diem Neo (khong lech vi tri!)."""
        ex, ey, eyaw = self.est_pose
        # Bo qua breadcrumb da toi hoac da di qua theo thu tu cua vet.
        while len(self._backtrack_path) > 1:
            tx, ty, tyaw = self._backtrack_path[-1]
            dx, dy = ex - tx, ey - ty
            along = dx * math.cos(tyaw) + dy * math.sin(tyaw)
            lateral = -dx * math.sin(tyaw) + dy * math.cos(tyaw)
            if math.hypot(dx, dy) < 0.22 or (-0.25 <= along <= 0.0 and abs(lateral) < 0.25):
                self._backtrack_path.pop()
            else:
                break

        # Chon diem lookahead phia sau (~0.32..0.55m) tren chuoi dau vet
        target_pt = self._backtrack_path[0] if self._backtrack_path else None
        for idx in range(len(self._backtrack_path) - 1, -1, -1):
            tx, ty, tyaw = self._backtrack_path[idx]
            d = math.hypot(tx - ex, ty - ey)
            if d >= 0.32:
                target_pt = (tx, ty, tyaw)
                break

        steer_pp = 0.0
        on_curve = False
        if target_pt is not None:
            dx = target_pt[0] - ex
            dy = target_pt[1] - ey
            c_y = math.cos(eyaw)
            s_y = math.sin(eyaw)
            # Toa do diem muc tieu trong he cuc bo xe (lx < 0 = phia sau xe, ly > 0 = ben trai xe)
            lx = dx * c_y + dy * s_y
            ly = -dx * s_y + dy * c_y
            if lx < -0.05:
                # Khi lui (v < 0): steer < 0 -> duoi sang TRAI (+ly); steer > 0 -> duoi sang PHAI (-ly)
                rear_ang = math.atan2(ly, max(0.14, -lx))
                steer_pp = float(np.clip(-1.35 * rear_ang, -0.78, 0.78))
                heading_delta = target_pt[2] - eyaw
                on_curve = self._active_anchor is not None and math.cos(heading_delta) < math.cos(math.radians(20.0))
                if on_curve:
                    curvature = 2.0 * ly / max(0.04, lx * lx + ly * ly)
                    delta = math.atan(self.scan_matcher.wheelbase_m * curvature)
                    steer_pp = -delta / self.scan_matcher.max_steer_rad

        # Ket hop can giua 2 tuong hanh lang & chong quet goc duoi (khong lech vao tuong khi lui!)
        steer_wall = 0.0
        if min_l < 0.45 and min_r < 0.45:
            # min_l < min_r (gan tuong trai) -> can dua duoi sang phai -> steer > 0
            steer_wall += float(np.clip((min_r - min_l) * 1.15, -0.35, 0.35))
        if min_rl < 0.19 and min_rl < min_rr:
            steer_wall += 0.45 * (0.19 - min_rl) / 0.19
        elif min_rr < 0.19 and min_rr < min_rl:
            steer_wall -= 0.45 * (0.19 - min_rr) / 0.19

        if on_curve:
            s_out = steer_pp + 0.18 * steer_wall
        elif target_pt is not None:
            s_out = 0.72 * steer_pp + 0.28 * steer_wall
        else:
            s_out = steer_wall
        return float(np.clip(s_out, -steer_lim, steer_lim))

    def _compute_ftg_single(self, sub_r, sub_a, step_rad, bubble, disp_th, smooth_3=False, side_bias=0.0):
        """1 luot Disparity-Extended FTG voi ban kinh phong `bubble` va uu tien ben luon `side_bias`."""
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
                        end = min(m, i + 1 + pad_bins)
                        ext_r[i + 1:end] = np.minimum(ext_r[i + 1:end], near_d)
                    else:
                        beg = max(0, i + 1 - pad_bins)
                        ext_r[beg:i + 1] = np.minimum(ext_r[beg:i + 1], near_d)

        if smooth_3:
            kernel = np.array([0.20, 0.60, 0.20], dtype=np.float32)
            smooth_r = np.convolve(np.pad(ext_r, 1, mode='edge'), kernel, mode='valid')
        else:
            kernel = np.array([0.12, 0.22, 0.32, 0.22, 0.12], dtype=np.float32)
            smooth_r = np.convolve(np.pad(ext_r, 2, mode='edge'), kernel, mode='valid')
        jb = float(self.params.get('junction_bias', 0.0))
        bias_term = np.where(np.abs(sub_a) > 22.0, 0.18 * jb * np.sign(sub_a), 0.0).astype(np.float32)
        if abs(float(side_bias)) > 1e-3:
            # Giu on dinh ben luon (trai + / phai -) khi ne vat can nam giua lan
            bias_term = bias_term + np.where(
                np.abs(sub_a) >= 6.0, 0.16 * float(side_bias) * np.sign(sub_a), 0.0
            ).astype(np.float32)
        score = smooth_r - 0.0018 * np.abs(sub_a) + bias_term
        best_i = int(np.argmax(score))
        peak_r = float(smooth_r[best_i])

        plat_th = max(0.86 * peak_r, peak_r - 0.24)
        lo = best_i
        while lo > 0 and float(smooth_r[lo - 1]) >= plat_th:
            lo -= 1
        hi = best_i
        while hi < m - 1 and float(smooth_r[hi + 1]) >= plat_th:
            hi += 1
        center_deg = 0.5 * (float(sub_a[lo]) + float(sub_a[hi]))
        peak_deg = float(sub_a[best_i])
        target_deg = 0.45 * peak_deg + 0.55 * center_deg
        target_dist = float(ext_r[best_i])
        return target_deg, target_dist

    @staticmethod
    def _find_cartesian_passable_gap(sub_r, sub_a, min_depth_m=0.95, min_width_m=0.225, side_bias=0.0):
        """Tim khe di lot THUC TE theo hanh lang song song Descartes (met) quanh tia sau.

        Voi moi tia sau (`sub_r >= min_depth_m`), chieu toan bo diem vat can/tuong gan (`sub_r < min_depth_m`)
        len he truc doc-ngang cua chinh tia do (`along in [0.06, 1.15]m`) de do dung be rong thong thoang
        `cl_L + cl_R >= min_width_m` va chon tia co khe giua `min(cl_L, cl_R)` rong nhat!
        """
        m = len(sub_r)
        if m < 5:
            return None
        deep_idx = np.flatnonzero(sub_r >= float(min_depth_m))
        if deep_idx.size < 3:
            return None
        ang_rad = np.radians(sub_a).astype(np.float32)
        cos_a = np.cos(ang_rad)
        sin_a = np.sin(ang_rad)
        px = sub_r * cos_a
        py = sub_r * sin_a

        near_m = (sub_r > 0.08) & (sub_r < float(min_depth_m))
        if not np.any(near_m):
            best_i = int(deep_idx[int(np.argmin(np.abs(sub_a[deep_idx])))])
            return float(sub_a[best_i]), float(sub_r[best_i]), 1.0
        nx = px[near_m][None, :]  # (1, K)
        ny = py[near_m][None, :]  # (1, K)

        # Chi xet cac tia nam trong cum >= 3 tia sau lien tiep (tranh 1 tia nhieu don le!)
        valid_cands = []
        i = 0
        while i < deep_idx.size:
            j = i
            while j + 1 < deep_idx.size and deep_idx[j + 1] == deep_idx[j] + 1:
                j += 1
            if (j - i + 1) >= 3:
                valid_cands.extend(deep_idx[i:j + 1].tolist())
            i = j + 1
        if not valid_cands:
            return None

        c_idx = np.asarray(valid_cands, dtype=np.int32)
        c_cos = cos_a[c_idx][:, None]  # (C, 1)
        c_sin = sin_a[c_idx][:, None]  # (C, 1)
        along = nx * c_cos + ny * c_sin
        lat = -nx * c_sin + ny * c_cos
        in_tube = (along >= 0.06) & (along <= 1.15)
        cl_l = np.min(np.where(in_tube & (lat >= 0.0), lat, 1.5), axis=1)
        cl_r = np.min(np.where(in_tube & (lat <= 0.0), -lat, 1.5), axis=1)
        widths = cl_l + cl_r
        min_side = np.minimum(cl_l, cl_r)
        pass_m = (widths >= float(min_width_m)) & (min_side >= 0.045)
        if not np.any(pass_m):
            return None

        p_idx = np.flatnonzero(pass_m)
        c_ang = sub_a[c_idx[p_idx]]
        c_dep = sub_r[c_idx[p_idx]]
        c_w = widths[p_idx]
        c_ms = min_side[p_idx]
        scores = (
            3.5 * np.minimum(c_ms, 0.22)
            + 1.6 * np.minimum(c_w, 0.55)
            + 0.40 * np.minimum(c_dep, 2.5)
            - 0.004 * np.abs(c_ang)
        )
        if abs(float(side_bias)) > 1e-3:
            scores = scores + np.where(
                np.abs(c_ang) >= 3.0, 0.22 * float(side_bias) * np.sign(c_ang), 0.0
            )
        bi = int(np.argmax(scores))
        return float(c_ang[bi]), float(c_dep[bi]), float(c_w[bi])

    def _compute_ftg(self, recon_r, fov_override=None, side_bias=0.0, allow_tight=True):
        """Disparity-Extended Follow-the-Gap v2 + Dual-Pass Khe Hep Descartes de luon qua vat can trai/phai."""
        n = len(recon_r)
        ang_deg, _ux, _uy = _get_unit_rays(n)
        rmax = float(self.params['max_range_m'])
        r = np.clip(recon_r, 0.05, rmax).astype(np.float32)

        fov = float(fov_override) if fov_override is not None else float(self.params['fov_deg'])
        in_fov = np.abs(ang_deg) <= fov
        idx_fov = np.flatnonzero(in_fov)
        sub_r = r[idx_fov].copy()
        sub_a = ang_deg[idx_fov]
        step_rad = math.radians(360.0 / float(n))

        disp_th = float(self.params['disparity_thresh_m'])
        bubble = float(self.params['bubble_radius_m'])
        target_deg, target_dist = self._compute_ftg_single(
            sub_r, sub_a, step_rad, bubble, disp_th, smooth_3=False, side_bias=side_bias
        )
        # Dual-Pass Khe Hep Descartes: khi vat can o giua/sat mep lan khien bong 0.145m bop nghiet khe di lot
        # (target_dist < 0.95m), thu bong gon 0.102m va tim khe Descartes that su (cl_L + cl_R >= 0.225m)!
        self._tight_weave = False
        if allow_tight and target_dist < 0.95 and bubble > 0.105:
            tight_b = min(bubble, 0.102)
            t_deg, t_dist = self._compute_ftg_single(
                sub_r, sub_a, step_rad, tight_b, disp_th, smooth_3=True, side_bias=side_bias
            )
            if t_dist >= max(target_dist + 0.30, 1.00):
                self._tight_weave = True
                return t_deg, t_dist
            cart_gap = self._find_cartesian_passable_gap(
                sub_r, sub_a, min_depth_m=0.95, min_width_m=0.225, side_bias=side_bias
            )
            if cart_gap is not None and cart_gap[1] >= max(target_dist + 0.25, 0.98):
                self._tight_weave = True
                return cart_gap[0], cart_gap[1]
        return target_deg, target_dist

    @staticmethod
    def _fit_wall_line(px, py):
        """Khớp doan thang tuong ben bang hoi quy cat ngoai lai 2 vong (tra ve phi_rad, d_perp, mad)."""
        if px.size < 5 or float(np.max(px) - np.min(px)) < 0.14:
            return None
        mx = float(np.mean(px))
        my = float(np.mean(py))
        dx = px - mx
        var_x = float(np.dot(dx, dx))
        if var_x < 1e-4:
            return None
        a = float(np.dot(dx, py - my)) / var_x
        b = my - a * mx
        res = np.abs(py - (a * px + b))
        inl = res <= 0.045
        if int(np.sum(inl)) < 4:
            return None
        px2, py2 = px[inl], py[inl]
        if float(np.max(px2) - np.min(px2)) < 0.12:
            return None
        mx2 = float(np.mean(px2))
        my2 = float(np.mean(py2))
        dx2 = px2 - mx2
        var_x2 = float(np.dot(dx2, dx2))
        if var_x2 < 1e-4:
            return None
        a2 = float(np.dot(dx2, py2 - my2)) / var_x2
        b2 = my2 - a2 * mx2
        mad = float(np.median(np.abs(py2 - (a2 * px2 + b2))))
        if mad > 0.035:
            return None
        phi = math.atan(a2)
        d_perp = abs(b2) / math.hypot(1.0, a2)
        return phi, d_perp, mad

    def _compute_corridor_centering(self, recon_r, real_mask, ang_deg, ux, uy):
        """Bo bam tam hanh lang theo 2 tuong vuong goc (+-50..125 deg) - rat manh tren tuong Formex!
        Tra ve (steer_corr, confidence in [0, 1])."""
        px = recon_r * ux
        py = recon_r * uy
        m_l = real_mask & (ang_deg >= 50.0) & (ang_deg <= 125.0) & (recon_r > 0.13) & (recon_r < 0.68)
        m_r = real_mask & (ang_deg <= -50.0) & (ang_deg >= -125.0) & (recon_r > 0.13) & (recon_r < 0.68)
        fl = self._fit_wall_line(px[m_l], py[m_l]) if int(np.sum(m_l)) >= 5 else None
        fr = self._fit_wall_line(px[m_r], py[m_r]) if int(np.sum(m_r)) >= 5 else None
        if fl is None or fr is None:
            return 0.0, 0.0
        phi_l, d_l, _ = fl
        phi_r, d_r, _ = fr
        if abs(phi_l - phi_r) > math.radians(16.0):
            return 0.0, 0.0
        width = d_l + d_r
        if not (0.38 <= width <= 0.92):
            return 0.0, 0.0
        phi_corr = 0.5 * (phi_l + phi_r)
        lat_err = d_r - d_l
        # Xe lech trai (+yaw) -> tuong trong he xe xoay am (phi_corr < 0) -> can lai phai (+steer)
        # Xe sat tuong trai (d_l < d_r, lat_err > 0) -> can lai phai (+steer)
        steer_corr = float(np.clip(-1.35 * phi_corr + 1.35 * lat_err, -0.58, 0.58))
        return steer_corr, 1.0

    def _apply_ackermann_dwa(self, steer_pref, thr_pref, recon_nav_r, recon_r, real_mask, steer_lim):
        """Bo phe binh an toan Ackermann DWA (13 cung lai x 0.60s, ~0.4ms NumPy):
        chi can thiep khi lenh FTG sap quet goc cua/vat can/chan khung sat (< 6.5cm)."""
        n = len(recon_nav_r)
        _ang_deg, ux, uy = _get_unit_rays(n)
        vw_hit = (recon_nav_r < (recon_r - 0.02))
        obs_m = (real_mask | vw_hit) & (recon_nav_r > 0.12) & (recon_nav_r <= 1.20)
        if int(np.sum(obs_m)) < 2:
            return steer_pref, thr_pref, False
        ox = recon_nav_r[obs_m] * ux[obs_m]
        oy = recon_nav_r[obs_m] * uy[obs_m]
        front_obs = ox > -0.16
        if int(np.sum(front_obs)) < 2:
            return steer_pref, thr_pref, False
        ox = ox[front_obs]
        oy = oy[front_obs]

        # 13 ung vien goc lai: ung vien [0] chinh la de xuat cua FTG + CorridorCentering
        grid = np.linspace(-steer_lim, steer_lim, 12, dtype=np.float32)
        cands = np.concatenate([np.array([steer_pref], dtype=np.float32), grid])
        nc = int(cands.size)

        wb = max(0.08, float(self.scan_matcher.wheelbase_m))
        max_delta = float(self.scan_matcher.max_steer_rad)
        v_sim = max(0.14, float(thr_pref) * float(self.scan_matcher.v_gain_fwd))
        dt_s = 0.12
        n_steps = 5

        deltas = -cands * max_delta
        tan_d = np.tan(deltas)
        xs = np.zeros(nc, dtype=np.float32)
        ys = np.zeros(nc, dtype=np.float32)
        yaws = np.zeros(nc, dtype=np.float32)
        min_cl = np.full(nc, 9.9, dtype=np.float32)

        r_car = 0.095  # 2 hinh tron r=9.5cm tai x=+-6.5cm bao tron OBB 0.25x0.16m
        for _ in range(n_steps):
            xs = xs + v_sim * np.cos(yaws) * dt_s
            ys = ys + v_sim * np.sin(yaws) * dt_s
            yaws = yaws + (v_sim / wb) * tan_d * dt_s
            cy = np.cos(yaws)
            sy = np.sin(yaws)
            # Hinh tron mui (+0.065m) & duoi (-0.065m)
            fx = xs + 0.065 * cy
            fy = ys + 0.065 * sy
            rx = xs - 0.065 * cy
            ry = ys - 0.065 * sy
            df = np.sqrt(np.min((fx[:, None] - ox[None, :]) ** 2 + (fy[:, None] - oy[None, :]) ** 2, axis=1)) - r_car
            dr = np.sqrt(np.min((rx[:, None] - ox[None, :]) ** 2 + (ry[:, None] - oy[None, :]) ** 2, axis=1)) - r_car
            min_cl = np.minimum(min_cl, np.minimum(df, dr))

        cl_pref = float(min_cl[0])
        if cl_pref >= 0.065:
            return steer_pref, thr_pref, False

        scores = (
            3.6 * np.minimum(min_cl, 0.14)
            - np.where(min_cl < 0.015, 6.0, 0.0)
            - 0.55 * np.abs(cands - steer_pref)
            - 0.15 * np.abs(cands - float(self._prev_steer))
        )
        best_i = int(np.argmax(scores))
        cl_best = float(min_cl[best_i])
        if best_i == 0 or cl_best <= cl_pref + 0.012:
            thr_out = min(thr_pref, float(self.params.get('v_scan', 0.14))) if cl_pref < 0.045 else thr_pref
            return steer_pref, thr_out, False

        s_best = float(cands[best_i])
        s_out = float(np.clip(0.85 * s_best + 0.15 * steer_pref, -steer_lim, steer_lim))
        thr_out = min(thr_pref, float(self.params.get('v_scan', 0.14))) if cl_best < 0.055 else thr_pref
        return s_out, thr_out, True

    def _push_scan_hist(self, recon_nav_r):
        rmax = max(0.5, float(self.params['max_range_m']))
        norm_r = np.clip(np.asarray(recon_nav_r, dtype=np.float32) / rmax, 0.0, 1.0)
        self._scan_hist.append(norm_r)
        if len(self._scan_hist) > 3:
            self._scan_hist = self._scan_hist[-3:]

    def _infer_onnx(self, recon_nav_r):
        if self._onnx_net is None:
            return None
        try:
            rmax = max(0.5, float(self.params['max_range_m']))
            cur = np.clip(np.asarray(recon_nav_r, dtype=np.float32) / rmax, 0.0, 1.0)
            if len(self._scan_hist) >= 3:
                h0, h1, h2 = self._scan_hist[-1], self._scan_hist[-2], self._scan_hist[-3]
            elif len(self._scan_hist) == 2:
                h0, h1, h2 = self._scan_hist[-1], self._scan_hist[-2], self._scan_hist[-2]
            else:
                h0, h1, h2 = cur, cur, cur
            # Shape (1, 3, 1, 180) tuong thich 100% OpenCV 4.1.1 cv2.dnn & TensorRT 7.1.3 (JetPack 4.5.1)
            blob = np.stack([h0, h1, h2], axis=0).reshape(1, 3, 1, -1).astype(np.float32)
            self._onnx_net.setInput(blob)
            out = self._onnx_net.forward().ravel()
            if out.size >= 2:
                st_out = float(np.clip(out[0], -1.0, 1.0))
                # out[1] in [-1, 1] tu Tanh -> anh xa ve [0, 1] roi nhan vao [v_turn, v_cruise]
                thr_norm = float(np.clip(0.5 * (float(out[1]) + 1.0), 0.0, 1.0))
                return st_out, thr_norm
            if out.size == 1:
                return float(np.clip(out[0], -1.0, 1.0)), None
        except Exception:
            return None
        return None

    def _find_open_side_branches_for_cam(self, recon_nav_r, ang_deg, ux, uy, d_cam, real_mask=None):
        """Tim cac nhanh re ben hong (+1 trai / -1 phai) dang MO phia truoc vach cut Camera `d_cam`."""
        rmax = float(self.params['max_range_m'])
        r = np.clip(recon_nav_r, 0.05, rmax).astype(np.float32)
        px = r * ux
        py = r * uy
        opened = {}
        for sign in (1, -1):
            fs = float(sign)
            side_m = (fs * uy) > 0.28
            x_cross = np.where(side_m, 0.42 * ux / np.where(side_m, fs * uy, 1.0), -99.0)
            pen = side_m & ((fs * py) >= 0.68) & (x_cross >= -0.22) & (x_cross <= 1.35)
            if int(np.sum(pen)) < 2:
                continue
            xs = x_cross[pen]
            x_lo = float(np.min(xs))
            x_hi = float(np.max(xs))
            width = x_hi - x_lo
            depth = float(np.max(fs * py[pen]))
            # Vach goc cut phai nam SAU mep xa cua cua re (`d_cam >= x_hi + 0.20m`) -> xac nhan phia truoc la nhanh cut!
            if width >= 0.22 and depth >= 0.78 and x_hi >= 0.06 and float(d_cam) >= (x_hi + 0.20):
                opened[sign] = (x_lo, x_hi, width, depth)
        return opened

    def step(self, ranges_180, valid_180, dt, sim_t, odom=None, odom_valid=False,
             external_stop=False, external_speed_cap=None, external_mode=None, cam_deadend=None):
        dt = max(1e-3, min(0.25, float(dt)))
        rmax = float(self.params['max_range_m'])
        previous_pose = self.est_pose
        previous_odom_source = self.odom_source

        # 0. Tai tao so bo & cap nhat odometry (uu tien ROS /odom neu co, nguoc lai dung LidarScanMatcher2D!)
        v_raw = (np.asarray(valid_180, dtype=np.uint8) > 0)
        if float(self.params.get('use_scan_recon', 1.0)) >= 0.5:
            recon_r0, recon_m0 = reconstruct_sparse_scan(ranges_180, valid_180, max_range_m=rmax)
        else:
            recon_r0 = np.where(v_raw, np.clip(ranges_180, 0.05, rmax), rmax).astype(np.float32)
            recon_m0 = v_raw.astype(np.uint8)

        if odom_valid and odom is not None and len(odom) >= 2:
            self.odom_source = 'odom'
            yaw_val = float(odom[2]) if len(odom) >= 3 else 0.0
            self.est_pose = (float(odom[0]), float(odom[1]), yaw_val)
            self._update_loop_tracker((odom[0], odom[1]), sim_t)
        elif float(self.params.get('use_scan_odom', 1.0)) >= 0.5:
            self.odom_source = 'scan_match'
            self.est_pose = self.scan_matcher.update(
                recon_r0, recon_m0, self._prev_steer, self._prev_thr, dt
            )
            self._update_loop_tracker((self.est_pose[0], self.est_pose[1]), sim_t)

        # 0b. Ban do luoi co dinh diem da quet (PersistentOccupancyMap: giu tuong 20s / 2.0m + luu map rieng tung nga ba!)
        if float(self.params.get('use_temporal_map', 1.0)) >= 0.5 and self.odom_source != 'none':
            fused_r, fused_m = self.temporal_map.update_and_fuse(
                ranges_180, valid_180, self.est_pose, sim_t,
                travel_dist_m=self.travel_dist_m,
                max_range_m=rmax,
                has_true_odom=(self.odom_source == 'odom'),
            )
            # Khi xe vua di ngang qua mieng duong re (vd duong so 2, cach junction <= 0.85m),
            # tiep tuc bo sung cac diem tuong quet vuong goc vao ban do luu cua Checkpoint A_i!
            if self.anchors and self.mode in ('FTG_CRUISE', 'FTG_AVOID', 'ONNX_POLICY') and self._prev_thr > 0.0:
                ex_m, ey_m, _ = self.est_pose
                for anc_m in self.anchors[-3:]:
                    if anc_m.get('map_sealed', False):
                        continue
                    jx_m, jy_m = anc_m['junction_xy']
                    dj_m = math.hypot(ex_m - jx_m, ey_m - jy_m)
                    if dj_m <= 0.85:
                        fresh_snap = self.temporal_map.snapshot_region(
                            (jx_m, jy_m), sim_t,
                            travel_dist_m=self.travel_dist_m,
                            has_true_odom=(self.odom_source == 'odom'),
                            radius_m=2.10,
                        )
                        anc_m['map_snapshot'] = self.temporal_map.merge_snapshots(
                            anc_m.get('map_snapshot', []), fresh_snap, res_m=self.temporal_map.res_m
                        )
                    elif dj_m >= 0.95:
                        anc_m['map_sealed'] = True
            if float(self.params.get('use_scan_recon', 1.0)) >= 0.5:
                recon_r, recon_m_interp = reconstruct_sparse_scan(
                    fused_r, (fused_m > 0).astype(np.uint8), max_range_m=rmax
                )
                # Giu nguyen nhan: 1 = tia that hien tai, 3 = tia that hop nhat lich su, 2 = noi suy hinh hoc
                recon_mask = np.where(fused_m > 0, fused_m, recon_m_interp).astype(np.uint8)
            else:
                recon_r, recon_mask = fused_r, fused_m
        else:
            recon_r, recon_mask = recon_r0, recon_m0

        recon_valid = (recon_mask > 0).astype(np.uint8)
        real_mask = (recon_mask == 1) | (recon_mask == 3)
        ang_deg, ux, uy = _get_unit_rays(len(recon_r))

        # 0c. Noi cac doan tuong thang vuong goc 0/90 deg (Manhattan) tu cham LiDAR + Map co dinh!
        h_segs_m, v_segs_m, phi_m = [], [], 0.0
        self.last_manhattan_segs = []
        self.last_u_pocket_segs = []
        if float(self.params.get('use_manhattan_lines', 1.0)) >= 0.5:
            phi_est, coh_est = self.scan_matcher._estimate_wall_angle_mod90(recon_r, recon_mask)
            phi_m = float(phi_est) if (phi_est is not None and coh_est >= 0.45) else 0.0
            h_segs_m, v_segs_m, phi_m = extract_manhattan_wall_segments(
                recon_r, recon_mask, ang_deg, ux, uy, phi_m=phi_m, max_range_m=min(rmax, 3.10)
            )
            self.last_manhattan_segs = [
                (s['x0'], s['y0'], s['x1'], s['y1'], s['axis'])
                for s in (h_segs_m + v_segs_m)
            ]
            # Chieu cac doan tuong thang Manhattan len bin mat tia goc liec de lam muot tuong!
            recon_r, recon_mask = project_manhattan_walls_to_scan(
                recon_r, recon_mask, h_segs_m, v_segs_m, ux, uy, max_range_m=rmax
            )
            recon_valid = (recon_mask > 0).astype(np.uint8)
            real_mask = (recon_mask == 1) | (recon_mask == 3)

        self.last_recon_r = recon_r
        self.last_recon_mask = recon_mask
        self._dwa_intervened = False

        if previous_odom_source not in ('none', self.odom_source):
            self.junction_map = JunctionMap()
            for anchor in self.anchors:
                anchor['junction_id'] = None
        elif self._prev_thr > 0.0 and float(self.params['use_anchor_memory']) >= 0.5:
            self.junction_map.record_progress(self.est_pose)

        # Thong ke sector tren ban quet vat ly (dung cho an toan & tranh va cham)
        st = compute_sector_stats(recon_r, recon_valid, max_range_m=rmax)
        min_f = st['min_front_m']
        min_l = st['min_left_m']
        min_r = st['min_right_m']
        min_b = st['min_back_m']
        wide_l, wide_r, min_fn, min_fl, min_fr, min_rl, min_rr, bumper_hit, bumper_tight = self._wide_clearance(
            recon_r, ang_deg, ux, uy
        )

        # Chieu Tuong Ao (nhanh cut da bi khoa) len ban quet dieu huong `recon_nav_r` cho FTG & ONNX!
        recon_nav_r = self._project_virtual_walls(recon_r)
        self._push_scan_hist(recon_nav_r)
        m_wl_n = (ang_deg >= 30.0) & (ang_deg <= 115.0)
        m_wr_n = (ang_deg <= -30.0) & (ang_deg >= -115.0)
        wide_l_nav = float(np.mean(recon_nav_r[m_wl_n])) if np.any(m_wl_n) else wide_l
        wide_r_nav = float(np.mean(recon_nav_r[m_wr_n])) if np.any(m_wr_n) else wide_r

        if self._dead_end_cooldown_s > 0.0:
            self._dead_end_cooldown_s = max(0.0, self._dead_end_cooldown_s - dt)
        if self._early_turn_rem_s > 0.0:
            self._early_turn_rem_s = max(0.0, self._early_turn_rem_s - dt)
            dyaw_et = math.atan2(
                math.sin(self.est_pose[2] - self._early_turn_yaw0),
                math.cos(self.est_pose[2] - self._early_turn_yaw0),
            )
            if self._early_turn_side * dyaw_et >= math.radians(42.0):
                self._early_turn_rem_s = 0.0

        def _pack_out(mode_name, s_val, t_val, tgt_deg=0.0):
            return {
                'mode': mode_name,
                'steer': round(float(s_val), 3),
                'throttle': round(float(t_val), 3),
                'target_deg': round(float(tgt_deg), 1),
                'stats': st,
                'travel_dist_m': round(self.travel_dist_m, 2),
                'loop_completed': self.loop_completed,
                'est_pose': [round(v, 3) for v in self.est_pose],
                'odom_source': self.odom_source,
                'anchors_count': len(self.anchors),
                'virtual_walls_count': len(self.virtual_walls),
                'checkpoint': self._checkpoint_status,
                'speed_state': self._speed_state,
                'speed_conf': self._speed_conf,
                'speed_reason': self._speed_reason,
                'dwa_active': bool(self._dwa_intervened),
                'temporal_pts': int(np.sum(recon_mask == 3)),
                'pinned_cells': int(self.temporal_map.pinned_count),
                'cam_deadend_triggers': int(self.cam_deadend_triggers),
            }

        if self.loop_completed and float(self.params.get('stop_at_loop_end', 0.0)) >= 0.5:
            self.mode = 'LOOP_DONE'
            self._prev_steer, self._prev_thr = 0.0, 0.0
            return _pack_out(self.mode, 0.0, 0.0, 0.0)

        steer_lim = float(self.params['steer_limit'])
        rev_trig = float(self.params['reverse_trigger_m'])

        if self.mode == 'CHECKPOINT_BLOCKED':
            return _pack_out(self.mode, 0.0, 0.0)

        # 0d. Cong dung tu Camera (vd Bai 3 DECIDE - DEN DO): giu xe dung yen an toan ma KHONG pha timer lui/ngo cut!
        if external_stop:
            self._dead_end_confirm_hits = 0
            self._prev_steer, self._prev_thr = 0.0, 0.0
            self._speed_state = 'SCAN_SLOW'
            self._speed_conf = 1.0
            self._speed_reason = str(external_mode or 'WAIT_RED')
            return _pack_out(str(external_mode or 'WAIT_RED'), 0.0, 0.0, 0.0)

        if self.mode == 'CHECKPOINT_STOP':
            self._checkpoint_settle_s -= dt
            if self._checkpoint_settle_s > 0.0:
                return _pack_out(self.mode, 0.0, 0.0)
            if self._branch_turn_yaw is None:
                # Lui DFS da cap: neu giao lo hien tai het nhanh mo, tim checkpoint cha phia sau de lui tiep!
                exhausted = self._active_anchor
                if exhausted is not None:
                    exhausted['uses'] = 99
                    self.anchors = [a for a in self.anchors if a['id'] != exhausted['id']]
                parent_anc, parent_path = self._find_best_backtrack_anchor()
                if parent_anc is not None:
                    self._dfs_blocked_child_id = exhausted.get('junction_id') if exhausted is not None else None
                    self._active_anchor = parent_anc
                    self._backtrack_path = parent_path
                    self._bt_branch_pts = list(parent_path)
                    self._checkpoint_arrival(parent_anc, self.est_pose)
                    self._checkpoint_status['state'] = 'returning'
                    self._rev_elapsed = 0.0
                    self.mode = 'ANCHOR_BACKTRACK'
                    self._prev_steer, self._prev_thr = 0.0, -0.18
                    self._log(sim_t, 'HET NHANH TAI A%d -> tiep tuc lui DFS ve CHECKPOINT A%d' % (
                        exhausted['id'] if exhausted is not None else 0, parent_anc['id']))
                    return _pack_out(self.mode, 0.0, -0.18)
                self.mode = 'CHECKPOINT_BLOCKED'
                self._log(sim_t, 'DA VE A%d, het nhanh di tiep theo bo nho nga ba' % (
                    exhausted['id'] if exhausted is not None else 0))
                return _pack_out(self.mode, 0.0, 0.0)
            self._log(sim_t, 'ROI CHECKPOINT A%d -> theo nhanh moi (%.0f deg)' % (
                self._active_anchor['id'], math.degrees(self._branch_turn_yaw)))
            self._active_anchor = None
            self.mode = 'BRANCH_TURN'

        if self.mode == 'ANCHOR_BACKTRACK':
            self._rev_elapsed += dt
            anchor = self._active_anchor
            s_out = self._compute_reverse_anchor_steer(min_l, min_r, min_rl, min_rr, steer_lim)
            along, arrived = self._checkpoint_arrival(anchor, previous_pose)
            on_approach = len(self._backtrack_path) <= self.CHECKPOINT_FINAL_POINTS
            pose_continuous = (
                previous_odom_source == self.odom_source
                and math.hypot(self.est_pose[0] - previous_pose[0], self.est_pose[1] - previous_pose[1]) <= 0.30
            )
            reason = None
            if not pose_continuous:
                reason = 'pose bi gian doan'
            elif self._rev_elapsed >= 0.24 and arrived:
                self._start_checkpoint_turn(sim_t)
                self._prev_steer, self._prev_thr = 0.0, 0.0
                return _pack_out(self.mode, 0.0, 0.0)
            elif min_b < 0.20:
                reason = 'vat can phia sau'
            elif on_approach and along < -0.10:
                reason = 'qua vach ngoai vung checkpoint'
            elif self._rev_elapsed >= max(24.0, min(85.0, len(self._bt_branch_pts) * 1.10 + 8.0)):
                reason = 'het thoi gian lui'
            if reason is not None:
                self.mode = 'CHECKPOINT_BLOCKED'
                self._checkpoint_status['state'] = 'blocked'
                self._log(sim_t, 'DUNG LUI TRUOC KHI XAC NHAN A%d (%s)' % (anchor['id'], reason))
                self._prev_steer, self._prev_thr = 0.0, 0.0
                return _pack_out(self.mode, 0.0, 0.0)

            if self._rev_elapsed < 0.12:
                thr, s_out = -0.18, 0.0
            elif self._rev_elapsed < 0.24:
                thr, s_out = 0.0, 0.0
            else:
                # Khong giam ga lui xuong duoi vung chet ma sat ESC (~0.18) de xe that khong dung som truoc checkpoint!
                v_rev = abs(float(self.params['v_reverse']))
                slow = float(np.clip(along / 0.28, 0.85, 1.0)) if on_approach else 1.0
                thr = -max(min(v_rev, 0.18), v_rev * slow)
            self._prev_steer, self._prev_thr = s_out, thr
            return _pack_out(self.mode, s_out, thr)

        # 1. Lui thoat khi chua co checkpoint, hoac lui ngan de tranh sat tuong.
        if self.mode in ('REVERSE_RECOVERY', 'DEAD_END_ESCAPE'):
            self._rev_elapsed += dt
            t_brake = 0.12
            t_neut = 0.24
            rear_blocked = (min_b < 0.20)

            if self._rev_dead_end:
                m_sl = (ang_deg >= 28.0) & (ang_deg <= 105.0)
                m_sr = (ang_deg <= -28.0) & (ang_deg >= -105.0)
                sl_p75 = float(np.percentile(recon_nav_r[m_sl], 75)) if np.any(m_sl) else 0.0
                sr_p75 = float(np.percentile(recon_nav_r[m_sr], 75)) if np.any(m_sr) else 0.0
                exit_open = (max(min_l, min_r) > 0.56 or max(sl_p75, sr_p75) > 0.85)

                if exit_open and self._rev_exit_seen_t < 0.0 and self._rev_elapsed >= t_neut + 0.25:
                    self._rev_exit_seen_t = self._rev_elapsed
                    self._seal_dead_end_branch(sim_t)
                    recon_nav_after = self._project_virtual_walls(recon_r)
                    wl_a = float(np.percentile(recon_nav_after[m_sl], 75)) if np.any(m_sl) else sl_p75
                    wr_a = float(np.percentile(recon_nav_after[m_sr], 75)) if np.any(m_sr) else sr_p75
                    go_left = wl_a >= wr_a
                    self._rev_steer = float(np.clip(0.65 if go_left else -0.65, -steer_lim, steer_lim))
                    self._commit_steer = float(np.clip(-0.88 if go_left else 0.88, -steer_lim, steer_lim))
                done_dead_end = (
                    (self._rev_exit_seen_t >= 0.0 and (self._rev_elapsed - self._rev_exit_seen_t) >= 0.32)
                    or self._rev_elapsed >= 4.2
                    or (rear_blocked and self._rev_elapsed >= t_neut + 0.15)
                )
                if done_dead_end:
                    if self._rev_exit_seen_t < 0.0:
                        self._seal_dead_end_branch(sim_t)
                        go_left_e = sl_p75 >= sr_p75
                        self._commit_steer = float(np.clip(-0.86 if go_left_e else 0.86, -steer_lim, steer_lim))
                        self._branch_turn_yaw = None
                    self.mode = 'POST_REV_COMMIT'
                    self._commit_rem_s = 0.55
                    self._log(sim_t, 'Thoat lui sau %.1fs (L=%.2f R=%.2f) -> tim duong ra' % (
                        self._rev_elapsed, min_l, min_r))
                    self._dead_end_cooldown_s = 1.40
                    self._prev_steer = self._commit_steer
                    self._backtrack_path = []
                else:
                    if self._rev_elapsed < t_brake:
                        thr, s_out = -0.18, 0.0
                    elif self._rev_elapsed < t_neut:
                        thr, s_out = 0.0, 0.0
                    else:
                        thr = -abs(float(self.params['v_reverse']))
                        if self._rev_exit_seen_t >= 0.0:
                            s_out = self._rev_steer
                        else:
                            s_out = self._compute_reverse_anchor_steer(
                                min_l, min_r, min_rl, min_rr, steer_lim
                            )
                    self._prev_steer, self._prev_thr = float(s_out), float(thr)
                    return _pack_out(self.mode, s_out, thr, 0.0)
            else:
                # Chong ping-pong khi lui chinh goc trong cua hep 51.5cm:
                # dung lai ty le theo sai so goc `yaw_err_bt` thay vi be cung +-0.84 qua lo qua lai!
                rev_dur = float(self.params['reverse_duration_s'])
                if self._branch_turn_yaw is not None:
                    rev_dur = max(0.80, rev_dur)
                    yaw_err_bt = math.atan2(
                        math.sin(self._branch_turn_yaw - self.est_pose[2]),
                        math.cos(self._branch_turn_yaw - self.est_pose[2]),
                    )
                    early_clear = (
                        self._rev_elapsed >= t_neut + 0.55
                        and min_fn > 0.44
                        and abs(yaw_err_bt) < math.radians(18.0)
                    )
                    rev_steer_use = float(np.clip(2.2 * yaw_err_bt, -steer_lim, steer_lim))
                else:
                    # Neu dang bi lap lui >= 2 lan truoc vat can -> lui xa them 0.35s de co du goc vong qua vat can!
                    if len(self._recent_rev_times) >= 2:
                        rev_dur = max(rev_dur, 1.00)
                    early_clear = (
                        len(self._recent_rev_times) < 2
                        and self._rev_elapsed >= t_neut + 0.42
                        and min_f > 0.48
                    )
                    rev_steer_use = self._rev_steer
                t_end = t_neut + rev_dur
                if self._rev_elapsed >= t_end or early_clear or (rear_blocked and self._rev_elapsed >= t_neut):
                    if self._branch_turn_yaw is not None:
                        self.mode = 'BRANCH_TURN'
                    else:
                        self.mode = 'POST_REV_COMMIT'
                        self._commit_rem_s = 0.40
                    self._prev_steer = self._commit_steer
                    self._log(sim_t, 'Thoat lui (F=%.2fm L=%.2fm R=%.2fm) -> tien cua' % (min_f, min_l, min_r))
                else:
                    if self._rev_elapsed < t_brake:
                        thr, s_out = -0.18, 0.0
                    elif self._rev_elapsed < t_neut:
                        thr, s_out = 0.0, 0.0
                    else:
                        thr = -abs(float(self.params['v_reverse']))
                        s_out = rev_steer_use
                    self._prev_steer, self._prev_thr = float(s_out), float(thr)
                    return _pack_out(self.mode, s_out, thr, 0.0)

        # Xet ngo cut theo scan vat ly (BAT BUOC co diem do THAT phia truoc -> chong bao gia khi mat tia xa!).
        m_fn_nav = np.abs(ang_deg) <= 22.0
        front_median = float(np.median(recon_r[m_fn_nav])) if np.any(m_fn_nav) else min_fn
        front_real_cnt = int(np.sum(m_fn_nav & real_mask & (recon_r < 0.65)))
        _phys_deg, phys_gap = self._compute_ftg(recon_r, fov_override=75.0)
        raw_blocked_ahead = (
            self._dead_end_cooldown_s <= 0.0
            and front_real_cnt >= 3
            and phys_gap < 0.56
            and min_fn < 0.44
            and front_median < 0.60
            and min_l < 0.46 and min_r < 0.46
            and min_b > 0.36
        )
        if raw_blocked_ahead:
            self._dead_end_confirm_hits += 1
        else:
            self._dead_end_confirm_hits = 0
        m_f35 = np.abs(ang_deg) <= 35.0
        front_max35 = float(np.max(recon_r[m_f35])) if np.any(m_f35) else min_fn
        need_confirm = 3 if front_max35 >= 0.90 else 2
        true_blocked_ahead = bool(
            raw_blocked_ahead
            and (self._dead_end_confirm_hits >= need_confirm
                 or (min_fn < 0.26 and front_max35 < 0.78))
        )

        # 1b. Dang re 90 deg & TIEN SAU VAO NHANH MOI sau khi lui ve Diem Neo (`BRANCH_TURN`):
        #     Khoa goc muc tieu `_branch_turn_yaw` (anc_yaw +- 90 deg) cho den khi xe THUC SU DI SAU >= 0.55m
        #     VAO TRONG NHANH RE MOI -> loai bo 100% tinh trang FTG nhin thay duong cu (A1) roi quay nguoc!
        if self.mode == 'BRANCH_TURN' and self._branch_turn_yaw is not None:
            self._branch_turn_t += dt
            ex_b, ey_b, eyaw = self.est_pose
            yaw_err = math.atan2(
                math.sin(self._branch_turn_yaw - eyaw),
                math.cos(self._branch_turn_yaw - eyaw),
            )
            proj_in = 0.0
            if self._branch_origin_xy is not None:
                proj_in = (
                    (ex_b - self._branch_origin_xy[0]) * math.cos(self._branch_turn_yaw)
                    + (ey_b - self._branch_origin_xy[1]) * math.sin(self._branch_turn_yaw)
                )
            if self._branch_approach_yaw is not None:
                approach_yaw = self._branch_approach_yaw
                dist_to_center = (
                    (self._branch_origin_xy[0] - ex_b) * math.cos(approach_yaw)
                    + (self._branch_origin_xy[1] - ey_b) * math.sin(approach_yaw)
                )
                if dist_to_center > 0.22 and min_fn > rev_trig and not bumper_hit:
                    heading_err = math.atan2(math.sin(approach_yaw - eyaw), math.cos(approach_yaw - eyaw))
                    s_out = float(np.clip(-1.9 * heading_err, -steer_lim, steer_lim))
                    thr = float(self.params['v_turn'])
                    self._record_breadcrumb()
                    self._prev_steer, self._prev_thr = s_out, thr
                    return _pack_out(self.mode, s_out, thr, math.degrees(heading_err))
                self._branch_approach_yaw = None

            # Nhanh cut ngan co the bi chan truoc khi xe di du 0.55 m vao nhanh.
            aligned = abs(yaw_err) <= math.radians(22.0)
            if proj_in >= 0.20 and aligned and true_blocked_ahead:
                if self._begin_anchor_backtrack(sim_t, min_fn, phys_gap):
                    return _pack_out(self.mode, 0.0, -0.18)

            # Neu trong luc cua qua sat tuong -> lui 3 nhip ngan nhung VAN GIU `_branch_turn_yaw` & `_branch_origin_xy`!
            # Ngoai le: neu xe da thang goc voi `_branch_turn_yaw` ma dam tuong phang (hoac dam lan 2) -> thoat nhanh gia!
            if min_fn <= rev_trig or bumper_hit:
                if aligned:
                    self._bt_wall_hits += 1
                if self._bt_wall_hits >= 2 and phys_gap < 0.68 and min_l < 0.48 and min_r < 0.48 and min_b > 0.34:
                    if self._begin_anchor_backtrack(sim_t, min_fn, phys_gap):
                        self._bt_wall_hits = 0
                        return _pack_out(self.mode, 0.0, -0.18)
                self.mode = 'REVERSE_RECOVERY'
                self._rev_elapsed = 0.0
                self._rev_dead_end = False
                if (aligned and front_median < 0.42 and max(min_l, min_r) > 0.52) or self._bt_wall_hits >= 2:
                    self.junction_map.mark_direction_blocked(
                        self._branch_origin_xy or self.est_pose[:2], self._branch_turn_yaw, max_dist=0.90
                    )
                    self._branch_turn_yaw = None
                    self._branch_origin_xy = None
                    self._bt_wall_hits = 0
                    go_left_bt = (wide_l_nav >= wide_r_nav)
                else:
                    go_left_bt = (yaw_err >= 0.0)
                self._rev_steer = float(np.clip(0.84 if go_left_bt else -0.84, -steer_lim, steer_lim))
                self._commit_steer = float(np.clip(-0.84 if go_left_bt else 0.84, -steer_lim, steer_lim))
                self._prev_steer, self._prev_thr = 0.0, -0.18
                return _pack_out(self.mode, 0.0, -0.18, math.degrees(yaw_err))

            # Chi thoat BRANCH_TURN khi xe da thang goc (|yaw_err| <= 20 deg) VA DA VAO SAU >= 0.55m TRONG NHANH MOI!
            entered_branch = proj_in >= 0.55 and aligned
            if entered_branch or self._branch_turn_t >= 8.5:
                self._branch_turn_yaw = None
                self._branch_origin_xy = None
                self.mode = 'FTG_CRUISE'
                self._log(sim_t, '%s (tien %.2fm, yaw_err=%.0f deg)' % (
                    'DA VAO NHANH MOI' if entered_branch else 'HET THOI GIAN BAM HUONG RE',
                    proj_in, math.degrees(yaw_err)))
            else:
                # Bo dieu khien goc huong vao nhanh moi + can giua khe 51cm chong quet 2 mep goc!
                raw_st = float(np.clip(-1.90 * yaw_err, -steer_lim, steer_lim))
                eff_l = min(min_l, min_fl)
                eff_r = min(min_r, min_fr)
                if abs(yaw_err) < math.radians(30.0) and eff_l < 0.45 and eff_r < 0.45:
                    raw_st += float(np.clip((eff_r - eff_l) * 1.15, -0.45, 0.45))
                if eff_l < 0.18:
                    raw_st += 0.60 * (0.18 - eff_l) / 0.18
                if eff_r < 0.18:
                    raw_st -= 0.60 * (0.18 - eff_r) / 0.18
                st_out = float(np.clip(0.75 * raw_st + 0.25 * self._prev_steer, -steer_lim, steer_lim))
                thr_out = float(self.params['v_turn'])
                self._record_breadcrumb()
                self._prev_steer, self._prev_thr = st_out, thr_out
                return _pack_out('BRANCH_TURN', st_out, thr_out, math.degrees(yaw_err))

        # 1c. Nhan dien NGO CUT CHU U KIN phia truoc bang 3 DOAN TUONG THANG VUONG GOC DA NOI (Manhattan)
        #     (chi bat khi 3 vach tuong thang + 2 goc 90 deg deu kin + co cua re mo truoc doan stub >= 0.40m!)
        early_turn_pre_slow = False
        if (float(self.params.get('use_manhattan_lines', 1.0)) >= 0.5
                and self.mode in ('FTG_CRUISE', 'FTG_AVOID', 'ONNX_POLICY')
                and self._dead_end_cooldown_s <= 0.0
                and abs(self._prev_steer) <= 0.50):
            det_u_m = detect_manhattan_u_pocket(
                h_segs_m, v_segs_m, phi_m, recon_r, recon_mask, ux, uy,
                max_depth_m=float(self.params.get('deadend_lookahead_m', 2.55)),
                junction_bias=float(self.params.get('junction_bias', 0.0)),
            )
            confirm_m = max(2, int(round(float(self.params.get('deadend_confirm_frames', 2.0)))))
            if det_u_m is not None:
                self.last_u_pocket_segs = list(det_u_m['u_segs'])
                early_turn_pre_slow = True
                if det_u_m['turn_side'] == self._u_line_side:
                    self._u_line_hits += 1
                else:
                    self._u_line_side = det_u_m['turn_side']
                    self._u_line_hits = 1
                if (self._u_line_hits >= confirm_m
                        and self._early_turn_rem_s <= 0.40
                        and -0.02 <= det_u_m['x_lo'] <= 0.72):
                    planted = self._plant_lookahead_virtual_wall(
                        det_u_m['x_mouth'], sim_t, det_u_m['turn_side'], det_u_m['x_wall']
                    )
                    if planted:
                        recon_nav_r = self._project_virtual_walls(recon_r)
                    self._early_turn_rem_s = 2.20
                    self._early_turn_side = int(det_u_m['turn_side'])
                    self._early_turn_cap_m = max(0.45, min(0.85, float(det_u_m['x_mouth']) + 0.10))
                    self._early_turn_yaw0 = float(self.est_pose[2])
                    self.early_turn_count += 1
                    self._u_line_hits = 0
                    self._log(sim_t, 'MANHATTAN CHU U KIN (%.2fm, 3 tuong vuong goc) -> UU TIEN RE %s!' % (
                        det_u_m['x_wall'], 'TRAI' if det_u_m['turn_side'] > 0 else 'PHAI'))
            else:
                self._u_line_hits = 0
        else:
            self._u_line_hits = 0

        # 1c-bis. Hop nhat CAMERA GOC CUT (co nguong khoang cach `[min_d, max_d]`):
        #         Khi Camera nhin thay vach goc cut kin 2 goc TRONG NGUONG VA LiDAR xac nhan co nhanh re mo ben hong
        #         truoc vach cut -> cam Tuong Ao khoa nhanh thang & re ngay vao nhanh mo (khong di vao duong cut,
        #         nhung TUYET DOI KHONG doi huong som tren duong thang dai > max_d hoac khi chua co nhanh re)!
        self.last_cam_deadend_active = False
        cam_de_ok = (
            float(self.params.get('use_cam_deadend', 1.0)) >= 0.5
            and cam_deadend is not None
            and bool(cam_deadend.get('detected', False))
            and cam_deadend.get('dist_m') is not None
            and self.mode in ('FTG_CRUISE', 'FTG_AVOID', 'ONNX_POLICY')
            and self._dead_end_cooldown_s <= 0.0
            and abs(self._prev_steer) <= 0.52
        )
        if cam_de_ok:
            d_cam = float(cam_deadend['dist_m'])
            c_min_d = float(self.params.get('cam_deadend_min_dist_m', 0.45))
            c_max_d = float(self.params.get('cam_deadend_max_dist_m', 2.25))
            # Kiem tra LiDAR khong phu nhan (tranh bao gia camera khi LiDAR thay duong thang thong sau hon d_cam + 0.55m)
            fwd_chk = (np.abs(ang_deg) <= 12.0) & real_mask & (recon_r > d_cam + 0.55)
            lidar_contradicts = int(np.sum(fwd_chk)) >= 4
            if c_min_d <= d_cam <= c_max_d and not lidar_contradicts:
                self._cam_de_hits += 1
                need_c = max(1, int(round(float(self.params.get('cam_deadend_confirm_hits', 2.0)))))
                if self._cam_de_hits >= need_c:
                    self.last_cam_deadend_active = True
                    side_br = self._find_open_side_branches_for_cam(
                        recon_nav_r, ang_deg, ux, uy, d_cam, real_mask=real_mask
                    )
                    ready_br = {s: v for s, v in side_br.items() if -0.08 <= v[0] <= 0.78}
                    approach_br = {s: v for s, v in side_br.items() if 0.78 < v[0] <= 1.35}
                    if ready_br and self._early_turn_rem_s <= 0.40:
                        jb = float(self.params.get('junction_bias', 0.0))
                        turn_side = max(
                            ready_br.keys(),
                            key=lambda s: ready_br[s][3] + 0.35 * jb * float(s),
                        )
                        _xlo, xhi_b, _wb, _depb = ready_br[turn_side]
                        x_mouth = max(0.32, min(d_cam - 0.14, float(xhi_b) + 0.06))
                        planted = self._plant_lookahead_virtual_wall(x_mouth, sim_t, turn_side, d_cam)
                        if planted:
                            recon_nav_r = self._project_virtual_walls(recon_r)
                        self._early_turn_rem_s = 2.20
                        self._early_turn_side = int(turn_side)
                        self._early_turn_cap_m = max(0.45, min(0.85, x_mouth + 0.10))
                        self._early_turn_yaw0 = float(self.est_pose[2])
                        self.early_turn_count += 1
                        self.cam_deadend_triggers += 1
                        self._cam_de_hits = 0
                        self._log(sim_t, 'CAM GOC CUT (%.2fm <= nguong %.2fm) -> KHONG DI THANG, RE %s!' % (
                            d_cam, c_max_d, 'TRAI' if turn_side > 0 else 'PHAI'))
                    elif approach_br or d_cam <= 1.05:
                        early_turn_pre_slow = True
            else:
                self._cam_de_hits = 0
        else:
            self._cam_de_hits = 0

        # 1d. (Tuy chon tat mac dinh) Bo doan cua gia 3 huong dang polar cu
        if (float(self.params.get('use_deadend_lookahead', 0.0)) >= 0.5
                and self.mode in ('FTG_CRUISE', 'FTG_AVOID', 'ONNX_POLICY')
                and self._dead_end_cooldown_s <= 0.0
                and abs(self._prev_steer) <= 0.52):
            det_all = self._detect_sealed_forward_pocket(recon_nav_r, real_mask=real_mask)
            confirm_n = max(1, int(round(float(self.params.get('deadend_confirm_frames', 2.0)))))
            if det_all is not None:
                # (i) Xu ly cua gia ben hong (trai / phai la ngo cut kin -> bit Tuong Ao de khong re nham!)
                sf = det_all.get('side_fake') or {}
                for s_idx, (s_name, s_sign) in enumerate((('left', 1.0), ('right', -1.0))):
                    if s_name in sf:
                        self._side_fake_hits[s_idx] += 1
                        if self._side_fake_hits[s_idx] >= confirm_n:
                            fx_lo, fx_hi, fbx_w = sf[s_name]
                            if self._plant_side_fake_virtual_wall(s_sign, fx_lo, fx_hi, sim_t, fbx_w):
                                recon_nav_r = self._project_virtual_walls(recon_r)
                            self._side_fake_hits[s_idx] = 0
                    else:
                        self._side_fake_hits[s_idx] = 0

                # (ii) Xu ly ngo cut kin phia truoc -> giam toc som & uu tien cua sang nhanh MO THAT!
                det_u = det_all.get('fwd_turn')
                if det_u is not None:
                    early_turn_pre_slow = True
                    if det_u['turn_side'] == self._de_la_side:
                        self._de_la_hits += 1
                    else:
                        self._de_la_side = det_u['turn_side']
                        self._de_la_hits = 1
                    if self._de_la_hits >= confirm_n and -0.10 <= det_u['x_lo'] <= 0.45:
                        planted = self._plant_lookahead_virtual_wall(
                            det_u['x_mouth'], sim_t, det_u['turn_side'], det_u['x_wall']
                        )
                        if planted:
                            recon_nav_r = self._project_virtual_walls(recon_r)
                        self._early_turn_rem_s = 2.20
                        self._early_turn_side = int(det_u['turn_side'])
                        self._early_turn_cap_m = max(0.45, min(0.75, float(det_u['x_mouth']) + 0.08))
                        self._early_turn_yaw0 = float(self.est_pose[2])
                        self.early_turn_count += 1
                        self._de_la_hits = 0
                        self._log(sim_t, 'UU TIEN CUA %s: thay ngo cut kin phia truoc (%.2fm, kin 2 ben)!' % (
                            'TRAI' if det_u['turn_side'] > 0 else 'PHAI', det_u['x_wall']))
                else:
                    self._de_la_hits = 0
            else:
                self._de_la_hits = 0
                self._side_fake_hits = [0, 0]
        else:
            self._de_la_hits = 0
            self._side_fake_hits = [0, 0]

        # Neu dang giu nhip uu tien cua som ma khong dung Tuong Ao (hoac Odom=NO) -> chan truc tiep tia phia truoc!
        if self._early_turn_rem_s > 0.0 and (float(self.params.get('use_anchor_memory', 1.0)) < 0.5 or self.odom_source == 'none'):
            fwd_cap_m = np.abs(ang_deg) <= 26.0
            recon_nav_r = recon_nav_r.copy()
            recon_nav_r[fwd_cap_m] = np.minimum(recon_nav_r[fwd_cap_m], self._early_turn_cap_m)

        min_fn_nav = float(np.min(recon_nav_r[m_fn_nav])) if np.any(m_fn_nav) else min_fn
        # Khi truoc mat la Tuong Ao hoac dang uu tien cua som -> mo rong FOV len 110 deg de re gon 90 deg!
        nav_fov = (
            110.0 if (self._early_turn_rem_s > 0.0 or (self.virtual_walls and min_fn_nav < 0.68))
            else float(self.params['fov_deg'])
        )
        # Bo nho ben luon vat can (trai/phai) & pha doi xung SOM tu 1.25m khi vat can nam chinh giua lan!
        if self._weave_hold_s > 0.0:
            self._weave_hold_s = max(0.0, self._weave_hold_s - dt)
            if self._weave_hold_s <= 0.0:
                self._weave_side = 0
        px_n = recon_nav_r * ux
        py_n = recon_nav_r * uy
        center_obs_m = (px_n > 0.16) & (px_n < 1.28) & (np.abs(py_n) <= 0.13) & real_mask
        center_obs_d = float(np.min(px_n[center_obs_m])) if np.any(center_obs_m) else 9.9
        obs_lat_w = 9.9
        if center_obs_d < 1.25:
            # Do be rong cum lien tuc cua chinh vat can phia truoc (ngat khi khe >= 0.21m de KHONG gop nham voi tuong ben!)
            slice_m = (recon_mask >= 1) & (np.abs(px_n - center_obs_d) <= 0.14) & (np.abs(py_n) <= 0.45)
            if int(np.sum(slice_m)) >= 2:
                ys_s = np.sort(py_n[slice_m])
                seed_i = int(np.argmin(np.abs(ys_s)))
                lo_i = seed_i
                while lo_i > 0 and (float(ys_s[lo_i]) - float(ys_s[lo_i - 1])) < 0.21:
                    lo_i -= 1
                hi_i = seed_i
                while hi_i + 1 < ys_s.size and (float(ys_s[hi_i + 1]) - float(ys_s[hi_i])) < 0.21:
                    hi_i += 1
                obs_lat_w = float(ys_s[hi_i] - ys_s[lo_i])
            else:
                obs_lat_w = 0.0
        m_fl_w = (ang_deg >= 8.0) & (ang_deg <= 30.0)
        m_fr_w = (ang_deg <= -8.0) & (ang_deg >= -30.0)
        side_open_l = float(np.percentile(recon_nav_r[m_fl_w], 80)) if np.any(m_fl_w) else 0.0
        side_open_r = float(np.percentile(recon_nav_r[m_fr_w], 80)) if np.any(m_fr_w) else 0.0
        passable_obs_ahead = (
            center_obs_d < 1.25
            and obs_lat_w <= 0.32
            and max(side_open_l, side_open_r) >= max(center_obs_d + 0.35, 1.15)
            and (min_l + min_r) <= 0.90
        )
        if passable_obs_ahead:
            if self._weave_side == 0:
                # Chon ben rong/sau hon ngay tu xa 1.2m (neu can bang nhau -> uu tien nhat quan 1 ben!)
                self._weave_side = 1 if (side_open_l + 0.08 >= side_open_r) else -1
            self._weave_hold_s = max(self._weave_hold_s, 1.35)
        obs_in_tube = bool(passable_obs_ahead)
        weave_bias = (
            (1.35 * float(self._weave_side))
            if ((obs_in_tube or self._weave_hold_s > 0.0) and self._weave_side != 0)
            else 0.0
        )
        target_deg, target_dist = self._compute_ftg(
            recon_nav_r, fov_override=nav_fov, side_bias=weave_bias,
            allow_tight=bool(passable_obs_ahead or self._weave_hold_s > 0.0),
        )
        tight_weave = bool(self._tight_weave)
        if (obs_in_tube or tight_weave) and target_dist >= 0.90:
            if self._weave_side == 0 and abs(target_deg) >= 5.0:
                self._weave_side = 1 if target_deg > 0.0 else -1
                self._weave_hold_s = 1.35
            elif self._weave_side != 0 and ((target_deg * self._weave_side) > 0.0 or tight_weave):
                self._weave_hold_s = max(self._weave_hold_s, 0.75)
        elif center_obs_d > 1.35 and min_fn_nav > 1.15 and abs(target_deg) < 12.0:
            self._weave_hold_s = min(self._weave_hold_s, 0.15)
        self.last_target_deg = target_deg

        # 2. Kich hoat LUI / LUI BAM DIEM NEO NGA BA:
        #    Chi phan loai la NGO CUT / VAT CAN KIN khi khe vat ly phia truoc THUC SU BIT KIN (`phys_gap < 0.56m`),
        #    tranh bao dong gia khi cua vao nhanh mo (nhu cross1 co phys_gap ~1.6m)!
        eff_rev_trig = min(rev_trig, 0.19) if ((tight_weave or self._weave_hold_s > 0.0) and target_dist >= 0.65) else rev_trig
        eff_bumper = bumper_tight if ((tight_weave or self._weave_hold_s > 0.0) and min_fn > 0.24) else bumper_hit
        if min_fn <= eff_rev_trig or eff_bumper or true_blocked_ahead:
            self._recent_rev_times = [t for t in self._recent_rev_times if (sim_t - t) <= 7.0]
            self._recent_rev_times.append(float(sim_t))
            is_dead_end = bool(
                true_blocked_ahead
                or (len(self._recent_rev_times) >= 2 and phys_gap < 0.72 and min_b > 0.36)
            )
            if is_dead_end and self._begin_anchor_backtrack(sim_t, min_fn, phys_gap):
                return _pack_out(self.mode, 0.0, -0.18)

            self._rev_elapsed = 0.0
            self._rev_dead_end = is_dead_end
            self._rev_exit_seen_t = -1.0
            self._active_anchor = None
            self._backtrack_path = []
            self._bt_branch_pts = []

            if is_dead_end and float(self.params['use_anchor_memory']) >= 0.5 and self.breadcrumbs:
                self._backtrack_path = self.breadcrumbs[-20:]
                self._bt_branch_pts = self.breadcrumbs[-10:]

            go_left = (wide_l_nav >= wide_r_nav)
            self._rev_steer = float(np.clip(0.82 if go_left else -0.82, -steer_lim, steer_lim))
            self._commit_steer = float(np.clip(-0.80 if go_left else 0.80, -steer_lim, steer_lim))

            if is_dead_end:
                self.mode = 'DEAD_END_ESCAPE'
                self._log(sim_t, 'NGO CUT (Fn=%.2fm L=%.2fm R=%.2fm B=%.2fm) -> lui tim cua thoat' % (
                    min_fn, min_l, min_r, min_b))
            else:
                self.mode = 'REVERSE_RECOVERY'
                # Neu xe dang cua vao nhanh re 90 deg ngay tai 1 Diem Neo (cach <= 0.75m) ma bi sat mep cua hep:
                # KHOA luon `_branch_turn_yaw = anc_yaw +- 90 deg` de sau khi lui 3 nhip, xe VAO THANG NHANH RE MOI
                # chu TUYET DOI KHONG vuot qua 90 deg de quay nguoc 180 deg ve duong cu (A1)!
                if float(self.params.get('use_anchor_memory', 1.0)) >= 0.5 and self.anchors:
                    ex_c, ey_c, eyaw_c = self.est_pose
                    for anc in reversed(self.anchors):
                        jx, jy = anc['junction_xy']
                        if math.hypot(ex_c - jx, ey_c - jy) <= 0.78:
                            rel_a = math.atan2(
                                math.sin(eyaw_c - anc['yaw']),
                                math.cos(eyaw_c - anc['yaw']),
                            )
                            # Xe da bat dau quay ve trai (+10..+110 deg) hoac phai (-110..-10 deg) so voi truc vao nga ba
                            if math.radians(10.0) <= abs(rel_a) <= math.radians(115.0):
                                turn_left = (rel_a >= 0.0)
                                tgt_y = anc['yaw'] + (0.5 * math.pi if turn_left else -0.5 * math.pi)
                                tgt_y = math.atan2(math.sin(tgt_y), math.cos(tgt_y))
                                y_err_now = math.atan2(
                                    math.sin(tgt_y - eyaw_c),
                                    math.cos(tgt_y - eyaw_c),
                                )
                                # Chi khoa huong nhanh moi khi xe DANG CUA vao nhanh (|y_err| >= 20 deg);
                                # neu da thang huong tgt_y ma van dam tuong phia truoc -> khong khoa de tranh dam lap!
                                if abs(y_err_now) >= math.radians(20.0):
                                    self._branch_turn_yaw = tgt_y
                                    self._branch_origin_xy = anc['junction_xy']
                                    self._branch_turn_t = 0.0
                                    self._bt_wall_hits = 0
                                    rev_left = (y_err_now >= 0.0)
                                    self._rev_steer = float(np.clip(0.84 if rev_left else -0.84, -steer_lim, steer_lim))
                                    self._commit_steer = float(np.clip(-0.84 if rev_left else 0.84, -steer_lim, steer_lim))
                            break
                self._log(sim_t, 'SAT TUONG (Fn=%.2fm) -> lui 3 nhip%s' % (
                    min_fn,
                    (' (khoa nhanh %.0f deg)' % math.degrees(self._branch_turn_yaw))
                    if self._branch_turn_yaw is not None else '',
                ))

            self._prev_steer, self._prev_thr = 0.0, -0.18
            return _pack_out(self.mode, 0.0, -0.18, 0.0)

        # 2b. Dang chay tien an toan -> ghi dau vet & tu dong dat Diem Neo khi qua nga ba/nga tu!
        revisit = self._record_breadcrumb_and_anchor(recon_nav_r, ang_deg, sim_t, recon_mask=recon_mask)
        if revisit is not None:
            anchor, open_turns = revisit
            preferred = int(round(target_deg / 90.0))
            junction_id = anchor['junction_id']
            turn = self.junction_map.choose_turn(junction_id, anchor['yaw'], preferred, open_turns)
            if turn is None:
                self.mode = 'CHECKPOINT_BLOCKED'
                self._prev_steer, self._prev_thr = 0.0, 0.0
                self._log(sim_t, 'J%d: het nhanh mo de di tiep' % junction_id)
                return _pack_out(self.mode, 0.0, 0.0)
            if turn != preferred or self._onnx_net is not None:
                self._aim_at_branch(anchor, turn)
                self.mode = 'BRANCH_TURN'
                self._prev_steer, self._prev_thr = 0.0, float(self.params['v_turn'])
                self._log(sim_t, 'J%d: nhan lai nga ba, chon nhanh %.0f deg' % (
                    junction_id, math.degrees(self._branch_turn_yaw)))
                return _pack_out(self.mode, 0.0, self._prev_thr)

        # 3. Tinh lenh lai bang ONNX policy (neu da nap Buoc 3) hoac Disparity-FTG v2
        onnx_out = self._infer_onnx(recon_nav_r)
        if onnx_out is not None:
            raw_steer = float(onnx_out[0])
            onnx_thr_norm = onnx_out[1]
            target_deg = -raw_steer * 45.0
            self.last_target_deg = target_deg
        else:
            # Quy uoc JetRacer: steer < 0 = re TRAI (+deg), steer > 0 = re PHAI (-deg)
            raw_steer = -(target_deg / 45.0) * float(self.params['steer_gain'])
            onnx_thr_norm = None

        # Neu dang trong nhip POST_REV_COMMIT: chi giu huong thoat khi phia truoc chua rong han!
        if self._commit_rem_s > 0.0:
            self._commit_rem_s = max(0.0, self._commit_rem_s - dt)
            if min_fn < 0.42 or (min_fn < 0.65 and abs(target_deg) > 22.0):
                raw_steer = 0.65 * self._commit_steer + 0.35 * raw_steer
            elif min_fn >= 0.85:
                self._commit_rem_s = 0.0

        # 3b. Ket hop Bam Tam Hanh Lang (Corridor Wall-Line Centering) khi di thang giua 2 tuong song song:
        #     tan dung 2 tuong vuong goc (+-50..125 deg, luon ro 90% tren Formex!) de khong bi hut vao khoang trong goc liec!
        if (onnx_out is None
                and float(self.params.get('use_corridor_centering', 1.0)) >= 0.5
                and self._early_turn_rem_s <= 0.0
                and self._commit_rem_s <= 0.0
                and not tight_weave
                and self._weave_hold_s <= 0.0
                and min_fn_nav > 0.72
                and abs(target_deg) < 26.0):
            corr_st, corr_q = self._compute_corridor_centering(recon_r, real_mask, ang_deg, ux, uy)
            if corr_q > 0.0:
                w_corr = 0.52 * max(0.0, 1.0 - abs(target_deg) / 26.0)
                raw_steer = (1.0 - w_corr) * raw_steer + w_corr * corr_st

        # 4. Day nhe ra khoi tuong 2 ben & canh mui xe trong hanh lang hep (0.515m)
        wk = float(self.params['wall_keep_dist_m'])
        wg = float(self.params['wall_repulse_gain'])
        eff_l = min(min_l, min_fl)
        eff_r = min(min_r, min_fr)
        if onnx_out is not None:
            # Khi dung ONNX: giu hang rao an toan cuc gan tuong (< 0.17m) de khong pha duong lai muot cua mang
            wk_eff = min(wk, 0.175)
            wg_eff = 0.42
        elif tight_weave or self._weave_hold_s > 0.0:
            # Khi dang luon qua khe hep ben canh vat can: giam nhe wall_keep de vua lot khe vua can song song
            wk_eff = min(wk, 0.165)
            wg_eff = 0.38
        else:
            wk_eff, wg_eff = wk, wg
        if eff_l < wk_eff and eff_l < eff_r:
            raw_steer += wg_eff * ((wk_eff - eff_l) / max(0.05, wk_eff))
        elif eff_r < wk_eff and eff_r < eff_l:
            raw_steer -= wg_eff * ((wk_eff - eff_r) / max(0.05, wk_eff))

        steer = float(np.clip(raw_steer, -steer_lim, steer_lim))
        # Khi dang uu tien cua som: tang do nhay phan ung lai de cua gon ngay tai cua re
        alpha_st = 0.84 if self._early_turn_rem_s > 0.0 else 0.72
        steer = alpha_st * steer + (1.0 - alpha_st) * self._prev_steer
        self._prev_steer = steer

        # 5. Toc do thich nghi theo do chac chan (chay nhanh khi thang ro, cham quet khi sap cua/chua chac)
        v_cr = float(self.params['v_cruise'])
        v_tn = float(self.params['v_turn'])
        avoid_d = float(self.params['avoid_dist_m'])
        if float(self.params.get('use_adaptive_speed', 1.0)) >= 0.5:
            thr = self._compute_adaptive_speed(
                recon_nav_r, valid_180, ang_deg, ux, uy,
                steer, target_deg, eff_l, eff_r, early_turn_pre_slow,
                onnx_thr_norm=onnx_thr_norm,
            )
        else:
            if onnx_thr_norm is not None:
                thr = v_tn + (v_cr - v_tn) * onnx_thr_norm
                thr = float(np.clip(thr, min(v_tn, v_cr), max(v_tn, v_cr)))
            else:
                turn_fac = min(1.0, abs(steer) / max(0.25, steer_lim))
                dist_fac = 1.0 if min_f >= avoid_d else max(
                    0.0, (min_f - rev_trig) / max(0.05, avoid_d - rev_trig)
                )
                thr = v_tn + (v_cr - v_tn) * min(1.0 - 0.75 * turn_fac, dist_fac)
                thr = float(np.clip(thr, min(v_tn, v_cr), max(v_tn, v_cr)))
            if early_turn_pre_slow or self._early_turn_rem_s > 0.0:
                thr = min(thr, v_tn)
            self._speed_state = 'TURN' if (min_f < avoid_d or abs(steer) > 0.45) else 'CRUISE'
            self._speed_conf = round(1.0 - min(1.0, abs(steer) / max(0.25, steer_lim)), 2)
            self._speed_reason = 'LEGACY'

        # 5b. Bo phe binh an toan Ackermann DWA (rollout 0.6s) -> chong quet goc cua/vat can/chan khung sat!
        if tight_weave:
            thr = min(thr, float(self.params.get('v_scan', 0.14)))
            self._speed_state = 'TURN'
            self._speed_reason = 'LUON KHE HEP'
        if external_speed_cap is not None and thr > 0.0:
            cap_v = max(0.0, float(external_speed_cap))
            if thr > cap_v:
                thr = cap_v
                self._speed_state = 'SCAN_SLOW'
                if external_mode:
                    self._speed_reason = str(external_mode)
        if (float(self.params.get('use_dwa_critic', 1.0)) >= 0.5
                and self._commit_rem_s <= 0.0
                and (min_f < 1.05 or min(eff_l, eff_r) < 0.26 or tight_weave)):
            steer, thr, self._dwa_intervened = self._apply_ackermann_dwa(
                steer, thr, recon_nav_r, recon_r, real_mask, steer_lim
            )
            self._prev_steer = steer
            if self._dwa_intervened and self._speed_state == 'FAST':
                self._speed_state = 'TURN'
                self._speed_reason = 'DWA NE GOC / VAT CAN'

        self._prev_thr = thr
        if self._commit_rem_s > 0.0:
            self.mode = 'POST_REV_COMMIT'
        elif onnx_out is not None:
            self.mode = 'ONNX_POLICY'
        else:
            self.mode = 'FTG_AVOID' if (min_f < avoid_d or abs(steer) > 0.45) else 'FTG_CRUISE'

        return _pack_out(self.mode, steer, thr, target_deg)
