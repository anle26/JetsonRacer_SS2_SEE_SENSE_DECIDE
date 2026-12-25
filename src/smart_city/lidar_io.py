# -*- coding: utf-8 -*-
"""Thu vien doc, chuan hoa, truc quan hoa va luu tru du lieu LiDAR 2D cho Bai 2 - SENSE.

Tuong thich 100% Python 3.6 (Jetson Nano / JetPack 4.5.1) va Python 3.12 (Windows PC).
Quy uoc goc chuan (ROS REP-103):
  - 0 deg    : THANG PHIA TRUOC mui xe
  - +90 deg  : BEN TRAI xe (CCW)
  - -90 deg  : BEN PHAI xe (CW)
  - +/-180   : PHIA SAU duoi xe

Khi gop tia (downsample), LUON lay `min` trong moi cung goc de KHONG xoa mat
vat manh nhu 4 chan khung sat (~2 cm) tren sa ban thi!
"""

from __future__ import print_function

import csv
import io
import json
import math
import os
import re
import socket
import struct
import threading
import time

try:
    import Queue as queue  # Python 2 fallback
except ImportError:
    import queue

import numpy as np

UDP_MAGIC = b'JRSL'
UDP_VERSION = 1
UDP_HEADER_FMT = '<4sHHIdfffff5fB3x2fI'
UDP_HEADER_SIZE = struct.calcsize(UDP_HEADER_FMT)

CMD_MAGIC = b'JRCM'
CMD_FMT = '<4sdff'
CMD_SIZE = struct.calcsize(CMD_FMT)

EVENT_TAGS = {
    0: 'clean',
    1: 'recovery',
    2: 'obstacle',
    3: 'dead_end',
    4: 'corner_90',
    5: 'calib',
}
EVENT_TAG_BY_NAME = dict((v, k) for k, v in EVENT_TAGS.items())


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _deep_merge_dict(base, extra):
    out = dict(base)
    for k, v in (extra or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def load_sense_config(path=None, tuned_path=None):
    """Doc `configs/sense_config.json` (tu dong merge `configs/sense_tuned.json` neu co)."""
    root = _repo_root()
    if path is None:
        path = os.path.join(root, 'configs', 'sense_config.json')
    with io.open(path, 'r', encoding='utf-8') as fh:
        cfg = json.load(fh)
    if tuned_path is None:
        tuned_path = os.path.join(root, 'configs', 'sense_tuned.json')
    if tuned_path and os.path.isfile(tuned_path):
        try:
            with io.open(tuned_path, 'r', encoding='utf-8') as fh:
                cfg = _deep_merge_dict(cfg, json.load(fh))
        except Exception:
            pass
    return cfg


def save_sense_config(cfg, path=None):
    """Luu config JSON UTF-8."""
    if path is None:
        path = os.path.join(_repo_root(), 'configs', 'sense_tuned.json')
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir and not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    with io.open(path, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps(cfg, ensure_ascii=False, indent=2) + '\n')
    return path


def canonical_angles_deg(n_beams):
    return np.linspace(-180.0, 180.0, int(n_beams), endpoint=False, dtype=np.float32)


def canonical_angles_rad(n_beams):
    return np.deg2rad(canonical_angles_deg(n_beams)).astype(np.float32)


def pack_lidar_udp_packet(seq, ts_unix, angle_min, angle_max, angle_inc,
                          range_min, range_max, ranges, odom=None,
                          odom_valid=False, cmd_vel=None):
    arr = np.asarray(ranges, dtype=np.float32).ravel()
    if arr.size > 4096:
        arr = arr[:4096]
    if odom is None or len(odom) < 5:
        od = (0.0, 0.0, 0.0, 0.0, 0.0)
        od_ok = 0
    else:
        od = (float(odom[0]), float(odom[1]), float(odom[2]),
              float(odom[3]), float(odom[4]))
        od_ok = 1 if odom_valid else 0
    if cmd_vel is None or len(cmd_vel) < 2:
        cv = (0.0, 0.0)
    else:
        cv = (float(cmd_vel[0]), float(cmd_vel[1]))

    hdr = struct.pack(
        UDP_HEADER_FMT,
        UDP_MAGIC, UDP_VERSION, 0,
        int(seq) & 0xFFFFFFFF,
        float(ts_unix),
        float(angle_min), float(angle_max), float(angle_inc),
        float(range_min), float(range_max),
        od[0], od[1], od[2], od[3], od[4],
        int(od_ok),
        cv[0], cv[1],
        int(arr.size),
    )
    return hdr + arr.astype('<f4').tobytes()


def unpack_lidar_udp_packet(payload, ts_mono=None):
    if payload is None or len(payload) < UDP_HEADER_SIZE:
        return None
    fields = struct.unpack(UDP_HEADER_FMT, payload[:UDP_HEADER_SIZE])
    if fields[0] != UDP_MAGIC or fields[1] != UDP_VERSION:
        return None
    n_ranges = int(fields[18])
    expected = UDP_HEADER_SIZE + n_ranges * 4
    if len(payload) < expected or n_ranges <= 0:
        return None
    ranges = np.frombuffer(
        payload, dtype='<f4', count=n_ranges, offset=UDP_HEADER_SIZE
    ).copy()
    return LidarFrame(
        ts_unix=float(fields[4]),
        ts_mono=time.monotonic() if ts_mono is None else float(ts_mono),
        angle_min=float(fields[5]),
        angle_max=float(fields[6]),
        angle_increment=float(fields[7]),
        range_min=float(fields[8]),
        range_max=float(fields[9]),
        ranges=ranges,
        odom=np.array(fields[10:15], dtype=np.float32),
        odom_valid=bool(fields[15]),
        cmd_vel=np.array(fields[16:18], dtype=np.float32),
        seq=int(fields[3]),
    )


def pack_cmd_vel_udp(linear_x, angular_z, ts_unix=None):
    return struct.pack(
        CMD_FMT, CMD_MAGIC,
        time.time() if ts_unix is None else float(ts_unix),
        float(linear_x), float(angular_z),
    )


def unpack_cmd_vel_udp(payload):
    if payload is None or len(payload) < CMD_SIZE:
        return None
    magic, ts_unix, lin_x, ang_z = struct.unpack(CMD_FMT, payload[:CMD_SIZE])
    if magic != CMD_MAGIC:
        return None
    return float(ts_unix), float(lin_x), float(ang_z)


class LidarFrame(object):
    """Mot ban quet LiDAR tho kem trang thai odom/cmd_vel dong bo."""

    def __init__(self, ts_unix, ts_mono, angle_min, angle_max, angle_increment,
                 range_min, range_max, ranges, intensities=None, odom=None,
                 odom_valid=False, cmd_vel=None, seq=0):
        self.ts_unix = float(ts_unix)
        self.ts_mono = float(ts_mono)
        self.angle_min = float(angle_min)
        self.angle_max = float(angle_max)
        self.angle_increment = float(angle_increment)
        self.range_min = float(range_min)
        self.range_max = float(range_max)
        self.ranges = np.asarray(ranges, dtype=np.float32)
        self.intensities = None if intensities is None else np.asarray(intensities, dtype=np.float32)
        if odom is None:
            self.odom = np.zeros(5, dtype=np.float32)
            self.odom_valid = False
        else:
            self.odom = np.asarray(odom, dtype=np.float32).reshape(5)
            self.odom_valid = bool(odom_valid)
        if cmd_vel is None:
            self.cmd_vel = np.zeros(2, dtype=np.float32)
        else:
            self.cmd_vel = np.asarray(cmd_vel, dtype=np.float32).reshape(2)
        self.seq = int(seq)

    def raw_valid_mask(self, min_range_m=None, max_range_m=None):
        rmin = self.range_min if min_range_m is None else float(min_range_m)
        rmax = self.range_max if max_range_m is None else float(max_range_m)
        r = self.ranges
        return np.isfinite(r) & (r >= max(0.02, rmin)) & (r <= rmax)


def resample_scan_minpool(ranges, angle_min, angle_increment, n_beams=180,
                          range_min=0.12, range_max=4.0,
                          angle_offset_deg=0.0, invert_angle=False):
    """Chuan hoa ban quet bat ky ve `n_beams` tia [-180, 180) deg bang min-pool."""
    n_beams = int(n_beams)
    rmax = float(range_max)
    rmin = float(range_min)
    r = np.asarray(ranges, dtype=np.float32).ravel()
    out = np.full(n_beams, rmax, dtype=np.float32)
    valid_out = np.zeros(n_beams, dtype=np.uint8)
    if r.size == 0 or abs(float(angle_increment)) < 1e-9:
        return out, valid_out

    idx = np.arange(r.size, dtype=np.float32)
    ang = float(angle_min) + idx * float(angle_increment)
    if invert_angle:
        ang = -ang
    ang = ang + math.radians(float(angle_offset_deg))
    ang = (ang + math.pi) % (2.0 * math.pi) - math.pi

    good = np.isfinite(r) & (r >= rmin) & (r <= rmax)
    if not np.any(good):
        return out, valid_out

    step = (2.0 * math.pi) / float(n_beams)
    bins = np.floor((ang[good] + math.pi + 0.5 * step) / step).astype(np.int32) % n_beams
    np.minimum.at(out, bins, r[good])
    valid_out[bins] = 1
    return out, valid_out


def resample_frame(frame, n_beams=180, min_range_m=0.12, max_range_m=4.0,
                   angle_offset_deg=0.0, invert_angle=False):
    rmin = max(float(min_range_m), float(frame.range_min))
    rmax = min(float(max_range_m), float(frame.range_max)) if frame.range_max > 0.5 else float(max_range_m)
    return resample_scan_minpool(
        frame.ranges, frame.angle_min, frame.angle_increment,
        n_beams=n_beams, range_min=rmin, range_max=rmax,
        angle_offset_deg=angle_offset_deg, invert_angle=invert_angle,
    )


def compute_sector_stats(ranges_canon, valid_canon,
                         front_cone_deg=(-35.0, 35.0),
                         left_cone_deg=(35.0, 105.0),
                         right_cone_deg=(-105.0, -35.0),
                         back_abs_deg=145.0,
                         max_range_m=4.0):
    n = int(len(ranges_canon))
    ang_deg = canonical_angles_deg(n)
    r = np.asarray(ranges_canon, dtype=np.float32)
    v = np.asarray(valid_canon, dtype=np.uint8) > 0

    def _sector_min(mask):
        sel = mask & v
        if not np.any(sel):
            return float(max_range_m), 0.0
        sub_r = r[sel]
        sub_a = ang_deg[sel]
        k = int(np.argmin(sub_r))
        return float(sub_r[k]), float(sub_a[k])

    m_front = (ang_deg >= float(front_cone_deg[0])) & (ang_deg <= float(front_cone_deg[1]))
    m_left = (ang_deg >= float(left_cone_deg[0])) & (ang_deg <= float(left_cone_deg[1]))
    m_right = (ang_deg >= float(right_cone_deg[0])) & (ang_deg <= float(right_cone_deg[1]))
    m_back = np.abs(ang_deg) >= float(back_abs_deg)

    min_f, ang_f = _sector_min(m_front)
    min_l, ang_l = _sector_min(m_left)
    min_r, ang_r = _sector_min(m_right)
    min_b, ang_b = _sector_min(m_back)
    min_all, ang_all = _sector_min(np.ones(n, dtype=bool))
    return {
        'min_front_m': min_f,
        'front_angle_deg': ang_f,
        'min_left_m': min_l,
        'left_angle_deg': ang_l,
        'min_right_m': min_r,
        'right_angle_deg': ang_r,
        'min_back_m': min_b,
        'back_angle_deg': ang_b,
        'min_all_m': min_all,
        'min_all_angle_deg': ang_all,
        'valid_ratio': float(np.mean(v)) if n > 0 else 0.0,
    }


def render_ascii_radar(ranges_canon, valid_canon, width=49, height=23, max_range_m=2.0):
    grid = [[' ' for _ in range(width)] for _ in range(height)]
    cx = width // 2
    cy = height // 2
    for x in range(width):
        grid[cy][x] = '-'
    for y in range(height):
        grid[y][cx] = '|'
    grid[cy][cx] = '^'

    n = len(ranges_canon)
    ang_rad = canonical_angles_rad(n)
    sx = (cx - 1) / float(max_range_m)
    sy = (cy - 1) / float(max_range_m)
    for i in range(n):
        if valid_canon[i] == 0:
            continue
        d = float(ranges_canon[i])
        if d > max_range_m:
            continue
        a = float(ang_rad[i])
        gx = int(round(cx - d * math.sin(a) * sx))
        gy = int(round(cy - d * math.cos(a) * sy))
        if 0 <= gx < width and 0 <= gy < height and not (gx == cx and gy == cy):
            grid[gy][gx] = '!' if d < 0.30 else ('#' if d < 0.70 else '*')

    border = '+' + ('-' * width) + '+'
    lines = [
        '  [FRONT 0 deg = ^ | LEFT +90 | RIGHT -90 | scale=%.1fm | !=<0.3m #=<0.7m]' % max_range_m,
        border,
    ]
    for row in grid:
        lines.append('|' + ''.join(row) + '|')
    lines.append(border)
    return '\n'.join(lines)


def render_radar_bgr(ranges_canon, valid_canon, size=340, max_range_m=2.4,
                     vehicle_len_m=0.25, vehicle_wid_m=0.16,
                     stop_dist_m=0.24, avoid_dist_m=0.72,
                     steer_cmd=0.0, throttle_cmd=0.0, target_angle_deg=None,
                     status_lines=None, recon_canon=None, recon_mask=None,
                     manhattan_segs=None, u_pocket_segs=None, virtual_walls_ego=None):
    import cv2

    img = np.full((size, size, 3), (18, 22, 30), dtype=np.uint8)
    cx = size // 2
    cy = size // 2
    ppm = (size * 0.45) / max(0.5, float(max_range_m))

    r_m = 0.5
    while r_m <= max_range_m + 1e-6:
        rad = int(round(r_m * ppm))
        cv2.circle(img, (cx, cy), rad, (42, 50, 66), 1)
        cv2.putText(img, '%.1fm' % r_m, (cx + 3, max(12, cy - rad + 11)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, (110, 125, 145), 1, cv2.LINE_AA)
        r_m += 0.5

    cv2.circle(img, (cx, cy), int(round(stop_dist_m * ppm)), (50, 50, 160), 1)
    cv2.circle(img, (cx, cy), int(round(avoid_dist_m * ppm)), (40, 110, 140), 1)

    for deg in (-35.0, 35.0):
        ar = math.radians(deg)
        ex = int(round(cx - math.sin(ar) * max_range_m * ppm))
        ey = int(round(cy - math.cos(ar) * max_range_m * ppm))
        cv2.line(img, (cx, cy), (ex, ey), (55, 65, 85), 1)
    cv2.line(img, (cx, cy), (cx, 12), (65, 85, 110), 1)

    # Tia muc tieu (FTG gap / target heading)
    if target_angle_deg is not None:
        tr = math.radians(float(target_angle_deg))
        tx_g = int(round(cx - math.sin(tr) * min(max_range_m, 1.3) * ppm))
        ty_g = int(round(cy - math.cos(tr) * min(max_range_m, 1.3) * ppm))
        cv2.line(img, (cx, cy), (tx_g, ty_g), (0, 220, 255), 2)

    # Lop tai tao goc liec (mask==2, vang cam) & lop tuong co dinh PersistentOccupancyMap (mask==3, xanh duong)
    if recon_canon is not None and recon_mask is not None:
        r_arr = np.asarray(recon_canon, dtype=np.float32)
        m_arr = np.asarray(recon_mask, dtype=np.uint8)
        sel = (m_arr >= 2) & (r_arr > 0.05) & (r_arr <= max_range_m)
        if np.any(sel):
            ang_r = canonical_angles_rad(len(r_arr))[sel]
            ds = r_arr[sel]
            ms = m_arr[sel]
            pxs = np.rint(cx - ds * np.sin(ang_r) * ppm).astype(np.int32)
            pys = np.rint(cy - ds * np.cos(ang_r) * ppm).astype(np.int32)
            inb = (pxs >= 0) & (pxs < size) & (pys >= 0) & (pys < size)
            for px, py, mk in zip(pxs[inb].tolist(), pys[inb].tolist(), ms[inb].tolist()):
                col_r = (248, 189, 56) if mk == 3 else (11, 158, 245)
                cv2.circle(img, (px, py), 2, col_r, -1)

    r_raw = np.asarray(ranges_canon, dtype=np.float32)
    v_raw = np.asarray(valid_canon, dtype=np.uint8)
    sel_raw = (v_raw != 0) & (r_raw > 0.05) & (r_raw <= max_range_m)
    if np.any(sel_raw):
        ang_rad = canonical_angles_rad(len(r_raw))[sel_raw]
        ds = r_raw[sel_raw]
        pxs = np.rint(cx - ds * np.sin(ang_rad) * ppm).astype(np.int32)
        pys = np.rint(cy - ds * np.cos(ang_rad) * ppm).astype(np.int32)
        inb = (pxs >= 0) & (pxs < size) & (pys >= 0) & (pys < size)
        for px, py, d in zip(pxs[inb].tolist(), pys[inb].tolist(), ds[inb].tolist()):
            col = (40, 50, 255) if d <= stop_dist_m else (
                (0, 200, 255) if d <= avoid_dist_m else (80, 235, 120)
            )
            cv2.circle(img, (px, py), 2, col, -1)

    # Ve cac doan tuong thang 0/90 deg Manhattan da noi (xanh la ma #a3e635) de chong duong di fake
    if manhattan_segs:
        for seg in manhattan_segs:
            if len(seg) < 4:
                continue
            x0, y0, x1, y1 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            if max(abs(x0), abs(y0), abs(x1), abs(y1)) > 20.0:
                continue
            p0 = (int(round(cx - y0 * ppm)), int(round(cy - x0 * ppm)))
            p1 = (int(round(cx - y1 * ppm)), int(round(cy - x1 * ppm)))
            cv2.line(img, p0, p1, (53, 230, 163), 2, cv2.LINE_AA)

    # Ve 3 vach tuong cua ngo cut chu U kin phia truoc (do hong #f43f5e)
    if u_pocket_segs:
        for seg in u_pocket_segs:
            if len(seg) < 4:
                continue
            x0, y0, x1, y1 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            if max(abs(x0), abs(y0), abs(x1), abs(y1)) > 20.0:
                continue
            p0 = (int(round(cx - y0 * ppm)), int(round(cy - x0 * ppm)))
            p1 = (int(round(cx - y1 * ppm)), int(round(cy - x1 * ppm)))
            cv2.line(img, p0, p1, (94, 63, 244), 3, cv2.LINE_AA)

    # Ve Tuong Ao da cam khoa ngo cut (tim magenta #e879f9)
    if virtual_walls_ego:
        for seg in virtual_walls_ego:
            if len(seg) < 4:
                continue
            x0, y0, x1, y1 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            if max(abs(x0), abs(y0), abs(x1), abs(y1)) > 20.0:
                continue
            p0 = (int(round(cx - y0 * ppm)), int(round(cy - x0 * ppm)))
            p1 = (int(round(cx - y1 * ppm)), int(round(cy - x1 * ppm)))
            cv2.line(img, p0, p1, (249, 121, 232), 3, cv2.LINE_AA)

    hw = max(4, int(round(vehicle_wid_m * 0.5 * ppm)))
    hl = max(6, int(round(vehicle_len_m * 0.5 * ppm)))
    cv2.rectangle(img, (cx - hw, cy - hl), (cx + hw, cy + hl), (240, 240, 255), 1)
    cv2.arrowedLine(img, (cx, cy), (cx, cy - hl - 8), (56, 189, 248), 2, tipLength=0.35)

    if abs(throttle_cmd) > 0.02 or abs(steer_cmd) > 0.05:
        s_ang = float(steer_cmd) * math.radians(35.0)
        sign_v = 1.0 if throttle_cmd >= -0.02 else -1.0
        mag = max(18.0, min(55.0, abs(throttle_cmd) * 140.0 + 18.0))
        tx = int(round(cx + sign_v * math.sin(s_ang) * mag))
        ty = int(round(cy - sign_v * math.cos(s_ang) * mag))
        cv2.line(img, (cx, cy), (tx, ty), (255, 120, 255), 2)

    cv2.putText(img, 'TRUOC (0)', (cx - 28, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 210, 240), 1, cv2.LINE_AA)
    cv2.putText(img, 'TRAI (+90)', (4, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (160, 180, 200), 1, cv2.LINE_AA)
    cv2.putText(img, 'PHAI (-90)', (size - 62, cy - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (160, 180, 200), 1, cv2.LINE_AA)

    if status_lines:
        y = size - 6 - (len(status_lines) - 1) * 14
        for line in status_lines:
            cv2.putText(img, str(line), (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (230, 240, 250), 1, cv2.LINE_AA)
            y += 14
    return img


class UdpLidarSource(object):
    """Nhan `/scan` + `/odom` tu `tools/ros_lidar_bridge.py` qua UDP localhost."""

    def __init__(self, host='127.0.0.1', port=5005, cmd_port=5006):
        self.host = str(host)
        self.port = int(port)
        self.cmd_port = int(cmd_port)
        self.backend = 'udp'
        self._sock = None
        self._cmd_sock = None
        self._lock = threading.Lock()
        self._latest = None
        self._count = 0
        self._stopped = False
        self._thread = None
        self.error = None

    def start(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.settimeout(0.2)
        self._cmd_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._stopped = False
        self._thread = threading.Thread(target=self._loop)
        self._thread.daemon = True
        self._thread.start()
        return self

    def _loop(self):
        while not self._stopped:
            try:
                data, _addr = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            except Exception as exc:
                if not self._stopped:
                    self.error = exc
                break
            frame = unpack_lidar_udp_packet(data, ts_mono=time.monotonic())
            if frame is not None:
                with self._lock:
                    self._latest = frame
                    self._count += 1

    def read(self, wait_s=0.0, last_seq=None):
        deadline = time.monotonic() + max(0.0, float(wait_s))
        while True:
            with self._lock:
                fr = self._latest
                cnt = self._count
            if fr is not None and (last_seq is None or cnt != last_seq):
                return fr, cnt
            if time.monotonic() >= deadline:
                return fr, cnt
            time.sleep(0.005)

    def send_cmd_vel(self, linear_x, angular_z):
        if self._cmd_sock is None:
            return False
        try:
            self._cmd_sock.sendto(pack_cmd_vel_udp(linear_x, angular_z), (self.host, self.cmd_port))
            return True
        except Exception:
            return False

    def stop(self):
        self._stopped = True
        for s in (self._sock, self._cmd_sock):
            if s is not None:
                try:
                    s.close()
                except Exception:
                    pass
        self._sock = None
        self._cmd_sock = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


class RospyLidarSource(object):
    def __init__(self, scan_topic='/scan', odom_topic='/odom_ekf',
                 odom_fallback='/odom', cmd_vel_topic='/cmd_vel'):
        self.scan_topic = scan_topic
        self.odom_topic = odom_topic
        self.odom_fallback = odom_fallback
        self.cmd_vel_topic = cmd_vel_topic
        self.backend = 'rospy'
        self._lock = threading.Lock()
        self._latest = None
        self._count = 0
        self._odom = np.zeros(5, dtype=np.float32)
        self._odom_valid = False
        self._cmd_vel = np.zeros(2, dtype=np.float32)
        self._subs = []
        self._pub_cmd = None

    def start(self):
        import rospy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import LaserScan

        if not rospy.core.is_initialized():
            rospy.init_node('sense_lidar_client', anonymous=True, disable_signals=True)
        self._subs.append(rospy.Subscriber(self.scan_topic, LaserScan, self._on_scan, queue_size=2))
        self._subs.append(rospy.Subscriber(self.odom_topic, Odometry, self._on_odom, queue_size=5))
        if self.odom_fallback and self.odom_fallback != self.odom_topic:
            self._subs.append(rospy.Subscriber(self.odom_fallback, Odometry, self._on_odom_fb, queue_size=5))
        self._subs.append(rospy.Subscriber(self.cmd_vel_topic, Twist, self._on_cmd, queue_size=5))
        self._pub_cmd = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)
        return self

    @staticmethod
    def _quat_to_yaw(q):
        return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def _on_odom(self, msg):
        p = msg.pose.pose.position
        yaw = self._quat_to_yaw(msg.pose.pose.orientation)
        tw = msg.twist.twist
        with self._lock:
            self._odom = np.array([p.x, p.y, yaw, tw.linear.x, tw.angular.z], dtype=np.float32)
            self._odom_valid = True

    def _on_odom_fb(self, msg):
        if not self._odom_valid:
            self._on_odom(msg)

    def _on_cmd(self, msg):
        with self._lock:
            self._cmd_vel = np.array([msg.linear.x, msg.angular.z], dtype=np.float32)

    def _on_scan(self, msg):
        ts_u = msg.header.stamp.to_sec() if msg.header.stamp.to_sec() > 0 else time.time()
        with self._lock:
            self._count += 1
            self._latest = LidarFrame(
                ts_unix=ts_u, ts_mono=time.monotonic(),
                angle_min=msg.angle_min, angle_max=msg.angle_max,
                angle_increment=msg.angle_increment,
                range_min=msg.range_min, range_max=msg.range_max,
                ranges=np.asarray(msg.ranges, dtype=np.float32),
                odom=self._odom.copy(), odom_valid=self._odom_valid,
                cmd_vel=self._cmd_vel.copy(), seq=self._count,
            )

    def read(self, wait_s=0.0, last_seq=None):
        deadline = time.monotonic() + max(0.0, float(wait_s))
        while True:
            with self._lock:
                fr = self._latest
                cnt = self._count
            if fr is not None and (last_seq is None or cnt != last_seq):
                return fr, cnt
            if time.monotonic() >= deadline:
                return fr, cnt
            time.sleep(0.005)

    def send_cmd_vel(self, linear_x, angular_z):
        if self._pub_cmd is None:
            return False
        from geometry_msgs.msg import Twist
        tw = Twist()
        tw.linear.x = float(linear_x)
        tw.angular.z = float(angular_z)
        self._pub_cmd.publish(tw)
        return True

    def stop(self):
        for s in self._subs:
            try:
                s.unregister()
            except Exception:
                pass
        self._subs = []


def _rplidar_checksum(data_bytes):
    chk = 0
    for b in bytearray(data_bytes):
        chk ^= b
    return chk & 0xFF


def _rplidar_pwm_cmd(pwm_val):
    pwm_val = max(0, min(1023, int(pwm_val)))
    body = struct.pack('<BBBH', 0xA5, 0xF0, 0x02, pwm_val)
    return body + struct.pack('<B', _rplidar_checksum(body))


def _read_exact(ser, n, timeout_s=1.0):
    buf = bytearray()
    deadline = time.monotonic() + float(timeout_s)
    while len(buf) < n and time.monotonic() < deadline:
        chunk = ser.read(n - len(buf))
        if chunk:
            buf.extend(chunk)
        else:
            time.sleep(0.005)
    return bytes(buf)


RPLIDAR_CMD_STOP = b'\xa5\x25'
RPLIDAR_CMD_SCAN = b'\xa5\x20'
RPLIDAR_CMD_EXPRESS_LEGACY = b'\xa5\x82\x05\x00\x00\x00\x00\x00\x22'
RPLIDAR_DESC_SCAN = b'\xa5\x5a\x05\x00\x00\x40\x81'
RPLIDAR_DESC_EXPRESS_LEGACY = b'\xa5\x5a\x54\x00\x00\x40\x82'


def _find_descriptor(ser, target_desc, timeout_s=1.2):
    """Tim chinh xac 7-byte header SLAMTEC trong luong UART (bo qua byte rac con sot trong FIFO)."""
    buf = bytearray()
    tlen = len(target_desc)
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        avail = getattr(ser, 'in_waiting', 0)
        chunk = ser.read(max(1, min(64, avail)) if avail else 1)
        if chunk:
            buf.extend(chunk)
            idx = buf.find(target_desc)
            if idx >= 0:
                return bytes(buf[idx + tlen:])
            if len(buf) > 512:
                del buf[:-tlen]
        else:
            time.sleep(0.005)
    return None


def _find_any_descriptor(ser, target_descs, timeout_s=1.2):
    """Tim 1 trong nhieu header 7-byte SLAMTEC trong luong UART -> (matched_key, remainder_bytes)."""
    buf = bytearray()
    max_tlen = max(len(d) for d in target_descs.values())
    deadline = time.monotonic() + float(timeout_s)
    while time.monotonic() < deadline:
        avail = getattr(ser, 'in_waiting', 0)
        chunk = ser.read(max(1, min(64, avail)) if avail else 1)
        if chunk:
            buf.extend(chunk)
            best_idx = -1
            best_key = None
            best_len = 0
            for key, desc in target_descs.items():
                idx = buf.find(desc)
                if idx >= 0 and (best_idx < 0 or idx < best_idx):
                    best_idx = idx
                    best_key = key
                    best_len = len(desc)
            if best_key is not None:
                return best_key, bytes(buf[best_idx + best_len:])
            if len(buf) > 512:
                del buf[:-max_tlen]
        else:
            time.sleep(0.005)
    return None, None


def probe_rplidar_serial(port, baudrate):
    """Thu ket noi & gui lenh GET_INFO (`A5 50`) de xac nhan dung RPLIDAR A1/A2/A3/C1."""
    import serial

    ser = None
    info_desc = b'\xa5\x5a\x14\x00\x00\x00\x04'
    try:
        ser = serial.Serial(port, int(baudrate), timeout=0.05)
        try:
            ser.dtr = False
        except Exception:
            pass
        # Gui STOP va doi 0.15s xa sach byte scan cu con sot trong FIFO (khac phuc loi INFO: None khi mo lai!)
        ser.write(b'\xa5\x25')
        time.sleep(0.15)
        ser.reset_input_buffer()
        ser.write(b'\xa5\x50')  # GET_INFO
        rem = _find_descriptor(ser, info_desc, timeout_s=0.7)
        if rem is None:
            return None
        need = 20 - len(rem)
        payload = rem + (_read_exact(ser, need, timeout_s=0.5) if need > 0 else b'')
        if len(payload) >= 20:
            b_arr = bytearray(payload[:20])
            return {
                'port': port,
                'baudrate': int(baudrate),
                'model': int(b_arr[0]),
                'fw_minor': int(b_arr[1]),
                'fw_major': int(b_arr[2]),
                'hw': int(b_arr[3]),
            }
    except Exception:
        return None
    finally:
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
    return None


def auto_detect_rplidar(preferred_port='auto', preferred_baud=0):
    """Tu dong tim cong USB (`/dev/ttyUSB*`, `/dev/ttyACM*`) & toc do baud cua RPLIDAR."""
    import glob as _glob

    ports = []
    if preferred_port and str(preferred_port).lower() != 'auto':
        if os.path.exists(preferred_port):
            ports.append(preferred_port)
    for pat in ('/dev/rplidar*', '/dev/ttyUSB*', '/dev/ttyACM*'):
        for p in sorted(_glob.glob(pat)):
            if p not in ports:
                ports.append(p)

    bauds = []
    if preferred_baud and int(preferred_baud) > 0:
        bauds.append(int(preferred_baud))
    for b in (115200, 256000, 460800):
        if b not in bauds:
            bauds.append(b)

    for p in ports:
        for b in bauds:
            info = probe_rplidar_serial(p, b)
            if info is not None:
                return info
    return None


def parse_rplidar_packet5(pkt5):
    """Giai ma 1 goi 5 byte chuan SLAMTEC RPLIDAR -> (ok, new_scan, quality, angle_deg_cw, dist_m)."""
    b0, b1, b2, b3, b4 = bytearray(pkt5)
    new_scan = bool(b0 & 0x01)
    inv_new = bool((b0 >> 1) & 0x01)
    if (new_scan == inv_new) or ((b1 & 0x01) != 1):
        return False, False, 0, 0.0, 0.0
    angle_deg_cw = float((b2 << 7) | (b1 >> 1)) / 64.0
    if angle_deg_cw > 360.5:
        return False, False, 0, 0.0, 0.0
    quality = int(b0 >> 2)
    dist_m = float(b3 | (b4 << 8)) / 4000.0
    return True, new_scan, quality, angle_deg_cw, dist_m


def parse_rplidar_express_capsule84(pkt84):
    """Giai ma 1 goi Express Scan Legacy 84 byte (SLAMTEC 0x82, 4kHz = 32 tia/capsule).

    Tra ve (ok, new_scan, start_angle_deg_cw, distances_m[32], dthetas_deg[32]).
    """
    if len(pkt84) < 84:
        return False, False, 0.0, None, None
    b = bytearray(pkt84[:84])
    if ((b[0] >> 4) != 0x0A) or ((b[1] >> 4) != 0x05):
        return False, False, 0.0, None, None
    recv_chk = (b[0] & 0x0F) | ((b[1] & 0x0F) << 4)
    calc_chk = 0
    for val in b[2:84]:
        calc_chk ^= val
    if calc_chk != recv_chk:
        return False, False, 0.0, None, None

    new_scan = bool(b[3] & 0x80)
    start_angle_deg = float(b[2] | ((b[3] & 0x7F) << 8)) / 64.0
    if start_angle_deg > 360.5:
        return False, False, 0.0, None, None

    dists = []
    dthetas = []
    for pos in range(16):
        off = 4 + pos * 5
        b0 = b[off]
        b1 = b[off + 1]
        b2 = b[off + 2]
        b3 = b[off + 3]
        b4 = b[off + 4]

        d1_mm = (b0 >> 2) | (b1 << 6)
        s1 = -1.0 if (b0 & 0x02) else 1.0
        dt1_mag = (b4 & 0x0F) | ((b0 & 0x01) << 4)
        dists.append(float(d1_mm) / 1000.0)
        dthetas.append(s1 * (float(dt1_mag) / 8.0))

        d2_mm = (b2 >> 2) | (b3 << 6)
        s2 = -1.0 if (b2 & 0x02) else 1.0
        dt2_mag = ((b4 >> 4) & 0x0F) | ((b2 & 0x01) << 4)
        dists.append(float(d2_mm) / 1000.0)
        dthetas.append(s2 * (float(dt2_mag) / 8.0))
    return True, new_scan, start_angle_deg, dists, dthetas


def unpack_express_capsule_points(prev_cap, curr_cap):
    """Noi suy 32 diem (new_scan_flag, angle_deg_cw, dist_m) tu 2 capsule Express lien tiep."""
    p_new, p_start, p_dists, p_dthetas = prev_cap
    _c_new, c_start, _c_dists, _c_dthetas = curr_cap
    diff_deg = (float(c_start) - float(p_start)) % 360.0
    if diff_deg > 90.0:
        return []
    step_deg = diff_deg / 32.0
    pts = []
    for k in range(32):
        ang_cw = (float(p_start) + step_deg * float(k) - float(p_dthetas[k])) % 360.0
        pts.append((bool(p_new and k == 0), ang_cw, float(p_dists[k])))
    return pts


class SerialRplidarSource(object):
    """Doc truc tiep SLAMTEC RPLIDAR (A1/A2/A3/C1) bang `pyserial` thuan — KHONG can ROS!

    Ho tro 2 che do quet:
      - `scan_mode='express'` (MAC DINH): mo khoa Express Scan 0x82 (4,000 tia/giay = ~500 tia/vong @ 7.9Hz,
        gap 2x Standard!), tu dong fallback an toan ve Standard 0x20 neu firmware khong ho tro!
      - `scan_mode='standard'`: che do chuan 0x20 (2,000 tia/giay = ~250 tia/vong).

    Ho tro `external_power_switch=True` (cong tac nguon vat ly ngoai):
      - Phan mem CHI ket noi / ngat luong du lieu scan (`A5 82` / `A5 20` / `A5 25`),
      - KHONG dat `dtr = True` hay tat motor bang PWM=0 khi ngat ket noi!
    """

    def __init__(self, port='auto', baudrate=0, external_power_switch=True,
                 scan_mode='express', serial_factory=None):
        self.port = str(port or 'auto')
        self.baudrate = int(baudrate or 0)
        self.external_power_switch = bool(external_power_switch)
        self.scan_mode = str(scan_mode or 'express').lower()
        self.active_scan_mode = 'standard'
        self._serial_factory = serial_factory
        self.backend = 'serial'
        self.device_info = None
        self.last_valid_hits = 0
        self.last_raw_pkts = 0
        self._lock = threading.Lock()
        self._latest = None
        self._count = 0
        self._stopped = False
        self._ser = None
        self._thread = None
        self.error = None

    def start(self):
        if self._serial_factory is not None:
            self._ser = self._serial_factory()
            self.device_info = {'port': self.port, 'baudrate': self.baudrate or 115200, 'model': 0x18}
        else:
            import serial as _pyserial

            info = auto_detect_rplidar(preferred_port=self.port, preferred_baud=self.baudrate)
            if info is None:
                raise IOError(
                    'Khong tim thay RPLIDAR! Hay kiem tra: '
                    '(1) Da BAT cong tac nguon vat ly LiDAR chua (dau phai dang quay), '
                    '(2) Day USB LiDAR cam chac vao Jetson.'
                )
            self.device_info = info
            self.port = info['port']
            self.baudrate = info['baudrate']
            self._ser = _pyserial.Serial(self.port, self.baudrate, timeout=0.05)

        try:
            self._ser.dtr = False
        except Exception:
            pass
        self._ser.write(RPLIDAR_CMD_STOP)  # STOP de don luong cu
        time.sleep(0.15)
        if (not self.external_power_switch) and self.device_info and int(self.device_info.get('model', 0)) >= 0x20:
            self._ser.write(_rplidar_pwm_cmd(660))
            time.sleep(0.15)
        self._ser.reset_input_buffer()

        rem = None
        want_express = self.scan_mode in ('express', 'auto')
        if want_express:
            self._ser.write(RPLIDAR_CMD_EXPRESS_LEGACY)
            matched, rem = _find_any_descriptor(
                self._ser,
                {'express': RPLIDAR_DESC_EXPRESS_LEGACY, 'standard': RPLIDAR_DESC_SCAN},
                timeout_s=0.95,
            )
            if matched == 'express':
                self.active_scan_mode = 'express'
            elif matched == 'standard':
                self.active_scan_mode = 'standard'
            else:
                print('[LIDAR] Express 0x82 khong phan hoi tren %s -> fallback sang Standard 0x20!' % self.port)
                self._ser.write(RPLIDAR_CMD_STOP)
                time.sleep(0.10)
                self._ser.reset_input_buffer()
                self._ser.write(RPLIDAR_CMD_SCAN)
                rem = _find_descriptor(self._ser, RPLIDAR_DESC_SCAN, timeout_s=1.2)
                self.active_scan_mode = 'standard'
        else:
            self._ser.write(RPLIDAR_CMD_SCAN)
            rem = _find_descriptor(self._ser, RPLIDAR_DESC_SCAN, timeout_s=1.5)
            self.active_scan_mode = 'standard'

        if rem is None:
            self.stop()
            raise IOError('RPLIDAR (%s @ %d) khong phan hoi lenh SCAN (`A5 82`/`A5 20`). '
                          'Kiem tra cong tac vat ly LiDAR da bat chua!' % (self.port, self.baudrate))

        mode_str = 'EXPRESS 0x82 (4kHz)' if self.active_scan_mode == 'express' else 'STANDARD 0x20 (2kHz)'
        print('[LIDAR] Ket noi RPLIDAR %s @ %d baud (model=0x%02x, %s, cong_tac_ngoai=%s)!' % (
            self.port, self.baudrate, int(self.device_info.get('model', 0)), mode_str, self.external_power_switch))
        self._init_rem = rem
        self._stopped = False
        target = self._loop_express if self.active_scan_mode == 'express' else self._loop
        self._thread = threading.Thread(target=target)
        self._thread.daemon = True
        self._thread.start()
        return self

    def _emit_scan(self, bins, n_raw, n_valid):
        n_b = int(len(bins))
        ang_inc = (2.0 * math.pi) / float(n_b)
        with self._lock:
            self._count += 1
            self.last_raw_pkts = int(n_raw)
            self.last_valid_hits = int(n_valid)
            self._latest = LidarFrame(
                ts_unix=time.time(), ts_mono=time.monotonic(),
                angle_min=-math.pi, angle_max=math.pi - ang_inc,
                angle_increment=ang_inc,
                range_min=0.12, range_max=12.0, ranges=bins.copy(), seq=self._count,
            )

    def _loop_express(self):
        """Vong doc Express Scan Legacy 84-byte (4,000 samples/s -> 720 bin 0.5 deg, giu tron vat manh)."""
        buf = bytearray(getattr(self, '_init_rem', b'') or b'')
        n_bins = 720
        bins = np.full(n_bins, np.inf, dtype=np.float32)
        n_raw = 0
        n_valid = 0
        prev_deg = -1.0
        prev_cap = None
        synced = False
        last_emit_t = time.monotonic()
        try:
            while not self._stopped:
                avail = getattr(self._ser, 'in_waiting', 0)
                to_read = max(84, min(1680, avail)) if avail else 168
                chunk = self._ser.read(to_read)
                if chunk:
                    buf.extend(chunk)
                pos = 0
                blen = len(buf)
                while pos + 84 <= blen:
                    if not synced:
                        ok1, ns1, sa1, d1, dt1 = parse_rplidar_express_capsule84(buf[pos:pos + 84])
                        if not ok1:
                            pos += 1
                            continue
                        # Neu da co du 2 capsule, kiem tra luon sync nibble goi tiep theo de chong bat nham
                        if pos + 86 <= blen:
                            if ((buf[pos + 84] >> 4) != 0x0A) or ((buf[pos + 85] >> 4) != 0x05):
                                pos += 1
                                continue
                        synced = True
                        prev_cap = (ns1, sa1, d1, dt1)
                        pos += 84
                        continue

                    ok, new_s, start_a, dists, dthetas = parse_rplidar_express_capsule84(buf[pos:pos + 84])
                    if not ok:
                        synced = False
                        prev_cap = None
                        pos += 1
                        continue
                    pos += 84
                    curr_cap = (new_s, start_a, dists, dthetas)
                    if prev_cap is None:
                        prev_cap = curr_cap
                        continue

                    pts = unpack_express_capsule_points(prev_cap, curr_cap)
                    prev_cap = curr_cap
                    now_m = time.monotonic()
                    for pt_new, deg_cw, dm in pts:
                        wrapped = (prev_deg > 300.0 and deg_cw < 60.0)
                        if (pt_new or wrapped) and n_raw >= 60:
                            self._emit_scan(bins, n_raw, n_valid)
                            bins.fill(np.inf)
                            n_raw = 0
                            n_valid = 0
                            last_emit_t = now_m
                        elif n_raw >= 80 and (now_m - last_emit_t) >= 0.35:
                            self._emit_scan(bins, n_raw, n_valid)
                            bins.fill(np.inf)
                            n_raw = 0
                            n_valid = 0
                            last_emit_t = now_m

                        prev_deg = deg_cw
                        n_raw += 1
                        if dm >= 0.05:
                            deg_ccw = ((-deg_cw + 180.0) % 360.0) - 180.0
                            bi = int(round((deg_ccw + 180.0) * (float(n_bins) / 360.0))) % n_bins
                            if dm < bins[bi]:
                                bins[bi] = dm
                            n_valid += 1
                if pos > 0:
                    del buf[:pos]
                if not chunk:
                    time.sleep(0.002)
        except Exception as exc:
            if not self._stopped:
                self.error = exc

    def _loop(self):
        buf = bytearray(getattr(self, '_init_rem', b'') or b'')
        bins = np.full(360, np.inf, dtype=np.float32)
        n_raw = 0
        n_valid = 0
        prev_deg = -1.0
        synced = False
        last_emit_t = time.monotonic()
        try:
            while not self._stopped:
                avail = getattr(self._ser, 'in_waiting', 0)
                to_read = max(50, min(1000, avail)) if avail else 120
                chunk = self._ser.read(to_read)
                if chunk:
                    buf.extend(chunk)
                pos = 0
                blen = len(buf)
                while pos + 5 <= blen:
                    if not synced:
                        # Yeu cau 3 goi 5-byte hop le lien tiep de chong bat nham byte rac!
                        if pos + 15 > blen:
                            break
                        p1 = parse_rplidar_packet5(buf[pos:pos + 5])
                        p2 = parse_rplidar_packet5(buf[pos + 5:pos + 10])
                        p3 = parse_rplidar_packet5(buf[pos + 10:pos + 15])
                        if p1[0] and p2[0] and p3[0]:
                            synced = True
                        else:
                            pos += 1
                            continue

                    ok, new_scan, quality, deg_cw, dm = parse_rplidar_packet5(buf[pos:pos + 5])
                    if not ok:
                        synced = False
                        pos += 1
                        continue
                    pos += 5
                    wrapped = (prev_deg > 300.0 and deg_cw < 60.0)
                    now_m = time.monotonic()
                    if (new_scan or wrapped) and n_raw >= 30:
                        self._emit_scan(bins, n_raw, n_valid)
                        bins.fill(np.inf)
                        n_raw = 0
                        n_valid = 0
                        last_emit_t = now_m
                    elif n_raw >= 40 and (now_m - last_emit_t) >= 0.35:
                        self._emit_scan(bins, n_raw, n_valid)
                        bins.fill(np.inf)
                        n_raw = 0
                        n_valid = 0
                        last_emit_t = now_m

                    prev_deg = deg_cw
                    n_raw += 1
                    if quality > 0 and dm >= 0.05:
                        deg_ccw = ((-deg_cw + 180.0) % 360.0) - 180.0
                        bi = int(round(deg_ccw + 180.0)) % 360
                        if dm < bins[bi]:
                            bins[bi] = dm
                        n_valid += 1
                if pos > 0:
                    del buf[:pos]
                if not chunk:
                    time.sleep(0.003)
        except Exception as exc:
            if not self._stopped:
                self.error = exc

    def read(self, wait_s=0.0, last_seq=None):
        deadline = time.monotonic() + max(0.0, float(wait_s))
        while True:
            with self._lock:
                fr = self._latest
                cnt = self._count
            if fr is not None and (last_seq is None or cnt != last_seq):
                return fr, cnt
            if time.monotonic() >= deadline:
                return fr, cnt
            time.sleep(0.005)

    def send_cmd_vel(self, linear_x, angular_z):
        return False

    def stop(self):
        self._stopped = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._ser is not None:
            try:
                self._ser.write(b'\xa5\x25')  # Chi tam dung luong scan
                time.sleep(0.05)
                if not self.external_power_switch:
                    if self.device_info and int(self.device_info.get('model', 0)) >= 0x20:
                        self._ser.write(_rplidar_pwm_cmd(0))
                    self._ser.dtr = True
            except Exception:
                pass
            try:
                self._ser.close()
            except Exception:
                pass
            self._ser = None


class SyntheticLidarSource(object):
    """Nguon LiDAR gia lap hanh lang + tuong + chan khung sat 2cm de test khong can xe."""

    def __init__(self, hz=10.0, n_beams=720, noise_std_m=0.012, dropout_rate=0.02,
                 front_box_dist_m=None, front_box_angle_deg=0.0,
                 sim_angle_offset_deg=0.0, seed=42):
        self.hz = float(hz)
        self.n_beams = int(n_beams)
        self.noise_std_m = float(noise_std_m)
        self.dropout_rate = float(dropout_rate)
        self.front_box_dist_m = front_box_dist_m
        self.front_box_angle_deg = float(front_box_angle_deg)
        self.sim_angle_offset_deg = float(sim_angle_offset_deg)
        self.backend = 'synthetic'
        self._rng = np.random.RandomState(int(seed))
        self._t0 = time.monotonic()
        self._count = 0
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._cmd_lin = 0.25
        self._cmd_ang = 0.0
        self._last_t = None

    def start(self):
        self._t0 = time.monotonic()
        self._last_t = self._t0
        return self

    def _raycast_segments(self, ox, oy, oyaw, segs, angles):
        world_ang = oyaw + angles
        dx = np.cos(world_ang)
        dy = np.sin(world_ang)
        best = np.full(len(angles), 6.0, dtype=np.float32)
        for x1, y1, x2, y2 in segs:
            sx = x2 - x1
            sy = y2 - y1
            rx = x1 - ox
            ry = y1 - oy
            denom = dx * sy - dy * sx
            ok = np.abs(denom) > 1e-7
            t = np.where(ok, (rx * sy - ry * sx) / np.where(ok, denom, 1.0), -1.0)
            u = np.where(ok, (rx * dy - ry * dx) / np.where(ok, denom, 1.0), -1.0)
            hit = ok & (t > 0.05) & (u >= 0.0) & (u <= 1.0)
            best = np.where(hit & (t < best), t.astype(np.float32), best)
        return best

    def _build_frame(self):
        now_m = time.monotonic()
        dt = max(0.01, now_m - (self._last_t or now_m))
        self._last_t = now_m
        t_el = now_m - self._t0

        if self.front_box_dist_m is None:
            v = self._cmd_lin
            w = 0.25 * math.sin(0.8 * t_el) if abs(self._cmd_ang) < 1e-4 else self._cmd_ang
            self._x += v * math.cos(self._yaw) * dt
            self._y += v * math.sin(self._yaw) * dt
            self._yaw = (self._yaw + w * dt + math.pi) % (2.0 * math.pi) - math.pi
        else:
            v, w = 0.0, 0.0

        if self.front_box_dist_m is not None:
            segs = [
                (-2.0, 2.0, 2.5, 2.0), (-2.0, -2.0, 2.5, -2.0),
                (2.5, -2.0, 2.5, 2.0), (-2.0, -2.0, -2.0, 2.0),
            ]
            d0 = float(self.front_box_dist_m)
            a0 = math.radians(self.front_box_angle_deg)
            bx = d0 * math.cos(a0)
            by = d0 * math.sin(a0)
            nx = -math.sin(a0) * 0.07
            ny = math.cos(a0) * 0.07
            segs.append((bx - nx, by - ny, bx + nx, by + ny))
        else:
            segs = [
                (-1.0, 0.27, 2.2, 0.27), (-1.0, -0.27, 2.2, -0.27),
                (2.2, -0.27, 2.2, 0.27), (-1.0, -0.27, -1.0, 0.27),
                (1.10, 0.22, 1.10, 0.24), (1.10, 0.22, 1.12, 0.22),
                (1.10, -0.24, 1.10, -0.22), (1.10, -0.22, 1.12, -0.22),
            ]

        angles_raw = np.linspace(-math.pi, math.pi, self.n_beams, endpoint=False, dtype=np.float32)
        angles_sensor = angles_raw - math.radians(self.sim_angle_offset_deg)
        ranges = self._raycast_segments(0.0, 0.0, 0.0, segs, angles_sensor)
        if self.noise_std_m > 0.0:
            ranges = np.clip(
                ranges + self._rng.normal(0.0, self.noise_std_m, size=ranges.shape).astype(np.float32),
                0.05, 6.0,
            )
        if self.dropout_rate > 0.0:
            drop = self._rng.rand(ranges.size) < self.dropout_rate
            ranges = np.where(drop, np.float32(np.inf), ranges)

        self._count += 1
        return LidarFrame(
            ts_unix=time.time(), ts_mono=now_m,
            angle_min=-math.pi, angle_max=float(angles_raw[-1]),
            angle_increment=float(2.0 * math.pi / self.n_beams),
            range_min=0.12, range_max=6.0, ranges=ranges,
            odom=np.array([self._x, self._y, self._yaw, v, w], dtype=np.float32),
            odom_valid=True, cmd_vel=np.array([v, w], dtype=np.float32),
            seq=self._count,
        )

    def read(self, wait_s=0.0, last_seq=None):
        if wait_s > 0.0:
            time.sleep(min(float(wait_s), 1.0 / max(1.0, self.hz)))
        return self._build_frame(), self._count

    def send_cmd_vel(self, linear_x, angular_z):
        self._cmd_lin = float(linear_x)
        self._cmd_ang = float(angular_z)
        return True

    def stop(self):
        pass


def build_lidar_source(kind='udp', cfg=None, **kwargs):
    lcfg = (cfg or {}).get('lidar', {})
    k = str(kind or lcfg.get('source', 'udp')).lower()
    if k == 'udp':
        return UdpLidarSource(
            host=kwargs.get('host', lcfg.get('udp_host', '127.0.0.1')),
            port=kwargs.get('port', lcfg.get('udp_port', 5005)),
            cmd_port=kwargs.get('cmd_port', lcfg.get('cmd_vel_port', 5006)),
        )
    if k == 'rospy':
        return RospyLidarSource(
            scan_topic=kwargs.get('scan_topic', lcfg.get('scan_topic', '/scan')),
            odom_topic=kwargs.get('odom_topic', lcfg.get('odom_topic', '/odom_ekf')),
            odom_fallback=kwargs.get('odom_fallback', lcfg.get('odom_fallback_topic', '/odom')),
        )
    if k == 'serial':
        return SerialRplidarSource(
            port=kwargs.get('serial_port', lcfg.get('port', 'auto')),
            baudrate=kwargs.get('baudrate', lcfg.get('baudrate', 0)),
            external_power_switch=bool(kwargs.get('external_power_switch', lcfg.get('external_power_switch', True))),
            scan_mode=str(kwargs.get('scan_mode', lcfg.get('scan_mode', 'express'))),
        )
    if k == 'synthetic':
        return SyntheticLidarSource(
            hz=kwargs.get('hz', 10.0),
            front_box_dist_m=kwargs.get('front_box_dist_m', None),
            front_box_angle_deg=kwargs.get('front_box_angle_deg', 0.0),
            sim_angle_offset_deg=kwargs.get('sim_angle_offset_deg', 0.0),
        )
    raise ValueError('Backend LiDAR khong hop le: %s' % k)


def _safe_slug(text, default='session'):
    s = re.sub(r'[^a-zA-Z0-9_-]+', '_', str(text or '').strip().lower()).strip('_')
    return s or default


TELEMETRY_FIELDS = (
    'sample_id', 'ts_unix', 'ts_mono', 'raw_beams', 'valid_ratio',
    'min_front_m', 'min_left_m', 'min_right_m', 'min_back_m',
    'odom_valid', 'odom_x', 'odom_y', 'odom_yaw', 'odom_vx', 'odom_wz',
    'steer_raw', 'throttle_raw', 'steer_cmd', 'throttle_cmd',
    'event_tag', 'event_name',
)


class LidarSessionWriter(object):
    """Ghi 1 session LiDAR dong bo ra `scans.npz` + `telemetry.csv` + `metadata.json`."""

    def __init__(self, out_root, scenario='clean', vehicle_id='jetracer_01',
                 lidar_cfg=None, metadata=None, flush_every=20):
        self.scenario = _safe_slug(scenario, 'clean')
        self.vehicle_id = _safe_slug(vehicle_id, 'jetracer')
        self.lidar_cfg = dict(lidar_cfg or {})
        self.flush_every = max(1, int(flush_every))

        self.angle_offset_deg = float(self.lidar_cfg.get('angle_offset_deg', 0.0))
        self.invert_angle = bool(self.lidar_cfg.get('invert_angle', False))
        self.min_range_m = float(self.lidar_cfg.get('min_range_m', 0.12))
        self.max_range_m = float(self.lidar_cfg.get('max_range_m', 4.0))
        self.front_cone_deg = tuple(self.lidar_cfg.get('front_cone_deg', (-35.0, 35.0)))
        self.left_cone_deg = tuple(self.lidar_cfg.get('left_cone_deg', (35.0, 105.0)))
        self.right_cone_deg = tuple(self.lidar_cfg.get('right_cone_deg', (-105.0, -35.0)))

        stamp = time.strftime('%Y%m%d_%H%M%S')
        folder = '%s_%s_%s' % (self.vehicle_id, self.scenario, stamp)
        self.session_dir = os.path.join(out_root, folder)
        suffix = 1
        while os.path.exists(self.session_dir):
            self.session_dir = os.path.join(out_root, '%s_%d' % (folder, suffix))
            suffix += 1
        os.makedirs(self.session_dir)

        self.csv_path = os.path.join(self.session_dir, 'telemetry.csv')
        self.npz_path = os.path.join(self.session_dir, 'scans.npz')
        self.meta_path = os.path.join(self.session_dir, 'metadata.json')

        self._csv_fh = io.open(self.csv_path, 'w', encoding='utf-8', newline='')
        self._csv_writer = csv.writer(self._csv_fh)
        self._csv_writer.writerow(TELEMETRY_FIELDS)

        self._meta = dict(metadata or {})
        self._meta.update({
            'format_version': 1,
            'vehicle_id': self.vehicle_id,
            'scenario': self.scenario,
            'created_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            'lidar_cfg': {
                'angle_offset_deg': self.angle_offset_deg,
                'invert_angle': self.invert_angle,
                'min_range_m': self.min_range_m,
                'max_range_m': self.max_range_m,
                'front_cone_deg': list(self.front_cone_deg),
                'left_cone_deg': list(self.left_cone_deg),
                'right_cone_deg': list(self.right_cone_deg),
            },
            'angle_convention': 'ROS_REP103_CCW_[-180,+180)_deg_0_is_front',
            'event_tags': EVENT_TAGS,
        })

        self._ts_unix = []
        self._ts_mono = []
        self._raw_beams = []
        self._r360 = []
        self._v360 = []
        self._r180 = []
        self._v180 = []
        self._odom = []
        self._odom_valid = []
        self._cmd = []
        self._event_tag = []
        self.n_written = 0
        self.n_dropped = 0
        self._closed = False
        self._queue = queue.Queue(maxsize=256)
        self._thread = threading.Thread(target=self._loop)
        self._thread.daemon = True
        self._thread.start()

    def write(self, frame, steer_raw=0.0, throttle_raw=0.0,
              steer_cmd=0.0, throttle_cmd=0.0, event_tag=0):
        if self._closed or frame is None:
            return False
        etag = int(EVENT_TAG_BY_NAME.get(event_tag.lower(), 0)) if isinstance(event_tag, str) else int(event_tag)
        try:
            self._queue.put_nowait((frame, float(steer_raw), float(throttle_raw), float(steer_cmd), float(throttle_cmd), etag))
            return True
        except queue.Full:
            self.n_dropped += 1
            return False

    def _process_one(self, item):
        frame, s_raw, t_raw, s_cmd, t_cmd, etag = item
        r360, v360 = resample_frame(
            frame, n_beams=360, min_range_m=self.min_range_m, max_range_m=self.max_range_m,
            angle_offset_deg=self.angle_offset_deg, invert_angle=self.invert_angle,
        )
        r180, v180 = resample_frame(
            frame, n_beams=180, min_range_m=self.min_range_m, max_range_m=self.max_range_m,
            angle_offset_deg=self.angle_offset_deg, invert_angle=self.invert_angle,
        )
        st = compute_sector_stats(
            r360, v360,
            front_cone_deg=self.front_cone_deg, left_cone_deg=self.left_cone_deg,
            right_cone_deg=self.right_cone_deg, max_range_m=self.max_range_m,
        )
        sid = self.n_written
        self._ts_unix.append(frame.ts_unix)
        self._ts_mono.append(frame.ts_mono)
        self._raw_beams.append(int(frame.ranges.size))
        self._r360.append(r360)
        self._v360.append(v360)
        self._r180.append(r180)
        self._v180.append(v180)
        self._odom.append(frame.odom.copy())
        self._odom_valid.append(1 if frame.odom_valid else 0)
        self._cmd.append(np.array([s_raw, t_raw, s_cmd, t_cmd], dtype=np.float32))
        self._event_tag.append(etag)
        od = frame.odom
        self._csv_writer.writerow([
            sid, '%.6f' % frame.ts_unix, '%.6f' % frame.ts_mono, int(frame.ranges.size),
            '%.4f' % st['valid_ratio'], '%.4f' % st['min_front_m'], '%.4f' % st['min_left_m'],
            '%.4f' % st['min_right_m'], '%.4f' % st['min_back_m'], 1 if frame.odom_valid else 0,
            '%.4f' % float(od[0]), '%.4f' % float(od[1]), '%.4f' % float(od[2]),
            '%.4f' % float(od[3]), '%.4f' % float(od[4]),
            '%.4f' % s_raw, '%.4f' % t_raw, '%.4f' % s_cmd, '%.4f' % t_cmd,
            etag, EVENT_TAGS.get(etag, 'unknown'),
        ])
        self.n_written += 1
        if self.n_written % self.flush_every == 0:
            self._csv_fh.flush()

    def _loop(self):
        while True:
            try:
                item = self._queue.get(timeout=0.15)
            except queue.Empty:
                if self._closed:
                    return
                continue
            try:
                self._process_one(item)
            finally:
                self._queue.task_done()

    def close(self, extra_metadata=None):
        if self._closed:
            return self.session_dir
        self._closed = True
        if self._thread.is_alive():
            self._thread.join(timeout=5.0)
        try:
            self._csv_fh.flush()
            self._csv_fh.close()
        except Exception:
            pass
        n = self.n_written
        if n > 0:
            ts_u = np.asarray(self._ts_unix, dtype=np.float64)
            ts_m = np.asarray(self._ts_mono, dtype=np.float64)
            r360 = np.stack(self._r360, axis=0).astype(np.float32)
            v360 = np.stack(self._v360, axis=0).astype(np.uint8)
            r180 = np.stack(self._r180, axis=0).astype(np.float32)
            v180 = np.stack(self._v180, axis=0).astype(np.uint8)
            odom = np.stack(self._odom, axis=0).astype(np.float32)
            odom_v = np.asarray(self._odom_valid, dtype=np.uint8)
            cmd = np.stack(self._cmd, axis=0).astype(np.float32)
            etags = np.asarray(self._event_tag, dtype=np.int16)
            rbeams = np.asarray(self._raw_beams, dtype=np.int32)
            dur = float(ts_m[-1] - ts_m[0]) if n >= 2 else 0.0
            hz = float((n - 1) / dur) if dur > 1e-3 else 0.0
        else:
            ts_u = np.zeros((0,), dtype=np.float64)
            ts_m = np.zeros((0,), dtype=np.float64)
            r360 = np.zeros((0, 360), dtype=np.float32)
            v360 = np.zeros((0, 360), dtype=np.uint8)
            r180 = np.zeros((0, 180), dtype=np.float32)
            v180 = np.zeros((0, 180), dtype=np.uint8)
            odom = np.zeros((0, 5), dtype=np.float32)
            odom_v = np.zeros((0,), dtype=np.uint8)
            cmd = np.zeros((0, 4), dtype=np.float32)
            etags = np.zeros((0,), dtype=np.int16)
            rbeams = np.zeros((0,), dtype=np.int32)
            dur, hz = 0.0, 0.0

        np.savez_compressed(
            self.npz_path,
            timestamps_unix=ts_u, timestamps_mono=ts_m, raw_beam_counts=rbeams,
            angles_360_deg=canonical_angles_deg(360), ranges_360=r360, valid_360=v360,
            angles_180_deg=canonical_angles_deg(180), ranges_180=r180, valid_180=v180,
            odom=odom, odom_valid=odom_v, cmd=cmd, event_tag=etags,
        )
        self._meta['n_samples'] = int(n)
        self._meta['n_dropped'] = int(self.n_dropped)
        self._meta['duration_s'] = round(dur, 3)
        self._meta['avg_hz'] = round(hz, 2)
        if extra_metadata:
            self._meta.update(extra_metadata)
        with io.open(self.meta_path, 'w', encoding='utf-8') as fh:
            fh.write(json.dumps(self._meta, ensure_ascii=False, indent=2) + '\n')
        return self.session_dir


def load_lidar_session(session_dir):
    meta_p = os.path.join(session_dir, 'metadata.json')
    npz_p = os.path.join(session_dir, 'scans.npz')
    if not os.path.isfile(npz_p):
        raise IOError('Khong tim thay scans.npz trong: %s' % session_dir)
    meta = {}
    if os.path.isfile(meta_p):
        with io.open(meta_p, 'r', encoding='utf-8') as fh:
            meta = json.load(fh)
    return meta, dict(np.load(npz_p))
