# -*- coding: utf-8 -*-
"""Tab 2 — Giao dien Bai 2 SENSE (Thuan LiDAR 2D: Chay thi Tu hanh + Thu Data + Map SLAM).

Thiet ke de nhung truc tiep vao `SmartCityHubUI` (Tab 2 ngay ben canh Tab 1 SEE),
hoac mo doc lap khi test rieng Bai 2.

Python 3.6 compatible.
"""

from __future__ import print_function

import csv
import glob
import io
import math
import os
import signal
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from .lidar_io import (
    EVENT_TAG_BY_NAME,
    LidarSessionWriter,
    build_lidar_source,
    compute_sector_stats,
    load_sense_config,
    render_radar_bgr,
    resample_frame,
    save_sense_config,
)
from .sense import (
    LidarGapNavigator,
    _get_unit_rays,
    detect_manhattan_u_pocket,
    extract_manhattan_wall_segments,
    project_manhattan_walls_to_scan,
    reconstruct_sparse_scan,
)
from .sense_web_drive import KeyboardRampController, SenseKeyboardWebServer


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _clip(v, lo, hi):
    return max(lo, min(hi, float(v)))


def _apply_deadzone(val, dz):
    val = _clip(val, -1.0, 1.0)
    dz = _clip(dz, 0.0, 0.9)
    if abs(val) <= dz:
        return 0.0
    out = (abs(val) - dz) / (1.0 - dz)
    return out if val > 0.0 else -out


def shape_gamepad_steer(raw, dz=0.06, max_steer=0.85, expo=0.40):
    s = _apply_deadzone(raw, dz)
    curved = (1.0 - expo) * s + expo * s * s * s
    return curved * float(max_steer)


def shape_gamepad_throttle(raw, dz=0.06, t_min=0.12, t_max=0.30):
    s = _apply_deadzone(raw, dz)
    if s == 0.0:
        return 0.0
    mag = float(t_min) + abs(s) * max(0.0, float(t_max) - float(t_min))
    return mag if s > 0.0 else -mag


SENSE_SLIDER_SPECS = (
    ('v_cruise', 'TOC DO thang nhanh', 0.14, 0.48, 0.01),
    ('v_turn', 'TOC DO cua / ne', 0.12, 0.36, 0.01),
    ('v_scan', 'TOC DO quet cham', 0.10, 0.24, 0.01),
    ('v_reverse', 'TOC DO lui thoat', 0.14, 0.35, 0.01),
    ('steer_gain', 'DO NHAY lai FTG', 0.50, 2.20, 0.05),
    ('bubble_radius_m', 'PHONG vat can (m)', 0.08, 0.32, 0.01),
    ('reverse_trigger_m', 'NGUONG lui (m)', 0.15, 0.45, 0.01),
    ('reverse_duration_s', 'THOI GIAN lui (s)', 0.25, 1.50, 0.05),
    ('checkpoint_back_m', 'LUI CHECKPOINT (m)', 0.09, 0.45, 0.02),
    ('junction_bias', 'UU TIEN nga 3 (-1P/+1T)', -1.0, 1.0, 0.2),
    ('angle_offset_deg', 'GOC LECH LiDAR (deg)', -180.0, 180.0, 1.0),
)


class _SenseRunCsvLogger(object):
    """Ghi log CSV moi luot chay thi Bai 2 SENSE (Muc 8.6e)."""

    HEADER = (
        'ts', 'sim_t', 'seq', 'mode', 'min_front_m', 'min_left_m', 'min_right_m', 'min_back_m',
        'valid_pct', 'target_deg', 'travel_dist_m', 'loop_done',
        'odom_ok', 'odom_x', 'odom_y', 'odom_yaw', 'steer', 'throttle',
        'scan_interval_ms', 'scan_age_ms', 'nav_ms', 'scans_skipped', 'raw_valid_pct',
        'steer_sent', 'throttle_sent', 'drive_ms',
    )

    def __init__(self, log_dir='logs'):
        if not os.path.isdir(log_dir):
            os.makedirs(log_dir)
        self.path = os.path.join(log_dir, 'sense_' + time.strftime('%Y%m%d_%H%M%S') + '.csv')
        self._fh = io.open(self.path, 'w', encoding='utf-8', newline='')
        self._wr = csv.writer(self._fh)
        self._wr.writerow(self.HEADER)
        self._n = 0

    def log(self, row):
        self._wr.writerow(row)
        self._n += 1
        if self._n % 15 == 0:
            self._fh.flush()

    def log_scan_timeout(self, sim_t, gap_s):
        fields = {
            'ts': round(time.time(), 3), 'sim_t': round(sim_t, 3),
            'mode': 'SCAN_TIMEOUT', 'scan_age_ms': round(gap_s * 1000.0, 1),
        }
        self.log([fields.get(name, '') for name in self.HEADER])

    def close(self):
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except Exception:
                pass
            self._fh = None


class SenseLidarUI(object):
    """Panel Bai 2 - SENSE (Thuan LiDAR 2D): chay thi tu hanh + thu data + luu map SLAM."""

    AUTO_SCAN_TIMEOUT_S = 0.75  # Chap nhan mat scan ngan; watchdog PCA mac dinh la 0.8s.
    AUTO_MAX_SCAN_AGE_S = 0.35  # Khong tinh lenh moi tu scan qua 350ms.
    RADAR_INTERVAL_S = 0.45       # ~2.2 Hz khi IDLE de khong nghen WebSocket JupyterLab qua WiFi.
    RADAR_INTERVAL_AUTO_S = 0.65  # ~1.5 Hz khi dang AUTO (giong Tab 1 SEE) de luon realtime, 0 delay.
    RADAR_MAX_STALE_S = 0.75      # Bo qua frame radar cu hon 0.75s, khong gui frame tre len trinh duyet.

    def __init__(self, lidar_source='udp', drive_mode='ros_cmd_vel',
                 shared_driver=None, vehicle_id='jetracer_01',
                 config_path=None, log_dir='logs', widgets_mod=None):
        if widgets_mod is None:
            import ipywidgets as widgets_mod
        self._w = widgets_mod
        self.root_dir = _repo_root()
        self.cfg = load_sense_config(config_path)
        self.lcfg = dict(self.cfg.get('lidar', {}))
        self.ncfg = dict(self.cfg.get('sense_nav', {}))
        self.ccfg = dict(self.cfg.get('collection', {}))
        self.vcfg = dict(self.cfg.get('vehicle_geometry', {}))

        self.lidar_source_kind = str(lidar_source or self.lcfg.get('source', 'udp'))
        self.drive_mode = str(drive_mode)
        self.shared_driver = shared_driver
        self.vehicle_id = str(vehicle_id or self.cfg.get('sensor_profile', {}).get('vehicle_id', 'jetracer_01'))
        self.log_dir = log_dir if os.path.isabs(log_dir) else os.path.join(self.root_dir, log_dir)

        out_cfg = self.ccfg.get('out_dir', 'data/sense_lidar')
        self.data_root = out_cfg if os.path.isabs(out_cfg) else os.path.join(self.root_dir, out_cfg)
        maps_cfg = self.ccfg.get('maps_dir', 'data/sense_maps')
        self.maps_dir = maps_cfg if os.path.isabs(maps_cfg) else os.path.join(self.root_dir, maps_cfg)

        self.nav = LidarGapNavigator(params=self.ncfg)
        self.nav.update_params({
            'max_range_m': float(self.lcfg.get('max_range_m', 4.0)),
            'avoid_dist_m': float(self.ncfg.get('avoid_dist_m', self.lcfg.get('avoid_dist_m', 0.78))),
        })
        self._nav_log_seen = 0

        self.source = None
        self.writer = None
        self._run_logger = None
        self._bag_proc = None
        self._bag_file = ''

        # Trang thai van hanh: 'IDLE' | 'AUTO' (tu hanh) | 'MANUAL' (gamepad) | 'KEYBOARD' (ban phim WASD)
        self.control_state = 'IDLE'
        self.recording = False
        self.current_event = 'clean'
        self._lock = threading.Lock()
        self._running = False
        self._thread = None
        self._radar_thread = None
        self._radar_ready = threading.Event()
        self._radar_stop = threading.Event()
        self._radar_pending = None
        self._start_t = time.monotonic()
        self._last_seq = None
        self._last_scan_t = None
        self._last_auto_scan_t = None
        self._last_ctrl_t = time.monotonic()
        self._scan_dts = []
        self._scans_skipped = 0
        self._scan_timeouts = 0
        self._last_steer_raw = 0.0
        self._last_thr_raw = 0.0
        self._last_steer_cmd = 0.0
        self._last_thr_cmd = 0.0
        self._last_stats = {'min_front_m': 4.0, 'min_left_m': 4.0, 'min_right_m': 4.0, 'min_back_m': 4.0}
        self._last_pts = 0
        self._latest_radar_jpg = b''
        self._log_lines = []
        self._log_dirty = False
        self._radar_busy = False
        self._force_vis = False
        self.kb = KeyboardRampController(
            v_fwd=float(self.ccfg.get('throttle_max', 0.24)),
            v_rev=0.22,
            steer_max=float(self.ccfg.get('steering_max', 0.88)),
        )
        self._kb_server = None

        self._build_widgets()

    def _discover_onnx_policies(self):
        opts = [('Hybrid v3 (FTG + Manhattan + Map + DWA)', '')]
        pattern = os.path.join(self.root_dir, 'models', 'sense_lidar_*.onnx')
        for p in sorted(glob.glob(pattern)):
            opts.append(('ONNX: %s' % os.path.basename(p), p))
        return opts

    def _build_widgets(self):
        w = self._w
        self.img_radar = w.Image(format='jpeg', width=360, height=360)
        self.status_html = w.HTML(
            value=(
                '<div style="padding:6px 10px;border-radius:6px;background:#e2e8f0;color:#0f172a;font-weight:600;">'
                'BAI 2 - SENSE (Thuan LiDAR 2D) | Bat cong tac vat ly LiDAR truoc, roi bam [1. KET NOI LIDAR]'
                '</div>'
            )
        )
        self.log_box = w.HTML(value='<pre style="font-size:11px;max-height:110px;overflow:auto;">Bat cong tac nguon vat ly LiDAR (dau quay deu) -> bam [1. KET NOI LIDAR]...</pre>')

        # Hang nut chinh (giong nhip thao tac Tab 1 SEE! Cong tac vat ly bat/tat nguon LiDAR rieng)
        self.btn_open = w.Button(description='1. KET NOI LIDAR', button_style='info')
        self.btn_auto = w.Button(description='2. CHAY SENSE (TU HANH)', button_style='success', disabled=True)
        self.btn_stop = w.Button(description='DUNG', button_style='warning', disabled=True)
        self.btn_estop = w.Button(description='DUNG KHAN CAP', button_style='danger')
        self.btn_close_lidar = w.Button(description='NGAT KET NOI', button_style='', disabled=True)
        self.btn_save = w.Button(description='LUU CONFIG SENSE', button_style='primary')

        self.btn_open.on_click(self._on_open_lidar)
        self.btn_auto.on_click(self._on_start_auto)
        self.btn_stop.on_click(self._on_stop_drive)
        self.btn_estop.on_click(self._on_estop)
        self.btn_close_lidar.on_click(self._on_close_lidar)
        self.btn_save.on_click(self._on_save_config)

        # ---- SUB-TAB 2A: CHAY THI (5 PHUT TINH CHINH) ----
        self.dd_source = w.Dropdown(
            options=[
                ('RPLIDAR USB truc tiep (auto, KHONG can ROS)', 'serial'),
                ('ROS UDP Bridge (khi chay slam.launch)', 'udp'),
                ('ROS rospy truc tiep', 'rospy'),
                ('Gia lap Synthetic (test khong can xe)', 'synthetic'),
            ],
            value=self.lidar_source_kind if self.lidar_source_kind in ('udp', 'rospy', 'serial', 'synthetic') else 'serial',
            description='Nguon LiDAR:', layout=w.Layout(width='340px'),
            style={'description_width': '105px'},
        )
        init_scan_mode = str(self.lcfg.get('scan_mode', 'express')).lower()
        self.dd_scan_mode = w.Dropdown(
            options=[
                ('Express 4kHz (0x82 - Khuyen dung, 2x tia)', 'express'),
                ('Standard 2kHz (0x20 - Che do cu)', 'standard'),
            ],
            value=init_scan_mode if init_scan_mode in ('express', 'standard') else 'express',
            description='Che do quet:', layout=w.Layout(width='340px'),
            style={'description_width': '105px'},
        )
        self.dd_drive = w.Dropdown(
            options=[
                ('Driver PCA9685 chung (KHONG can ROS)', 'nvidia_shared'),
                ('ROS /cmd_vel (khi chay slam.launch)', 'ros_cmd_vel'),
                ('Dryrun (khong quay banh - test)', 'dryrun'),
            ],
            value=self.drive_mode if self.drive_mode in ('ros_cmd_vel', 'nvidia_shared', 'dryrun') else 'nvidia_shared',
            description='Dieu khien:', layout=w.Layout(width='340px'),
            style={'description_width': '105px'},
        )
        self.dd_policy = w.Dropdown(
            options=self._discover_onnx_policies(),
            value='',
            description='Bo lai:', layout=w.Layout(width='320px'),
            style={'description_width': '110px'},
        )
        self.dd_policy.observe(self._on_policy_change, names='value')
        self.chk_run_bag = w.Checkbox(value=True, description='Tu ghi log CSV + rosbag khi chay thi (Muc 8.6e)')
        self.chk_loop_stop = w.Checkbox(
            value=bool(self.ncfg.get('stop_at_loop_end', False)),
            description='Tu dung khi quay ve diem xuat phat (Odom / Scan-Match)',
        )
        self.chk_loop_stop.observe(self._on_loop_stop_change, names='value')
        self.chk_manhattan = w.Checkbox(
            value=float(self.nav.params.get('use_manhattan_lines', 1.0)) >= 0.5,
            description='Noi tuong thang 0/90 (Manhattan) + chu U 3 mat',
        )
        self.chk_manhattan.observe(self._make_flag_cb('use_manhattan_lines'), names='value')
        self.chk_temporal = w.Checkbox(
            value=float(self.nav.params.get('use_temporal_map', 1.0)) >= 0.5,
            description='Co dinh diem tuong Map 20s (PersistentMap)',
        )
        self.chk_temporal.observe(self._make_flag_cb('use_temporal_map'), names='value')
        self.chk_centering = w.Checkbox(
            value=(float(self.nav.params.get('use_corridor_centering', 1.0)) >= 0.5
                   and float(self.nav.params.get('use_dwa_critic', 1.0)) >= 0.5),
            description='Bam tam 2 tuong + DWA chong quet goc',
        )
        self.chk_centering.observe(self._on_centering_dwa_change, names='value')
        self.chk_anchor = w.Checkbox(
            value=float(self.nav.params.get('use_anchor_memory', 1.0)) >= 0.5,
            description='Checkpoint nga ba + Lui bam vet + Tuong ao',
        )
        self.chk_anchor.observe(self._make_flag_cb('use_anchor_memory'), names='value')

        self.sliders = {}
        slider_widgets = []
        for key, label, mn, mx, step in SENSE_SLIDER_SPECS:
            val = float(self.lcfg.get('angle_offset_deg', 0.0)) if key == 'angle_offset_deg' else float(self.nav.params[key])
            sl = w.FloatSlider(
                value=val, min=mn, max=mx, step=step, description=label,
                style={'description_width': '165px'},
                layout=w.Layout(width='365px'),
                readout_format='.2f' if step < 0.5 else '.0f',
            )
            sl.observe(self._make_slider_cb(key), names='value')
            self.sliders[key] = sl
            slider_widgets.append(sl)

        panel_race = w.VBox(
            [
                self.dd_source, self.dd_scan_mode, self.dd_drive, self.dd_policy,
                self.chk_run_bag, self.chk_loop_stop,
                self.chk_manhattan, self.chk_temporal, self.chk_centering, self.chk_anchor,
            ]
            + slider_widgets
        )

        # ---- SUB-TAB 2B: THU DATA, CALIB & MAP SLAM (BUOC 1) ----
        self.txt_vehicle = w.Text(value=self.vehicle_id, description='Ma xe:', layout=w.Layout(width='280px'))
        self.dd_scenario = w.Dropdown(
            options=['clean', 'recovery', 'obstacles_c1', 'obstacles_c2', 'obstacles_c3', 'dead_end', 'val_test', 'calib'],
            value='clean', description='Kich ban:', layout=w.Layout(width='280px'),
        )
        self.dd_tag = w.ToggleButtons(
            options=['clean', 'recovery', 'obstacle', 'dead_end', 'corner_90'],
            value='clean', description='Tag live:',
            style={'button_width': '68px'},
        )
        self.dd_tag.observe(self._on_tag_change, names='value')
        self.chk_col_bag = w.Checkbox(value=True, description='Ghi song song rosbag (.bag)')
        self.sl_pad_thr = w.FloatSlider(
            value=float(self.ccfg.get('throttle_max', 0.30)), min=0.12, max=0.55, step=0.02,
            description='Ga tay cam:', layout=w.Layout(width='320px'),
        )
        self.sl_pad_str = w.FloatSlider(
            value=float(self.ccfg.get('steering_max', 0.85)), min=0.40, max=1.00, step=0.05,
            description='Lai tay cam:', layout=w.Layout(width='320px'),
        )
        self.btn_kb_web = w.Button(description='MO BAN PHIM WASD (8770)', button_style='info')
        self.kb_link_html = w.HTML(value='<span style="font-size:11px;color:#475569;">Bam nut ben canh de mo trang lai ban phim W/A/S/D tren trinh duyet!</span>')
        self.btn_kb_web.on_click(self._on_open_kb_web)

        self.btn_manual = w.Button(description='BAT LAI TAY CAM', button_style='warning', disabled=True)
        self.btn_rec = w.Button(description='BAT DAU GHI', button_style='success', disabled=True)
        self.btn_stop_rec = w.Button(description='DUNG GHI', button_style='', disabled=True)
        self.txt_map = w.Text(value='saban_sense_base', description='Ten map:', layout=w.Layout(width='230px'))
        self.btn_map = w.Button(description='LUU MAP SLAM', button_style='primary')
        self.gamepad = w.Controller(index=0)

        self.btn_manual.on_click(self._on_toggle_manual)
        self.btn_rec.on_click(self._on_start_rec)
        self.btn_stop_rec.on_click(self._on_stop_rec)
        self.btn_map.on_click(self._on_save_map)

        panel_collect = w.VBox([
            w.HBox([self.btn_kb_web]),
            self.kb_link_html,
            w.HTML('<hr>'),
            self.txt_vehicle,
            self.dd_scenario,
            self.dd_tag,
            self.chk_col_bag,
            self.sl_pad_thr,
            self.sl_pad_str,
            w.HBox([self.btn_manual, self.btn_rec, self.btn_stop_rec]),
            w.HTML('<hr><b>Luu Map SLAM (tu /map cua slam.launch):</b>'),
            w.HBox([self.txt_map, self.btn_map]),
            w.HTML('<hr><b>Tay cam Gamepad (Can TRAI=Ga, Can PHAI=Lai):</b>'),
            self.gamepad,
        ])

        self.sub_tabs = w.Tab(children=[panel_race, panel_collect])
        self.sub_tabs.set_title(0, 'Chay thi (Tu hanh)')
        self.sub_tabs.set_title(1, 'Thu Data & Map SLAM')

        btn_row1 = w.HBox([self.btn_open, self.btn_auto, self.btn_stop, self.btn_estop])
        btn_row2 = w.HBox([self.btn_close_lidar, self.btn_save])
        left_col = w.VBox([self.status_html, self.img_radar, btn_row1, btn_row2, self.log_box])
        right_col = w.VBox([self.sub_tabs])
        self.root = w.HBox([left_col, right_col])

    @property
    def is_armed(self):
        return self.control_state in ('AUTO', 'MANUAL', 'KEYBOARD')

    def _on_open_kb_web(self, _btn=None, port=8770):
        if self._kb_server is None:
            try:
                self._kb_server = SenseKeyboardWebServer(self, host='0.0.0.0', port=int(port)).start()
                url = self._kb_server.url
                self.kb_link_html.value = (
                    '<div style="padding:5px 8px;border-radius:6px;background:#dbeafe;color:#1e3a8a;font-size:12px;">'
                    '<b>DA MO WEB WASD:</b> <a href="%s" target="_blank" style="font-weight:700;">%s</a> '
                    '(mo tab moi -> bam [1. BAT LAI BAN PHIM] -> lai W/A/S/D!)'
                    '</div>' % (url, url)
                )
                self._log('Da mo Web ban phim WASD tai %s' % url)
            except Exception as exc:
                self._log('LOI mo Web WASD: %s' % exc)
        return self._kb_server

    # ---- Adapter cho SenseKeyboardWebServer (chia se chung LiDAR & driver voi Tab 2!) ----
    def handle_keys(self, payload):
        self.kb.update_keys(payload)

    def handle_action(self, body):
        act = str(body.get('action', ''))
        if act == 'arm':
            if not self._running:
                self._on_open_lidar()
            if self._running:
                self.disarm_safe()
                self.kb.reset()
                self.control_state = 'KEYBOARD'
                self._log('BAT LAI BAN PHIM WASD (%s)!' % self.dd_drive.value)
        elif act == 'disarm':
            self.disarm_safe()
            self._log('Tat lai ban phim WASD (ga=0).')
        elif act == 'estop':
            self._on_estop()
        elif act == 'start_rec':
            if not self._running:
                self._on_open_lidar()
            self._on_start_rec()
        elif act == 'stop_rec':
            self._on_stop_rec()
        elif act == 'set_params':
            if 'vehicle_id' in body:
                self.txt_vehicle.value = str(body['vehicle_id'] or 'jetracer_01')
            if 'scenario' in body:
                val = str(body['scenario'] or 'clean')
                if val in ('clean', 'recovery', 'obstacles_c1', 'obstacles_c2', 'obstacles_c3', 'dead_end', 'val_test', 'calib'):
                    self.dd_scenario.value = val
            if 'event_tag' in body:
                tval = str(body['event_tag'] or 'clean')
                if tval in ('clean', 'recovery', 'obstacle', 'dead_end', 'corner_90'):
                    self.dd_tag.value = tval
            if 'v_fwd' in body:
                self.kb.v_fwd = float(body['v_fwd'])
            if 'v_rev' in body:
                self.kb.v_rev = float(body['v_rev'])
            if 'steer_max' in body:
                self.kb.steer_max = float(body['steer_max'])
            if 'steer_ramp_s' in body:
                self.kb.steer_ramp_s = max(0.04, float(body['steer_ramp_s']))
            if 'angle_offset_deg' in body:
                self.lcfg['angle_offset_deg'] = float(body['angle_offset_deg'])
                if 'angle_offset_deg' in self.sliders:
                    self.sliders['angle_offset_deg'].value = float(body['angle_offset_deg'])
        elif act == 'save_config':
            self._on_save_config()

    def get_state(self):
        intervals = tuple(self._scan_dts)
        hz = len(intervals) / sum(intervals) if intervals else 0.0
        rec_n = self.writer.n_written if (self.recording and self.writer is not None) else 0
        return {
            'armed': self.control_state == 'KEYBOARD',
            'recording': bool(self.recording),
            'n_written': int(rec_n),
            'hz': round(hz, 1),
            'scan_gap_max_ms': round(1000.0 * max(intervals, default=0.0), 1),
            'scans_skipped': self._scans_skipped,
            'scan_timeouts': self._scan_timeouts,
            'pts': int(self._last_pts),
            'min_front_m': round(float(self._last_stats['min_front_m']), 3),
            'min_left_m': round(float(self._last_stats['min_left_m']), 3),
            'min_right_m': round(float(self._last_stats['min_right_m']), 3),
            'min_back_m': round(float(self._last_stats['min_back_m']), 3),
            'steer': round(float(self._last_steer_cmd), 3),
            'throttle': round(float(self._last_thr_cmd), 3),
            'vehicle_id': str(self.txt_vehicle.value or 'jetracer_01'),
            'scenario': str(self.dd_scenario.value or 'clean'),
            'event_tag': str(self.current_event or 'clean'),
            'v_fwd': round(float(self.kb.v_fwd), 2),
            'v_rev': round(float(self.kb.v_rev), 2),
            'steer_max': round(float(self.kb.steer_max), 2),
            'steer_ramp_s': round(float(self.kb.steer_ramp_s), 2),
            'angle_offset_deg': round(float(self.lcfg.get('angle_offset_deg', 0.0)), 1),
            'logs': list(reversed(self._log_lines)),
        }

    def get_radar_jpg(self):
        return self._latest_radar_jpg

    def _log(self, msg, defer_ui=False):
        self._log_lines.append('[%s] %s' % (time.strftime('%H:%M:%S'), msg))
        if len(self._log_lines) > 8:
            self._log_lines = self._log_lines[-8:]
        if defer_ui:
            self._log_dirty = True
            return
        self._flush_log_ui()

    def _flush_log_ui(self):
        self._log_dirty = False
        self.log_box.value = '<pre style="font-size:11px;max-height:110px;overflow:auto;">%s</pre>' % (
            '\n'.join(reversed(self._log_lines))
        )

    def _make_slider_cb(self, key):
        def _cb(change):
            val = float(change['new'])
            if key == 'angle_offset_deg':
                self.lcfg['angle_offset_deg'] = val
            else:
                self.nav.update_params({key: val})
        return _cb

    def _on_policy_change(self, change):
        path = str(change['new'] or '')
        if path:
            ok = self.nav.load_onnx_policy(path)
            self._log('Nap model ONNX %s: %s' % (os.path.basename(path), 'OK' if ok else 'LOI -> dung FTG'))
        else:
            self.nav.load_onnx_policy('')
            self._log('Chon bo lai: Disparity-FTG (Baseline)')

    def _on_loop_stop_change(self, change):
        self.nav.update_params({'stop_at_loop_end': 1.0 if change['new'] else 0.0})

    def _make_flag_cb(self, key):
        def _cb(change):
            self.nav.update_params({key: 1.0 if change['new'] else 0.0})
        return _cb

    def _on_centering_dwa_change(self, change):
        v = 1.0 if change['new'] else 0.0
        self.nav.update_params({'use_corridor_centering': v, 'use_dwa_critic': v})

    def _on_tag_change(self, change):
        self.current_event = str(change['new'])
        self._log('Tag su kien -> %s' % self.current_event)

    def _send_drive(self, steer, throttle):
        drv = self.dd_drive.value
        if self.control_state == 'IDLE' or drv == 'dryrun':
            steer, throttle = 0.0, 0.0
        self._last_steer_cmd = float(steer)
        self._last_thr_cmd = float(throttle)
        if drv == 'ros_cmd_vel' and self.source is not None:
            max_lin = float(self.ccfg.get('max_linear_vel_mps', 0.45))
            max_ang = float(self.ccfg.get('max_angular_vel_radps', 2.2))
            self.source.send_cmd_vel(throttle * max_lin, -steer * max_ang)
        elif drv == 'nvidia_shared' and self.shared_driver is not None:
            if abs(steer) < 1e-4 and abs(throttle) < 1e-4:
                self.shared_driver.stop()
            else:
                self.shared_driver.set(float(steer), float(throttle))

    def _read_gamepad(self):
        axes = getattr(self.gamepad, 'axes', None)
        if not axes or len(axes) < 3:
            return 0.0, 0.0, False
        raw_thr = -float(axes[1].value)
        raw_str = float(axes[2].value)
        self._last_steer_raw = raw_str
        self._last_thr_raw = raw_thr
        s = shape_gamepad_steer(
            raw_str,
            dz=float(self.ccfg.get('steering_deadzone', 0.06)),
            max_steer=float(self.sl_pad_str.value),
            expo=float(self.ccfg.get('steering_expo', 0.40)),
        )
        t = shape_gamepad_throttle(
            raw_thr,
            dz=float(self.ccfg.get('throttle_deadzone', 0.06)),
            t_min=float(self.ccfg.get('throttle_min', 0.12)),
            t_max=float(self.sl_pad_thr.value),
        )
        return s, t, True

    def _start_bag(self, bag_path):
        try:
            return subprocess.Popen(
                ['rosbag', 'record', '-O', bag_path, '/scan', '/odom', '/odom_ekf', '/tf', '/cmd_vel'],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
        except OSError:
            return None

    def _stop_bag(self, proc):
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                proc.wait(timeout=4.0)
        except Exception:
            pass

    def _on_open_lidar(self, _btn=None):
        if self._running:
            return
        src_kind = self.dd_source.value
        scan_mode = str(self.dd_scan_mode.value or 'express')
        self.lcfg['scan_mode'] = scan_mode
        try:
            self.source = build_lidar_source(src_kind, cfg=self.cfg, scan_mode=scan_mode)
            self.source.start()
            self._running = True
            self._start_t = time.monotonic()
            self._last_seq = None
            self._last_scan_t = None
            self._scan_dts = []
            self._scans_skipped = self._scan_timeouts = 0
            self._radar_pending = None
            self._radar_ready = threading.Event()
            self._radar_stop = threading.Event()
            self.btn_open.disabled = True
            self.btn_auto.disabled = False
            self.btn_stop.disabled = False
            self.btn_close_lidar.disabled = False
            self.btn_manual.disabled = False
            self.btn_rec.disabled = False
            self._radar_thread = threading.Thread(
                target=self._radar_loop, args=(self._radar_ready, self._radar_stop), daemon=True)
            self._radar_thread.start()
            self._thread = threading.Thread(target=self._loop)
            self._thread.daemon = True
            self._thread.start()
            dev_info = getattr(self.source, 'device_info', None)
            act_mode = getattr(self.source, 'active_scan_mode', '')
            mode_tag = (' %s' % act_mode.upper()) if act_mode else ''
            extra_s = (' [%s @ %d%s]' % (dev_info['port'], dev_info['baudrate'], mode_tag)) if dev_info else ''
            self._log('Da ket noi luong LiDAR (%s%s)!' % (src_kind, extra_s))
            self.status_html.value = (
                '<div style="padding:6px 10px;border-radius:6px;background:#fef3c7;color:#92400e;font-weight:600;">'
                'DA KET NOI LIDAR%s (DANG DUNG) | Drive=%s — Bam [2. CHAY SENSE] hoac sang [Thu Data].'
                '</div>' % (extra_s, self.dd_drive.value)
            )
        except Exception as exc:
            self._log('LOI mo LiDAR: %s' % exc)
            self.status_html.value = '<b style="color:red;">Loi mo LiDAR:</b> %s' % exc

    def _on_close_lidar(self, _btn=None):
        self.disarm_safe()
        self._on_stop_rec()
        self._running = False
        self._radar_stop.set()
        self._radar_ready.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self._radar_thread is not None and self._radar_thread.is_alive():
            self._radar_thread.join(timeout=1.5)
        if self.source is not None:
            try:
                self.source.stop()
            except Exception:
                pass
            self.source = None
        self.btn_open.disabled = False
        self.btn_auto.disabled = True
        self.btn_stop.disabled = True
        self.btn_close_lidar.disabled = True
        self.btn_manual.disabled = True
        self.btn_rec.disabled = True
        self._log('Da dong nguon LiDAR an toan.')

    def _on_start_auto(self, _btn=None):
        if not self._running:
            return
        with self._lock:
            self.nav.reset()
            self._nav_log_seen = 0
            self.control_state = 'AUTO'
            self._start_t = time.monotonic()
            self._last_auto_scan_t = self._start_t
            self._radar_pending = None
            self._force_vis = True
            if self.chk_run_bag.value:
                self._run_logger = _SenseRunCsvLogger(log_dir=self.log_dir)
                if self.dd_source.value in ('udp', 'rospy') and not self.recording:
                    bp = os.path.splitext(self._run_logger.path)[0] + '.bag'
                    self._bag_file = bp
                    self._bag_proc = self._start_bag(bp)
        self.btn_auto.disabled = True
        self.btn_stop.disabled = False
        self.btn_manual.description = 'BAT LAI TAY CAM'
        self.status_html.value = (
            '<div style="padding:6px 10px;border-radius:6px;background:#dcfce7;color:#166534;font-weight:700;">'
            '<b>SENSE [AUTO - DANG CHAY]</b> | Drive=%s — Dang nhan scan LiDAR moi nhat...'
            '</div>' % self.dd_drive.value
        )
        self._log('BAT DAU CHAY TU HANH SENSE (%s)!' % self.dd_drive.value)

    def _on_toggle_manual(self, _btn=None):
        if not self._running:
            return
        if self.control_state == 'MANUAL':
            self.disarm_safe()
            self._log('Tat lai tay cam (ga=0).')
        else:
            self.disarm_safe()
            self.control_state = 'MANUAL'
            self.btn_manual.description = 'TAT LAI TAY CAM'
            self.btn_auto.disabled = False
            self._log('DA BAT LAI TAY CAM (%s)!' % self.dd_drive.value)

    def _on_stop_drive(self, _btn=None):
        self.disarm_safe()
        self._log('Da dung xe an toan (ga=0).')

    def _on_estop(self, _btn=None):
        self.disarm_safe()
        self._log('!!! DUNG KHAN CAP SENSE (GA=0, LAI=0) !!!')
        self.status_html.value = (
            '<div style="padding:6px 10px;border-radius:6px;background:#fee2e2;color:#991b1b;font-weight:700;">'
            'DA DUNG KHAN CAP BAI 2 - SENSE (GA = 0)!'
            '</div>'
        )

    def disarm_safe(self, expected_auto_start=None, scan_gap_s=None):
        """Cat ga ngay lap tuc (duoc goi khi bam DUNG, E-STOP hoac CHUYEN TAB!)."""
        with self._lock:
            if expected_auto_start is not None and (
                    self.control_state != 'AUTO' or self._start_t != expected_auto_start):
                return False
            self.control_state = 'IDLE'
            self._last_auto_scan_t = None
            self.kb.reset()
            rl = self._run_logger
            self._run_logger = None
            bp = self._bag_proc if not self.recording else None
            if not self.recording:
                self._bag_proc = None
            try:
                self._send_drive(0.0, 0.0)
            except Exception:
                pass
        if rl is not None:
            try:
                if scan_gap_s is not None:
                    rl.log_scan_timeout(time.monotonic() - expected_auto_start, scan_gap_s)
            finally:
                rl.close()
        if bp is not None:
            self._stop_bag(bp)
        if self._running:
            self.btn_auto.disabled = False
            self.btn_manual.description = 'BAT LAI TAY CAM'
        return True

    def _on_start_rec(self, _btn=None):
        if self.recording or not self._running:
            return
        with self._lock:
            self.writer = LidarSessionWriter(
                out_root=self.data_root,
                scenario=self.dd_scenario.value,
                vehicle_id=self.txt_vehicle.value or 'jetracer_01',
                lidar_cfg=self.lcfg,
                metadata={
                    'source_backend': self.dd_source.value,
                    'drive_mode': self.dd_drive.value,
                    'sensor_profile': self.cfg.get('sensor_profile', {}),
                },
            )
            self._bag_proc = None
            self._bag_file = ''
            if self.chk_col_bag.value and self.dd_source.value in ('udp', 'rospy'):
                self._bag_file = os.path.join(self.writer.session_dir, 'session.bag')
                self._bag_proc = self._start_bag(self._bag_file)
            self.recording = True
        self.btn_rec.disabled = True
        self.btn_stop_rec.disabled = False
        self._log('DANG GHI DATA -> %s' % os.path.basename(self.writer.session_dir))

    def _on_stop_rec(self, _btn=None):
        if not self.recording:
            return
        with self._lock:
            self.recording = False
            wr = self.writer
            self.writer = None
            bp = self._bag_proc
            bf = self._bag_file
            self._bag_proc = None
            self._bag_file = ''
        self._stop_bag(bp)
        if wr is not None:
            extra = {'rosbag_file': os.path.basename(bf)} if (bf and os.path.isfile(bf)) else {}
            sdir = wr.close(extra_metadata=extra)
            self._log('DA LUU %d scans -> %s' % (wr.n_written, os.path.basename(sdir)))
        if self._running:
            self.btn_rec.disabled = False
        self.btn_stop_rec.disabled = True

    def _on_save_map(self, _btn=None):
        name = (self.txt_map.value or 'saban_sense_base').strip()
        if not os.path.isdir(self.maps_dir):
            os.makedirs(self.maps_dir)
        out_p = os.path.join(self.maps_dir, name)
        try:
            rc = subprocess.call(['rosrun', 'map_server', 'map_saver', '-f', out_p])
            if rc == 0:
                self._log('DA LUU MAP SLAM -> %s.pgm/.yaml' % name)
            else:
                self._log('LOI map_saver (rc=%d) — kiem tra slam.launch!' % rc)
        except OSError as exc:
            self._log('Khong goi duoc rosrun (%s)' % exc)

    def _on_save_config(self, _btn=None):
        payload = {
            'lidar': {
                'angle_offset_deg': float(self.lcfg.get('angle_offset_deg', 0.0)),
                'scan_mode': str(self.dd_scan_mode.value or 'express'),
            },
            'sense_nav': dict(self.nav.params),
        }
        p = save_sense_config(payload)
        self._log('Da luu config SENSE -> %s' % os.path.basename(p))

    def _check_auto_scan_timeout(self, now):
        with self._lock:
            stamp = self._last_auto_scan_t
            if (self.control_state != 'AUTO' or stamp is None
                    or now - stamp < self.AUTO_SCAN_TIMEOUT_S):
                return
            auto_start = self._start_t
        if self.disarm_safe(expected_auto_start=auto_start, scan_gap_s=now - stamp):
            self._scan_timeouts += 1
            self._log('SCAN_TIMEOUT: %.0f ms khong co scan moi da xu ly. Da cat ga.' % (1000.0 * (now - stamp)))
            self.status_html.value = '<b>SENSE [SCAN_TIMEOUT]</b> | Ga=0 | Bam CHAY SENSE khi scan on dinh.'

    def _process_auto_scan(self, fr, r180, v180, dt):
        with self._lock:
            started = time.monotonic()
            if (self.control_state != 'AUTO' or fr.ts_mono < self._start_t
                    or started - fr.ts_mono >= self.AUTO_MAX_SCAN_AGE_S):
                return None
            sim_t = fr.ts_mono - self._start_t
            out = self.nav.step(r180, v180, dt if dt is not None else 0.10, sim_t,
                                odom=fr.odom, odom_valid=fr.odom_valid)
            finished = time.monotonic()
            age = finished - fr.ts_mono
            if age >= self.AUTO_MAX_SCAN_AGE_S:
                return None
            self._send_drive(out['steer'], out['throttle'])
            drive_ms = (time.monotonic() - finished) * 1000.0
            self._last_auto_scan_t = fr.ts_mono
            if self._run_logger is not None:
                st, od = out['stats'], fr.odom
                self._run_logger.log([
                    round(time.time(), 3), round(sim_t, 3), int(fr.seq), out['mode'],
                    round(st['min_front_m'], 3), round(st['min_left_m'], 3),
                    round(st['min_right_m'], 3), round(st['min_back_m'], 3),
                    round(st['valid_ratio'] * 100.0, 1), out['target_deg'],
                    out['travel_dist_m'], int(out['loop_completed']),
                    int(fr.odom_valid), round(float(od[0]), 3), round(float(od[1]), 3),
                    round(float(od[2]), 3), out['steer'], out['throttle'],
                    round(dt * 1000.0, 1) if dt is not None else '', round(age * 1000.0, 1),
                    round((finished - started) * 1000.0, 2),
                    self._scans_skipped, round(float(v180.mean()) * 100.0, 1),
                    round(self._last_steer_cmd, 3), round(self._last_thr_cmd, 3), round(drive_ms, 2),
                ])
            return out

    def _loop(self):
        last_vis = 0.0
        self._last_ctrl_t = time.monotonic()
        while self._running:
            now_c = time.monotonic()
            dt_c = now_c - self._last_ctrl_t
            self._last_ctrl_t = now_c
            if self.control_state == 'KEYBOARD':
                s_k, t_k, _stale = self.kb.step(dt_c, now_mono=now_c)
                self._last_steer_raw, self._last_thr_raw = s_k, t_k
                self._send_drive(s_k, t_k)
            elif self.control_state == 'MANUAL':
                s_m, t_m, _ok = self._read_gamepad()
                self._send_drive(s_m, t_m)

            fr, seq = self.source.read(wait_s=0.025, last_seq=self._last_seq)
            now = time.monotonic()
            self._check_auto_scan_timeout(now)
            if fr is None or seq == self._last_seq:
                continue
            if self._last_seq is not None:
                self._scans_skipped += max(0, seq - self._last_seq - 1)
            self._last_seq = seq
            dt = (fr.ts_mono - self._last_scan_t) if self._last_scan_t is not None else None
            self._last_scan_t = fr.ts_mono
            if dt is not None and dt > 0.0:
                self._scan_dts.append(dt)
                if len(self._scan_dts) > 20:
                    self._scan_dts.pop(0)

            angle_off = float(self.lcfg.get('angle_offset_deg', 0.0))
            inv_ang = bool(self.lcfg.get('invert_angle', False))
            rmin = float(self.lcfg.get('min_range_m', 0.12))
            rmax = float(self.lcfg.get('max_range_m', 4.0))

            r180, v180 = resample_frame(fr, 180, rmin, rmax, angle_off, inv_ang)
            out = self._process_auto_scan(fr, r180, v180, dt) if self.control_state == 'AUTO' else None
            target_deg = None
            nav_mode = 'IDLE'
            travel_m = self.nav.travel_dist_m
            st = out['stats'] if out is not None else compute_sector_stats(r180, v180, max_range_m=rmax)
            if out is not None:
                nav_mode = out['mode']
                target_deg = out['target_deg']
                travel_m = out['travel_dist_m']
                use_s, use_t = out['steer'], out['throttle']
                ev_list = getattr(self.nav, 'event_log', None)
                if ev_list and len(ev_list) > self._nav_log_seen:
                    for ev in ev_list[self._nav_log_seen:]:
                        self._log('[NAV] %s' % ev.get('msg', ''), defer_ui=True)
                    self._nav_log_seen = len(ev_list)
            elif self.control_state == 'AUTO':
                nav_mode = 'WAIT_FRESH_SCAN'
                use_s, use_t = self._last_steer_cmd, self._last_thr_cmd
            elif self.control_state == 'KEYBOARD':
                use_s, use_t = self._last_steer_cmd, self._last_thr_cmd
                nav_mode = 'WASD_KEY'
            elif self.control_state == 'MANUAL':
                use_s, use_t = self._last_steer_cmd, self._last_thr_cmd
                nav_mode = 'MANUAL_PAD'
            else:
                max_lin = max(0.05, float(self.ccfg.get('max_linear_vel_mps', 0.45)))
                max_ang = max(0.20, float(self.ccfg.get('max_angular_vel_radps', 2.2)))
                use_t = _clip(float(fr.cmd_vel[0]) / max_lin, -1.0, 1.0)
                use_s = _clip(-float(fr.cmd_vel[1]) / max_ang, -1.0, 1.0)
            self._last_stats = st

            with self._lock:
                if self.recording and self.writer is not None:
                    self.writer.write(
                        fr,
                        steer_raw=self._last_steer_raw,
                        throttle_raw=self._last_thr_raw,
                        steer_cmd=use_s,
                        throttle_cmd=use_t,
                        event_tag=EVENT_TAG_BY_NAME.get(self.current_event, 0),
                    )

            vis_int = self.RADAR_INTERVAL_AUTO_S if self.control_state == 'AUTO' else self.RADAR_INTERVAL_S
            if (self._force_vis or (now - last_vis >= vis_int)) and not self._radar_busy:
                last_vis = now
                self._force_vis = False
                # Chi giu frame hien thi moi nhat de ve radar khong chan vong dieu khien.
                if out is not None and self.nav.last_recon_r is not None and self.nav.last_recon_mask is not None:
                    ex_v, ey_v, eyaw_v = self.nav.est_pose
                    cv_v, sv_v = math.cos(eyaw_v), math.sin(eyaw_v)
                    vw_ego = []
                    for vw in getattr(self.nav, 'virtual_walls', ()):
                        dx0, dy0 = float(vw[0]) - ex_v, float(vw[1]) - ey_v
                        dx1, dy1 = float(vw[2]) - ex_v, float(vw[3]) - ey_v
                        vw_ego.append((
                            dx0 * cv_v + dy0 * sv_v, -dx0 * sv_v + dy0 * cv_v,
                            dx1 * cv_v + dy1 * sv_v, -dx1 * sv_v + dy1 * cv_v,
                        ))
                    recon_snap = (
                        self.nav.last_recon_r.copy(),
                        self.nav.last_recon_mask.copy(),
                        list(getattr(self.nav, 'last_manhattan_segs', ())),
                        list(getattr(self.nav, 'last_u_pocket_segs', ())),
                        vw_ego,
                    )
                else:
                    recon_snap = None
                self._radar_pending = (
                    fr, (rmin, rmax, angle_off, inv_ang), st, nav_mode, target_deg,
                    travel_m, use_s, use_t, tuple(self._scan_dts), self._start_t,
                    r180.copy(), v180.copy(), recon_snap,
                )
                self._radar_ready.set()

    def _radar_loop(self, ready, stop):
        while not stop.is_set():
            ready.wait()
            ready.clear()
            pending = self._radar_pending
            self._radar_pending = None
            if not stop.is_set() and pending is not None:
                self._radar_busy = True
                try:
                    self._render_radar(stop, *pending)
                except Exception:
                    pass
                finally:
                    self._radar_busy = False

    def _render_radar(self, stop, fr, scan_params, st, nav_mode, target_deg,
                      travel_m, use_s, use_t, scan_dts, auto_start,
                      r180=None, v180=None, recon_snap=None):
        if (time.monotonic() - float(fr.ts_mono)) > self.RADAR_MAX_STALE_S:
            return
        rmin_v, rmax_v = float(scan_params[0]), float(scan_params[1])
        if r180 is not None and v180 is not None:
            r_draw, v_draw = r180, v180
            raw_r = np.asarray(fr.ranges, dtype=np.float32)
            pts = int(np.sum(np.isfinite(raw_r) & (raw_r >= rmin_v) & (raw_r <= rmax_v)))
        else:
            r_draw, v_draw = resample_frame(fr, 180, *scan_params)
            pts = int(v_draw.sum())
        hz = len(scan_dts) / sum(scan_dts) if scan_dts else 0.0
        writer = self.writer
        rec_n = writer.n_written if writer is not None else 0
        man_segs = []
        u_segs = []
        vw_ego = []
        if recon_snap is not None:
            recon_r, recon_m = recon_snap[0], recon_snap[1]
            if len(recon_snap) >= 5:
                man_segs, u_segs, vw_ego = recon_snap[2], recon_snap[3], recon_snap[4]
        elif r180 is not None and v180 is not None:
            rmax_vis = float(scan_params[1])
            recon_r, recon_m = reconstruct_sparse_scan(r180, v180, max_range_m=rmax_vis)
            if float(self.nav.params.get('use_manhattan_lines', 1.0)) >= 0.5:
                ang_deg, ux, uy = _get_unit_rays(len(recon_r))
                phi_est, coh_est = self.nav.scan_matcher._estimate_wall_angle_mod90(recon_r, recon_m)
                phi_m = float(phi_est) if (phi_est is not None and coh_est >= 0.45) else 0.0
                h_segs, v_segs, phi_m = extract_manhattan_wall_segments(
                    recon_r, recon_m, ang_deg, ux, uy, phi_m=phi_m, max_range_m=min(rmax_vis, 3.10)
                )
                man_segs = [
                    (s['x0'], s['y0'], s['x1'], s['y1'], s['axis'])
                    for s in (h_segs + v_segs)
                ]
                recon_r, recon_m = project_manhattan_walls_to_scan(
                    recon_r, recon_m, h_segs, v_segs, ux, uy, max_range_m=rmax_vis
                )
                det_u = detect_manhattan_u_pocket(
                    h_segs, v_segs, phi_m, recon_r, recon_m, ux, uy,
                    max_depth_m=float(self.nav.params.get('deadend_lookahead_m', 2.55)),
                    junction_bias=float(self.nav.params.get('junction_bias', 0.0)),
                )
                if det_u is not None:
                    u_segs = list(det_u['u_segs'])
        else:
            recon_r, recon_m = None, None
        act_mode = getattr(self.source, 'active_scan_mode', '') if self.source is not None else ''
        mode_tag = 'EXP' if act_mode == 'express' else ('STD' if act_mode == 'standard' else '')
        pts_lbl = ('%s %dpts' % (mode_tag, pts)) if mode_tag else ('%d pts' % pts)
        n_pin = int((recon_m == 3).sum()) if recon_m is not None else 0
        pin_s = (' | pin=%d' % n_pin) if n_pin > 0 else ''
        seg_s = (' | seg=%d' % len(man_segs)) if man_segs else ''
        u_s = ' | U-CUT!' if u_segs else ''
        radar = render_radar_bgr(
            r_draw, v_draw, size=312, max_range_m=3.2,
            vehicle_len_m=float(self.vcfg.get('length_m', 0.25)),
            vehicle_wid_m=float(self.vcfg.get('width_m', 0.16)),
            stop_dist_m=float(self.nav.params['reverse_trigger_m']),
            avoid_dist_m=float(self.nav.params['avoid_dist_m']),
            steer_cmd=use_s, throttle_cmd=use_t, target_angle_deg=target_deg,
            recon_canon=recon_r, recon_mask=recon_m,
            manhattan_segs=man_segs, u_pocket_segs=u_segs, virtual_walls_ego=vw_ego,
            status_lines=[
                'F=%.2fm L=%.2fm R=%.2fm B=%.2fm | %.1fHz (%s)%s' % (
                    st['min_front_m'], st['min_left_m'], st['min_right_m'], st['min_back_m'], hz, pts_lbl, pin_s),
                '%s | S=%.1fm%s%s | REC=%s(%d) | lai=%+.2f ga=%+.2f' % (
                    nav_mode, travel_m, seg_s, u_s, 'ON' if self.recording else 'OFF', rec_n, use_s, use_t),
            ],
        )
        ok_jpg, buf = cv2.imencode('.jpg', radar, [int(cv2.IMWRITE_JPEG_QUALITY), 55])
        if stop.is_set():
            return
        if auto_start != self._start_t or (target_deg is not None and self.control_state != 'AUTO'):
            return
        self._last_pts = pts
        if ok_jpg:
            self._latest_radar_jpg = buf.tobytes()
            self.img_radar.value = self._latest_radar_jpg
        if self._log_dirty:
            self._flush_log_ui()

        bg = '#dcfce7' if self.control_state in ('AUTO', 'KEYBOARD') else (
            '#dbeafe' if self.recording else ('#fef3c7' if self.control_state == 'MANUAL' else '#e2e8f0')
        )
        self.status_html.value = (
            '<div style="padding:6px 10px;border-radius:6px;background:%s;color:#0f172a;font-size:12px;">'
            '<b>SENSE [%s]</b> | %.1f Hz (%s%s%s%s) | gap max %.0f ms | bo qua %d scan | F=%.2fm L=%.2fm R=%.2fm | '
            'Odom=%s (S=%.1fm) | lai=%+.2f ga=%+.2f'
            '</div>' % (
                bg, nav_mode, hz, pts_lbl, pin_s, seg_s, u_s, 1000.0 * max(scan_dts, default=0.0), self._scans_skipped,
                st['min_front_m'], st['min_left_m'], st['min_right_m'],
                'OK' if fr.odom_valid else 'NO', travel_m, use_s, use_t,
            )
        )

    def close(self):
        if self._kb_server is not None:
            try:
                self._kb_server.stop()
            except Exception:
                pass
            self._kb_server = None
        self._on_close_lidar()
