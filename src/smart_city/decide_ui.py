# -*- coding: utf-8 -*-
"""Tab 3 — Giao dien Bai 3 DECIDE tren Jetson Nano (LiDAR 2D luon vat can T/P + Camera CHI nhan den xanh/do).

Kien truc an toan, nhe tren Jetson Nano 5W:
  - Dung chung `see_model` (YOLOv5nu TensorRT/ONNX) & `shared_driver` (PCA9685) tu Tab 1 -> KHONG ton them GPU RAM!
  - KHONG chay LaneRoadModel (Model 1) -> giai phong ~50% GPU & giu camera nhan den ~10-15 FPS!
  - LiDAR 2D (`LidarGapNavigator` + RPLIDAR Express 4kHz) dieu khien toan bo do duong & luon vat can T/P.
  - Camera CHI loc `tl_red` / `tl_yellow` / `tl_green` qua `DecideTrafficLightGate` de DUNG/DI!
  - Ghi log CSV Muc 8.6e chung minh su dung dong thoi ca LiDAR + Camera.

Python 3.6 compatible.
"""

from __future__ import print_function

import csv
import io
import os
import threading
import time

import cv2
import numpy as np

from .camera import LatestFrameGrabber, SyncGrabber, build_source
from .decide import (
    DecideLidarCamNavigator,
    detect_cam_deadend_from_frame,
    detect_cam_low_obstacles_from_frame,
    extract_cam_drive_from_lane_ctrl,
    load_decide_config,
)
from .lidar_io import (
    build_lidar_source,
    compute_sector_stats,
    load_sense_config,
    render_radar_bgr,
    resample_frame,
)
from .see_model import SEE_COLORS_BGR, SEE_SHORT

DECIDE_SLIDER_SPECS = (
    ('v_cam_fast', 'TOC DO thang CAM (max 1.00)', 0.22, 1.00, 0.01),
    ('v_cam_corner', 'TOC DO cua CAM', 0.16, 0.70, 0.01),
    ('v_cam_avoid', 'TOC DO LiDAR ne vat can', 0.14, 0.65, 0.01),
    ('v_red_approach', 'TOC DO bo toi den do', 0.10, 0.30, 0.01),
    ('red_stop_cy_px', 'NGUONG dung den (y_px)', 16.0, 90.0, 2.0),
    ('cam_deadend_max_dist_m', 'NGUONG cam goc cut (m)', 0.80, 3.20, 0.05),
    ('lidar_avoid_trigger_m', 'TAM LiDAR ne vat can (m)', 0.60, 2.00, 0.05),
    ('bubble_radius_m', 'BONG vat can (m)', 0.10, 0.22, 0.005),
    ('junction_bias', 'UU TIEN nga re (-1P/+1T)', -1.0, 1.0, 0.2),
    ('angle_offset_deg', 'GOC LECH LiDAR (deg)', -180.0, 180.0, 1.0),
)


class _DecideCsvLogger(object):
    """Ghi log CSV dong bo LiDAR + Camera den giao thong (Muc 8.6e The le FA2026)."""

    HEADER = (
        'ts', 'sim_t', 'lidar_seq', 'cam_seq', 'nav_mode', 'tl_state', 'tl_color',
        'tl_stops', 'min_front_m', 'min_left_m', 'min_right_m', 'target_deg',
        'travel_dist_m', 'steer', 'throttle', 'cam_ms',
    )

    def __init__(self, log_dir='logs'):
        if not os.path.isdir(log_dir):
            os.makedirs(log_dir)
        self.path = os.path.join(log_dir, 'decide_' + time.strftime('%Y%m%d_%H%M%S') + '.csv')
        self._fh = io.open(self.path, 'w', encoding='utf-8', newline='')
        self._wr = csv.writer(self._fh)
        self._wr.writerow(self.HEADER)
        self._n = 0

    def log(self, row):
        self._wr.writerow(row)
        self._n += 1
        if self._n % 15 == 0:
            self._fh.flush()

    def close(self):
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except Exception:
                pass
            self._fh = None


class DecideLidarCamUI(object):
    """Tab 3 — Bai 3 DECIDE: LiDAR 2D luon vat can T/P + Camera chi nhan den xanh/do."""

    def __init__(self, shared_engine=None, lidar_source='serial', drive_mode='nvidia_shared',
                 source_kind='csi', video_path=None, log_dir='logs', widgets_mod=None):
        if widgets_mod is None:
            import ipywidgets as widgets_mod
        self._w = widgets_mod
        self.root_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        self.shared_engine = shared_engine
        self.lidar_source_kind = str(lidar_source or 'serial')
        self.drive_mode = str(drive_mode or 'nvidia_shared')
        self.source_kind = str(source_kind or 'csi')
        self.video_path = video_path
        self.log_dir = log_dir if os.path.isabs(log_dir) else os.path.join(self.root_dir, log_dir)

        self.sense_cfg = load_sense_config()
        self.lcfg = dict(self.sense_cfg.get('lidar', {}))
        self.ncfg = dict(self.sense_cfg.get('sense_nav', {}))
        self.vcfg = dict(self.sense_cfg.get('vehicle_geometry', {}))
        self.dcfg = load_decide_config()
        self.tl_cfg = dict(self.dcfg.get('traffic_light_gate', {}))

        self.nav = DecideLidarCamNavigator(sense_params=self.ncfg, tl_params=self.tl_cfg)
        self.lidar_src = None
        self.cam_grabber = None
        self._owns_cam_grabber = False
        self._run_logger = None

        self._lock = threading.Lock()
        self._nav_lock = threading.Lock()
        self._running = False
        self.armed = False
        self._lidar_thread = None
        self._cam_thread = None
        self._start_t = time.monotonic()
        self._last_lidar_seq = None
        self._last_scan_t = None
        self._latest_lidar_out = None
        self._latest_lidar_t = 0.0
        self._cam_seq = 0
        self._cam_ms = 0.0
        self._latest_tl_dets = []
        self._latest_cam_bgr = None
        self._latest_cam_drive = None
        self._latest_cam_deadend = None
        self._latest_cam_low_obs = []
        self._log_lines = []

        self._build_widgets()

    @property
    def is_armed(self):
        return bool(self.armed)

    def _log(self, msg):
        ts = time.strftime('%H:%M:%S')
        self._log_lines.append('[%s] %s' % (ts, msg))
        if len(self._log_lines) > 12:
            self._log_lines = self._log_lines[-12:]
        self.log_box.value = '<pre style="font-size:11px;max-height:115px;overflow:auto;">%s</pre>' % (
            '\n'.join(self._log_lines)
        )

    def _build_widgets(self):
        w = self._w
        self.img_cam = w.Image(format='jpeg', width=460, height=240)
        self.img_radar = w.Image(format='jpeg', width=260, height=260)
        self.status_html = w.HTML(
            value=(
                '<div style="padding:6px 10px;border-radius:6px;background:#e2e8f0;color:#0f172a;font-weight:600;">'
                'BAI 3 - DECIDE (LiDAR luon vat can T/P + Camera CHI den xanh/do) | Bam [1. KET NOI LIDAR + CAM]'
                '</div>'
            )
        )
        self.log_box = w.HTML(value='<pre style="font-size:11px;max-height:115px;overflow:auto;">San sang Bai 3 DECIDE...</pre>')

        self.btn_open = w.Button(description='1. KET NOI LIDAR + CAM', button_style='info')
        self.btn_run = w.Button(description='2. CHAY DECIDE', button_style='success', disabled=True)
        self.btn_stop = w.Button(description='DUNG', button_style='warning', disabled=True)
        self.btn_estop = w.Button(description='DUNG KHAN CAP', button_style='danger')
        self.btn_close = w.Button(description='NGAT KET NOI', button_style='', disabled=True)

        self.btn_open.on_click(self._on_open)
        self.btn_run.on_click(self._on_run)
        self.btn_stop.on_click(self._on_stop)
        self.btn_estop.on_click(self._on_estop)
        self.btn_close.on_click(self._on_close)

        self.chk_cam_primary = w.Checkbox(value=True, description='Camera dan duong chinh (chay nhanh) + LiDAR ne vat can')
        self.chk_cam_primary.observe(self._on_cam_primary_toggle, names='value')
        self.chk_cam_low_obs = w.Checkbox(value=True, description='Camera nhan dien & ne VAT CAN THAP (< LiDAR 15cm)')
        self.chk_cam_low_obs.observe(self._on_cam_low_obs_toggle, names='value')
        self.chk_tl_cam = w.Checkbox(value=True, description='Bat Camera nhan dien DEN XANH/DO (15s/15s)')
        self.chk_tl_cam.observe(self._on_tl_toggle, names='value')
        self.chk_cam_de = w.Checkbox(value=True, description='Bat Camera phat hien GOC CUT (theo nguong m)')
        self.chk_cam_de.observe(self._on_cam_de_toggle, names='value')
        self.dd_lidar = w.Dropdown(
            options=[
                ('RPLIDAR USB Express 4kHz (khuyen dung)', 'serial'),
                ('ROS UDP Bridge', 'udp'),
                ('Gia lap Synthetic', 'synthetic'),
            ],
            value=self.lidar_source_kind if self.lidar_source_kind in ('serial', 'udp', 'synthetic') else 'serial',
            description='Nguon LiDAR:', layout=w.Layout(width='340px'),
            style={'description_width': '100px'},
        )
        self.dd_drive = w.Dropdown(
            options=[
                ('Driver PCA9685 chung', 'nvidia_shared'),
                ('Dryrun (khong quay banh)', 'dryrun'),
            ],
            value=self.drive_mode if self.drive_mode in ('nvidia_shared', 'dryrun') else 'nvidia_shared',
            description='Dieu khien:', layout=w.Layout(width='340px'),
            style={'description_width': '100px'},
        )

        sliders = []
        for key, label, mn, mx, step in DECIDE_SLIDER_SPECS:
            if key == 'angle_offset_deg':
                val = float(self.lcfg.get('angle_offset_deg', 0.0))
            elif key in self.nav.tl_gate.params:
                val = float(self.nav.tl_gate.params[key])
            else:
                val = float(self.nav.lidar_nav.params[key])
            sl = w.FloatSlider(
                value=val, min=mn, max=mx, step=step, description=label,
                style={'description_width': '165px'}, layout=w.Layout(width='365px'),
                readout_format='.2f' if step < 0.5 else '.0f',
            )
            sl.observe(self._make_slider_cb(key), names='value')
            sliders.append(sl)

        vis_row = w.HBox([self.img_cam, self.img_radar])
        btn_row = w.HBox([self.btn_open, self.btn_run, self.btn_stop, self.btn_estop, self.btn_close])
        left_col = w.VBox([self.status_html, vis_row, btn_row, self.log_box])
        right_col = w.VBox([w.HTML('<b>Tinh chinh nhanh Bai 3 - DECIDE:</b>'), self.chk_cam_primary, self.chk_cam_low_obs, self.chk_tl_cam, self.chk_cam_de, self.dd_lidar, self.dd_drive] + sliders)
        self.root = w.HBox([left_col, right_col])

    def _on_cam_primary_toggle(self, change):
        self.nav.update_params({'use_cam_primary': 1.0 if change['new'] else 0.0})

    def _on_cam_low_obs_toggle(self, change):
        self.nav.update_params({'use_cam_low_obs': 1.0 if change['new'] else 0.0})

    def _on_tl_toggle(self, change):
        self.nav.tl_gate.update_params({'use_tl_camera': 1.0 if change['new'] else 0.0})

    def _on_cam_de_toggle(self, change):
        self.nav.update_params({'use_cam_deadend': 1.0 if change['new'] else 0.0})

    def _make_slider_cb(self, key):
        def _cb(change):
            v = float(change['new'])
            if key == 'angle_offset_deg':
                self.lcfg['angle_offset_deg'] = v
            else:
                self.nav.update_params({key: v})
        return _cb

    def _send_drive(self, steer, throttle):
        if self.dd_drive.value == 'nvidia_shared' and self.shared_engine is not None and self.shared_engine.driver is not None:
            self.shared_engine.driver.set(float(steer), float(throttle))

    def _on_open(self, _btn=None):
        if self._running:
            return
        try:
            self.lidar_src = build_lidar_source(
                self.dd_lidar.value,
                port=self.lcfg.get('port', 'auto'),
                baudrate=int(self.lcfg.get('baudrate', 0)),
                scan_mode=str(self.lcfg.get('scan_mode', 'express')),
                external_power_switch=bool(self.lcfg.get('external_power_switch', True)),
            )
            self.lidar_src.start()
            if self.shared_engine is not None:
                if getattr(self.shared_engine, 'grabber', None) is not None:
                    self.cam_grabber = self.shared_engine.grabber
                    self._owns_cam_grabber = False
                else:
                    src = build_source(self.shared_engine.cfg, self.source_kind, video_path=self.video_path, n_frames=300)
                    g_cls = SyncGrabber if self.source_kind in ('synthetic', 'video') else LatestFrameGrabber
                    self.cam_grabber = g_cls(src).start()
                    self._owns_cam_grabber = True
                    cam_err = getattr(self.cam_grabber, 'error', None)
                    if cam_err is not None:
                        raise RuntimeError('Khong mo duoc camera (%s): %s' % (self.source_kind, cam_err))
            self._running = True
            self._last_lidar_seq = None
            self._last_scan_t = None
            self.btn_open.disabled = True
            self.btn_run.disabled = False
            self.btn_stop.disabled = False
            self.btn_close.disabled = False
            self._cam_thread = threading.Thread(target=self._cam_loop)
            self._cam_thread.daemon = True
            self._cam_thread.start()
            self._lidar_thread = threading.Thread(target=self._lidar_loop)
            self._lidar_thread.daemon = True
            self._lidar_thread.start()
            self._log('DA KET NOI LiDAR (%s) + Camera (%s)!' % (self.dd_lidar.value, self.source_kind))
            self.status_html.value = (
                '<div style="padding:6px 10px;border-radius:6px;background:#fef3c7;color:#92400e;font-weight:600;">'
                'DECIDE DA KET NOI (DANG DUNG) — Bam [2. CHAY DECIDE] de tu hanh LiDAR + Cam Den!'
                '</div>'
            )
        except Exception as exc:
            self._on_close()
            self.status_html.value = '<b style="color:red;">Loi ket noi DECIDE:</b> %s' % exc

    def _on_run(self, _btn=None):
        if not self._running:
            return
        with self._lock:
            self.nav.reset()
            self._start_t = time.monotonic()
            self._run_logger = _DecideCsvLogger(self.log_dir)
            self.armed = True
        self.btn_run.disabled = True
        self.btn_stop.disabled = False
        self._log('BAT DAU CHAY BAI 3 DECIDE (LiDAR + Cam Den Xanh/Do)!')

    def disarm_safe(self):
        with self._lock:
            self.armed = False
            rl = self._run_logger
            self._run_logger = None
            try:
                self._send_drive(0.0, 0.0)
            except Exception:
                pass
        if rl is not None:
            rl.close()
        if self._running:
            self.btn_run.disabled = False
            self.btn_stop.disabled = True

    def _on_stop(self, _btn=None):
        self.disarm_safe()
        self._log('Da dung xe an toan (ga=0).')

    def _on_estop(self, _btn=None):
        self.disarm_safe()
        self._log('!!! DUNG KHAN CAP BAI 3 DECIDE (GA=0) !!!')
        self.status_html.value = (
            '<div style="padding:6px 10px;border-radius:6px;background:#fee2e2;color:#991b1b;font-weight:700;">'
            'DA DUNG KHAN CAP BAI 3 - DECIDE (GA = 0)!'
            '</div>'
        )

    def _on_close(self, _btn=None):
        self.disarm_safe()
        self._running = False
        for th in (self._cam_thread, self._lidar_thread):
            if th is not None and th.is_alive():
                th.join(timeout=1.5)
        self._cam_thread = None
        self._lidar_thread = None
        if self.lidar_src is not None:
            try:
                self.lidar_src.stop()
            except Exception:
                pass
            self.lidar_src = None
        if self.cam_grabber is not None:
            if self._owns_cam_grabber:
                try:
                    self.cam_grabber.stop()
                except Exception:
                    pass
            self.cam_grabber = None
            self._owns_cam_grabber = False
        self.btn_open.disabled = False
        self.btn_run.disabled = True
        self.btn_stop.disabled = True
        self.btn_close.disabled = True

    def _cam_loop(self):
        """Luong Camera ~25-30 Hz: Model 1 Lane BEV (gui lai 30Hz khi duong thoang!) + YOLO den (~10 Hz) + Goc cut."""
        last_ui = 0.0
        last_cam_t = time.monotonic()
        frame_idx = 0
        last_tl_only = []
        last_err_t = 0.0
        proc_w = int(getattr(self.shared_engine, 'proc_w', 320)) if self.shared_engine is not None else 320
        proc_h = int(getattr(self.shared_engine, 'proc_h', 240)) if self.shared_engine is not None else 240
        while self._running:
            t0 = time.monotonic()
            if self.cam_grabber is None or self.shared_engine is None:
                time.sleep(0.08)
                continue
            try:
                raw, _fid = self.cam_grabber.read()
                if raw is None:
                    time.sleep(0.015)
                    continue
                if raw.shape[1] != proc_w or raw.shape[0] != proc_h:
                    raw = cv2.resize(raw, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
                frame_idx += 1
                # 1. Model 1 LaneRoadModel (TensorRT ~9ms) -> Pure Pursuit bam tam duong toc do cao
                cam_drive = None
                logits = None
                ctrl_mod = getattr(self.shared_engine, 'ctrl', None)
                if float(self.nav.arb.params.get('use_cam_primary', 1.0)) >= 0.5:
                    lane_mod = getattr(self.shared_engine, 'lane_model', None)
                    if lane_mod is not None and ctrl_mod is not None:
                        sh = getattr(self.shared_engine, 'lane_shading', None)
                        lane_bgr = sh.apply(raw) if sh is not None else raw
                        logits = lane_mod.infer(lane_bgr)
                        jb = float(self.nav.lidar_nav.params.get('junction_bias', 0.0))
                        cam_drive = extract_cam_drive_from_lane_ctrl(ctrl_mod, logits, lane_bgr, junction_bias=jb)

                pre = getattr(self.shared_engine, 'see_pre', None)
                clean = pre.process(raw) if pre is not None else raw
                # 2. Phat hien goc cut & VAT CAN THAP (< LiDAR 15cm) bang Camera (~1.5ms CPU, 0 GPU!)
                cam_de = detect_cam_deadend_from_frame(clean, params=self.nav.tl_gate.params)
                cam_lo = detect_cam_low_obstacles_from_frame(
                    clean, road_logits=logits, ctrl=ctrl_mod, params=self.nav.low_obs_tracker.params
                )

                # 3. YOLO SEE (~10 Hz, moi 3 frame) CHI loc den Xanh/Do o NUA TREN khung hinh (khong nham vach vang!)
                if (frame_idx % 3) == 1 or not last_tl_only:
                    dets = self.shared_engine.see_model.detect(clean)
                    max_tl_y = float(self.nav.tl_gate.params.get('roi_max_y_frac', 0.62)) * float(clean.shape[0])
                    last_tl_only = [
                        d for d in dets
                        if d.get('class_name') in ('tl_red', 'tl_green')
                        and float(d.get('cy', 0.0)) <= max_tl_y
                    ]
                cam_ms = float(self.shared_engine.see_model.last_infer_ms)
                now = time.monotonic()
                cam_dt = max(0.015, min(0.12, now - last_cam_t))
                last_cam_t = now
                with self._lock:
                    self._latest_tl_dets = list(last_tl_only)
                    self._latest_cam_bgr = clean
                    self._latest_cam_drive = cam_drive
                    self._latest_cam_deadend = cam_de
                    self._latest_cam_low_obs = list(cam_lo)
                    self._cam_ms = cam_ms
                    self._cam_seq += 1
                    is_armed = self.armed
                    lid_out = self._latest_lidar_out
                    lid_age = now - self._latest_lidar_t
                    sim_t_c = now - self._start_t

                # 4. Gui lenh lai + ga TRUC TIEP o 25-30 Hz khi Camera dang dan duong (neu chua co vat thap gan!)
                if (is_armed and cam_drive and cam_drive.get('valid', False)
                        and lid_out is not None and lid_age <= 0.35
                        and not cam_lo
                        and float(self.nav.arb.params.get('use_cam_primary', 1.0)) >= 0.5):
                    with self._nav_lock:
                        if self.armed and self.nav.arb.owner == 'CAM_PRIMARY':
                            gate_c = self.nav.tl_gate.update(last_tl_only, cam_dt, sim_t_c, frame_bgr=clean)
                            out_c = self.nav.arb.arbitrate(
                                self.nav.lidar_nav, lid_out, gate_c, cam_dt, sim_t_c,
                                cam_drive=cam_drive, cam_low_obs_veh=self.nav.low_obs_tracker.last_veh_obs,
                            )
                            self._send_drive(out_c['steer'], out_c['throttle'])

                if now - last_ui >= 0.30:
                    last_ui = now
                    vis = clean.copy()
                    # Ve lop phu mat duong xanh nhat (tu Model 1 Lane) de nhin ro Camera co bat duoc duong khong!
                    if logits is not None and ctrl_mod is not None:
                        ry0 = int(getattr(ctrl_mod, 'model_roi_y0', int(round(vis.shape[0] * 0.34))))
                        rm = cv2.resize((logits > 0.0).astype(np.uint8), (vis.shape[1], vis.shape[0] - ry0), interpolation=cv2.INTER_NEAREST)
                        roi_v = vis[ry0:, :]
                        roi_v[rm > 0] = (roi_v[rm > 0].astype(np.float32) * 0.72 + np.array([35, 165, 35], dtype=np.float32) * 0.28).astype(np.uint8)
                    for d in last_tl_only:
                        x1, y1, x2, y2 = [int(round(v)) for v in d['bbox']]
                        col = SEE_COLORS_BGR.get(int(d.get('class_id', 7)), (0, 255, 255))
                        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
                        cv2.putText(vis, '%s %.2f' % (SEE_SHORT.get(int(d.get('class_id', 7)), 'TL'), d['conf']),
                                    (x1, max(12, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
                    drawn_bboxes = set()
                    for lo in cam_lo:
                        bk = tuple(int(round(v)) for v in lo['bbox'])
                        if bk not in drawn_bboxes:
                            drawn_bboxes.add(bk)
                            lx1, ly1, lx2, ly2 = bk
                            cv2.rectangle(vis, (lx1, ly1), (lx2, ly2), (255, 220, 0), 2)
                            cv2.putText(vis, 'LOW %.2fm' % float(lo.get('x_front_m', lo['x_m'])),
                                        (lx1, max(12, ly1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 0), 1)
                    if cam_de and cam_de.get('detected') and cam_de.get('cam_box_px'):
                        bx1, by1, bx2, by2 = [int(round(v)) for v in cam_de['cam_box_px']]
                        dcol = (0, 220, 255) if cam_de.get('in_range') else (140, 140, 140)
                        cv2.rectangle(vis, (bx1, by1), (bx2, by2), dcol, 2)
                        cv2.putText(vis, str(cam_de.get('reason', 'GOC CUT')),
                                    (bx1, max(12, by1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.42, dcol, 1)
                    # Ve mui ten du doan huong lai truc tiep len Camera FPV
                    st_show = float(lid_out['steer']) if lid_out is not None else (float(cam_drive['steer']) if (cam_drive and cam_drive.get('valid')) else 0.0)
                    cv2.arrowedLine(vis, (160, 226), (int(round(160 + st_show * 75.0)), 176), (0, 255, 120), 2, tipLength=0.30)
                    cv2.putText(vis, '%s | TL:%s | %.0fms' % (self.nav.arb.owner, self.nav.tl_gate.state, cam_ms),
                                (6, vis.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1)

                    # Panel BEV du doan duong (140x240) ngay ben canh Camera -> nhin ro duong tam & diem lookahead!
                    bev_p = np.full((240, 140, 3), (18, 22, 26), dtype=np.uint8)
                    if cam_drive and cam_drive.get('bev_ego') is not None:
                        ego_b = cv2.resize((cam_drive['bev_ego'] > 0).astype(np.uint8), (140, 240), interpolation=cv2.INTER_NEAREST)
                        bev_p[ego_b > 0] = (35, 115, 45)
                        pts_b = cam_drive.get('bev_pts') or []
                        if len(pts_b) >= 2:
                            arr_p = np.array([[int(round(px * 140.0 / 320.0)), int(round(py))] for px, py in pts_b], dtype=np.int32)
                            cv2.polylines(bev_p, [arr_p], False, (0, 255, 160), 2, cv2.LINE_AA)
                        tgt_b = cam_drive.get('bev_target')
                        if tgt_b is not None:
                            cv2.circle(bev_p, (int(round(tgt_b[0] * 140.0 / 320.0)), int(round(tgt_b[1]))), 4, (0, 220, 255), -1)
                        cv2.putText(bev_p, 'BEV %.1fm' % float(cam_drive.get('road_depth_m', 0.0)),
                                    (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (120, 255, 160), 1)
                        cv2.putText(bev_p, 'st=%+.2f' % float(cam_drive.get('steer', 0.0)),
                                    (6, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (220, 240, 255), 1)
                    else:
                        cv2.putText(bev_p, 'BEV --', (34, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (140, 140, 140), 1)
                    cv2.line(bev_p, (70, 0), (70, 240), (60, 65, 75), 1)
                    comb_vis = np.hstack([vis, bev_p])
                    ok, buf = cv2.imencode('.jpg', comb_vis, [int(cv2.IMWRITE_JPEG_QUALITY), 62])
                    if ok:
                        self.img_cam.value = buf.tobytes()
            except Exception as exc:
                now_e = time.monotonic()
                if now_e - last_err_t >= 2.0:
                    last_err_t = now_e
                    self._log('Loi luong Camera DECIDE: %s' % exc)
                time.sleep(0.10)
            slp = 0.033 - (time.monotonic() - t0)
            if slp > 0.0:
                time.sleep(slp)

    def _lidar_loop(self):
        """Luong LiDAR 2D: chay DecideLidarCamNavigator theo tung vong quet LiDAR."""
        last_vis = 0.0
        while self._running:
            if self.lidar_src is None:
                time.sleep(0.05)
                continue
            fr, seq = self.lidar_src.read(wait_s=0.04, last_seq=self._last_lidar_seq)
            if fr is None or seq == self._last_lidar_seq:
                continue
            self._last_lidar_seq = seq
            dt = (fr.ts_mono - self._last_scan_t) if self._last_scan_t is not None else 0.12
            self._last_scan_t = fr.ts_mono
            angle_off = float(self.lcfg.get('angle_offset_deg', 0.0))
            inv_ang = bool(self.lcfg.get('invert_angle', False))
            rmin = float(self.lcfg.get('min_range_m', 0.12))
            rmax = float(self.lcfg.get('max_range_m', 4.0))
            r180, v180 = resample_frame(fr, 180, rmin, rmax, angle_off, inv_ang)

            with self._lock:
                tl_dets = list(self._latest_tl_dets)
                cam_bgr = self._latest_cam_bgr
                cam_drive = self._latest_cam_drive
                cam_de = self._latest_cam_deadend
                cam_lo = list(self._latest_cam_low_obs)
                cam_seq = self._cam_seq
                cam_ms = self._cam_ms
                is_armed = self.armed
                sim_t = fr.ts_mono - self._start_t

            if is_armed:
                with self._nav_lock:
                    out = self.nav.step(
                        r180, v180, dt, sim_t,
                        tl_dets=tl_dets, frame_bgr=cam_bgr,
                        odom=fr.odom, odom_valid=fr.odom_valid,
                        cam_deadend=cam_de, cam_drive=cam_drive,
                        cam_low_obs=cam_lo,
                    )
                    if self.armed:
                        self._send_drive(out['steer'], out['throttle'])
                with self._lock:
                    self._latest_lidar_out = dict(out)
                    self._latest_lidar_t = time.monotonic()
                    if self._run_logger is not None:
                        st = out['stats']
                        self._run_logger.log([
                            round(time.time(), 3), round(sim_t, 3), int(seq), int(cam_seq),
                            out['mode'], out['tl_state'], out['tl_color'], out['tl_stop_count'],
                            round(st['min_front_m'], 3), round(st['min_left_m'], 3), round(st['min_right_m'], 3),
                            out['target_deg'], out['travel_dist_m'], out['steer'], out['throttle'], round(cam_ms, 1),
                        ])
                nav_mode, tgt_deg = out['mode'], out['target_deg']
                use_s, use_t = out['steer'], out['throttle']
                st = out['stats']
            else:
                st = compute_sector_stats(r180, v180, max_range_m=rmax)
                nav_mode, tgt_deg, use_s, use_t = 'IDLE', None, 0.0, 0.0

            now = time.monotonic()
            if now - last_vis >= 0.28:
                last_vis = now
                r360, v360 = resample_frame(fr, 360, rmin, rmax, angle_off, inv_ang)
                radar = render_radar_bgr(
                    r360, v360, size=260, max_range_m=3.0,
                    steer_cmd=use_s, throttle_cmd=use_t, target_angle_deg=tgt_deg,
                    recon_canon=self.nav.lidar_nav.last_recon_r,
                    recon_mask=self.nav.lidar_nav.last_recon_mask,
                    status_lines=[
                        'F=%.2f L=%.2f R=%.2f | TL=%s' % (st['min_front_m'], st['min_left_m'], st['min_right_m'], self.nav.tl_gate.state),
                        '%s | lai=%+.2f ga=%+.2f' % (nav_mode, use_s, use_t),
                    ],
                )
                # Ve cac vat can thap (tu Camera) len Radar de nhin ro xe dang thay & ne ben nao!
                low_draw = list(self.nav.low_obs_tracker.last_veh_obs or [])
                if not low_draw and cam_lo:
                    low_draw = [{'lx': float(o['x_m']), 'ly': float(o['y_m']), 'r': float(o['radius_m'])} for o in cam_lo]
                for lo in low_draw:
                    px_r = int(round(130 - (float(lo['ly']) / 3.0) * 118.0))
                    py_r = int(round(130 - (float(lo['lx']) / 3.0) * 118.0))
                    rr_px = max(4, int(round((float(lo['r']) / 3.0) * 118.0)))
                    if 0 <= px_r < 260 and 0 <= py_r < 260:
                        cv2.circle(radar, (px_r, py_r), rr_px, (0, 220, 255), -1)
                        cv2.circle(radar, (px_r, py_r), rr_px, (255, 255, 255), 1)
                ok_j, buf_j = cv2.imencode('.jpg', radar, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
                if ok_j:
                    self.img_radar.value = buf_j.tobytes()
                if is_armed:
                    bg = '#fee2e2' if self.nav.tl_gate.state == 'WAIT_RED' else '#dcfce7'
                    self.status_html.value = (
                        '<div style="padding:6px 10px;border-radius:6px;background:%s;color:#0f172a;font-weight:700;">'
                        'DECIDE [%s | CAM=%s(%s)] | F=%.2fm L=%.2fm R=%.2fm | lai=%+.2f ga=%+.2f | dung den=%d'
                        '</div>' % (
                            bg, nav_mode, self.nav.tl_gate.state, self.nav.tl_gate.light_color,
                            st['min_front_m'], st['min_left_m'], st['min_right_m'],
                            use_s, use_t, self.nav.tl_gate.stop_count,
                        )
                    )

    def close(self):
        self._on_close()
