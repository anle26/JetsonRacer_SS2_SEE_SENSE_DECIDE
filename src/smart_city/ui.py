# -*- coding: utf-8 -*-
"""Giao dien JupyterLab hop nhat 2 Tab cho Smart City (Bai 1 SEE + Bai 2 SENSE) tren Jetson Nano.

  - Tab 1: BAI 1 - SEE   (Camera CSI + Lane BEV + YOLO 10 lop bien bao & den)
  - Tab 2: BAI 2 - SENSE (Thuan LiDAR 2D: Radar live + Tu hanh FTG/ONNX + Thu Data & Map SLAM)

An toan khi chuyen Tab: tu dong DISARM (cat ga=0) Tab cu truoc khi dung Tab moi,
kem nut `DUNG KHAN CAP TOAN XE` luon hien tren cung!

Python 3.6 compatible.
"""

from __future__ import print_function

import subprocess
import threading
import time

import cv2

from .decide_ui import DecideLidarCamUI
from .runner import SmartCityEngine
from .sense_ui import SenseLidarUI

SLIDER_SPECS = (
    ('v_straight', 'TOC DO thang', 0.15, 0.55, 0.01),
    ('v_corner', 'TOC DO cua / cho re', 0.15, 0.42, 0.01),
    ('left_turn_delay_s', 'DI THANG THEM re TRAI (s)', 0.00, 3.50, 0.05),
    ('right_turn_delay_s', 'DI THANG THEM re PHAI (s)', 0.00, 3.50, 0.05),
    ('right_swing_out_s', 'MO CUA re phai (s)', 0.00, 0.80, 0.05),
    ('alley_offset_s', 'CAT SOM hem/CW (0=TAT) (s)', 0.00, 1.00, 0.05),
    ('yellow_lane_offset_px', 'LECH PHAI vach vang (px)', -60.0, 60.0, 2.0),
    ('road_roi_top', 'CHAN TROI Lane (y/H)', 0.34, 0.65, 0.01),
    ('turn_duration_s', 'THOI GIAN cua (>90 deg) (s)', 0.80, 4.50, 0.05),
    ('post_turn_reverse_s', 'LUI QUET BIEN sau cua (s)', 0.00, 1.50, 0.05),
    ('bev_auto_turn_depth', 'BEV TU CUA khi cut (px)', 0.0, 180.0, 5.0),
    ('turn_steer_mag', 'BIEN DO lai khi re', 0.60, 1.00, 0.02),
    ('sign_min_x_frac', 'VUNG BIEN BEN PHAI (x>=)', 0.30, 0.80, 0.02),
    ('red_stop_cy', 'DIEM DUNG den do (y_den)', 8.0, 60.0, 2.0),
    ('sign_exec_h', 'CHIEU CAO bien gan (px)', 16.0, 45.0, 1.0),
    ('yolo_conf', 'NGUONG tu tin YOLO SEE', 0.20, 0.75, 0.02),
    ('servo_limit', 'GOC LAI TOI DA', 0.50, 1.00, 0.05),
)


class SmartCityUI(object):
    """Tab 1 — Panel Bai 1 SEE (Camera + LaneRoadOnly-Fast + YOLOv5nu)."""

    def __init__(self, driver_kind='nvidia', source_kind='csi', video_path=None,
                 overrides=('configs/smart_city_see.yaml',), record=False,
                 preview_hz=2.5, run_preview_hz=1.0, widgets_mod=None):
        if widgets_mod is None:
            import ipywidgets as widgets_mod
        self._widgets = widgets_mod
        self.engine = SmartCityEngine(
            overrides=overrides,
            source_kind=source_kind,
            video_path=video_path,
            driver_kind=driver_kind,
            record=record,
        )
        self.preview_period = 1.0 / max(0.5, float(preview_hz))
        self.run_preview_period = 1.0 / max(0.5, float(run_preview_hz))
        self._running = False
        self._thread = None
        self._build_widgets()

    def _build_widgets(self):
        w = self._widgets
        self.img_widget = w.Image(format='jpeg', width=640, height=280)
        self.status_html = w.HTML(
            value='<b>SmartCity UI v2.18 (20 FPS + Red-Light Stop-Line + NO_ENTRY Companion/Random Turn)</b> | Chua mo camera | Driver: <code>%s</code> | Lane: <code>%s</code> | SEE: <code>%s</code>'
            % (self.engine.driver_kind, self.engine.lane_model.backend, self.engine.see_model.backend)
        )
        self.log_box = w.HTML(value='<pre style="font-size:11px;max-height:110px;overflow:auto;">San sang...</pre>')

        self.btn_cam = w.Button(description='1. MO CAMERA', button_style='info')
        self.btn_run = w.Button(description='2. CHAY SMART CITY', button_style='success', disabled=True)
        self.btn_stop = w.Button(description='DUNG', button_style='warning', disabled=True)
        self.btn_estop = w.Button(description='DUNG KHAN CAP', button_style='danger')
        self.btn_close_cam = w.Button(description='DONG CAMERA', button_style='', disabled=True)
        self.btn_snap = w.Button(description='CHUP 1 ANH', button_style='')
        self.btn_save = w.Button(description='LUU CONFIG', button_style='primary')

        self.btn_cam.on_click(self._on_open_cam)
        self.btn_run.on_click(self._on_run)
        self.btn_stop.on_click(self._on_stop)
        self.btn_estop.on_click(self._on_estop)
        self.btn_close_cam.on_click(self._on_close_cam)
        self.btn_snap.on_click(self._on_snap)
        self.btn_save.on_click(self._on_save)

        sliders = []
        for key, label, mn, mx, step in SLIDER_SPECS:
            if key == 'road_roi_top':
                val = self.engine.ctrl.road_roi_top
            elif key == 'yolo_conf':
                val = self.engine.yolo_conf
            else:
                val = float(self.engine.ctrl.params[key])
            sl = w.FloatSlider(
                value=val, min=mn, max=mx, step=step, description=label,
                style={'description_width': '185px'},
                layout=w.Layout(width='380px'),
                readout_format='.2f',
            )
            sl.observe(self._make_slider_cb(key), names='value')
            sliders.append(sl)

        btn_row1 = w.HBox([self.btn_cam, self.btn_run, self.btn_stop, self.btn_estop])
        btn_row2 = w.HBox([self.btn_close_cam, self.btn_snap, self.btn_save])
        left_col = w.VBox([self.status_html, self.img_widget, btn_row1, btn_row2, self.log_box])
        right_col = w.VBox([w.HTML('<b>Tinh chinh nhanh Bai 1 - SEE (5 phut thi):</b>')] + sliders)
        self.root = w.HBox([left_col, right_col])

    @property
    def is_armed(self):
        return bool(self.engine.armed)

    def _make_slider_cb(self, key):
        def _cb(change):
            self.engine.set_param(key, change['new'])
        return _cb

    def _on_open_cam(self, _btn=None):
        if self._running:
            return
        try:
            self.engine.open_camera()
            self._running = True
            self.btn_cam.disabled = True
            self.btn_run.disabled = False
            self.btn_stop.disabled = False
            self.btn_close_cam.disabled = False
            self._thread = threading.Thread(target=self._loop)
            self._thread.daemon = True
            self._thread.start()
            self.status_html.value = (
                '<div style="padding:6px 10px;border-radius:6px;background:#fef3c7;color:#92400e;font-weight:600;">'
                'CAMERA DA MO (DANG DUNG) | Driver: %s | Lane: %s | SEE: %s — Bam [2. CHAY SMART CITY] de chay.'
                '</div>' % (self.engine.driver_kind, self.engine.lane_model.backend, self.engine.see_model.backend)
            )
        except Exception as exc:
            self.status_html.value = '<b style="color:red;">Loi mo camera:</b> %s' % exc

    def _on_close_cam(self, _btn=None):
        self.disarm_safe()
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        if self.engine.see_worker is not None:
            self.engine.see_worker.stop()
            self.engine.see_worker = None
        if self.engine.grabber is not None:
            try:
                self.engine.grabber.stop()
            except Exception:
                pass
            self.engine.grabber = None
        if self.engine.recorder is not None:
            try:
                self.engine.recorder.close()
            except Exception:
                pass
            self.engine.recorder = None
        if self.engine.logger is not None:
            try:
                self.engine.logger.close()
            except Exception:
                pass
            self.engine.logger = None
        self.btn_cam.disabled = False
        self.btn_run.disabled = True
        self.btn_stop.disabled = True
        self.btn_close_cam.disabled = True
        self.status_html.value = (
            '<div style="padding:6px 10px;border-radius:6px;background:#e2e8f0;color:#0f172a;font-weight:600;">'
            'DA DONG CAMERA AN TOAN — san sang chuyen sang Tab 2 (SENSE) hoac bam [1. MO CAMERA] lai.'
            '</div>'
        )

    def _on_run(self, _btn=None):
        self.engine.arm()
        self.btn_run.disabled = True
        self.btn_stop.disabled = False
        self.status_html.value = (
            '<div style="padding:6px 10px;border-radius:6px;background:#dcfce7;color:#166534;font-weight:700;">'
            'DANG CHAY TU HANH (driver=%s) — Bam [DUNG] hoac [DUNG KHAN CAP] de cat ga ngay!'
            '</div>' % self.engine.driver_kind
        )

    def disarm_safe(self):
        """Cat ga ngay lap tuc (duoc goi khi bam DUNG, E-STOP hoac CHUYEN TAB!)."""
        self.engine.disarm()
        if self._running:
            self.btn_run.disabled = False
        self.btn_stop.disabled = True

    def _on_stop(self, _btn=None):
        self.disarm_safe()
        self.status_html.value = (
            '<div style="padding:6px 10px;border-radius:6px;background:#fef3c7;color:#92400e;font-weight:600;">'
            'DA DUNG AN TOAN (GA = 0). Bam [2. CHAY SMART CITY] de chay tiep.'
            '</div>'
        )

    def _on_estop(self, _btn=None):
        self.engine.emergency_stop()
        if self._running:
            self.btn_run.disabled = False
        self.btn_stop.disabled = True
        self.status_html.value = (
            '<div style="padding:6px 10px;border-radius:6px;background:#fee2e2;color:#991b1b;font-weight:700;">'
            'DA DUNG KHAN CAP (GA = 0)!'
            '</div>'
        )

    def _on_snap(self, _btn=None):
        p = self.engine.save_snapshot()
        if p:
            self.status_html.value = '<b>Da chup anh:</b> <code>%s</code>' % p

    def _on_save(self, _btn=None):
        p = self.engine.save_tuned_config()
        self.status_html.value = '<b>Da luu config:</b> <code>%s</code>' % p

    def _loop(self):
        period = 1.0 / max(1.0, self.engine.control_hz)
        last_ui = 0.0
        while self._running:
            t0 = time.time()
            try:
                info = self.engine.step_once()
            except Exception as exc:
                self.engine.emergency_stop()
                self.status_html.value = '<b style="color:red;">Loi vong chay (da cat ga):</b> %s' % exc
                break
            if info is None:
                time.sleep(0.01)
                continue
            now = time.time()
            ui_period = self.run_preview_period if self.engine.armed else self.preview_period
            if now - last_ui >= ui_period:
                last_ui = now
                vis = self.engine.render_preview_bgr()
                if vis is not None:
                    ok, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 58])
                    if ok:
                        self.img_widget.value = buf.tobytes()
                if self.engine.armed:
                    self.status_html.value = (
                        '<div style="padding:6px 10px;border-radius:6px;background:#dcfce7;color:#166534;font-weight:700;">'
                        'DANG CHAY (%s) | FPS=%.1f | mode=%s | lai=%+.2f ga=%.2f | Lane=%.0fms SEE=%.0fms'
                        '</div>' % (
                            self.engine.driver_kind, info['main_fps'], info['ctrl']['mode'],
                            info['steer'], info['throttle'], info['lane_ms'], info['see_ms'],
                        )
                    )
                evs = self.engine.ctrl.event_log[-6:]
                lines = ['[t=%5.1fs] %s' % (e['t'], e['msg']) for e in reversed(evs)]
                self.log_box.value = '<pre style="font-size:11px;max-height:110px;overflow:auto;">%s</pre>' % (
                    '\n'.join(lines) if lines else 'Chua co su kien bien bao...'
                )
            slp = period - (time.time() - t0)
            if slp > 0.0:
                time.sleep(slp)

    def show(self):
        from IPython.display import display
        display(self.root)
        return self

    def close(self):
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.engine.close()


def _detect_power_badge():
    try:
        out = subprocess.check_output(['nvpmodel', '-q'], stderr=subprocess.STDOUT).decode('utf-8', 'replace')
        if '5W' in out or '5w' in out:
            return '<span style="padding:2px 8px;border-radius:999px;background:#dcfce7;color:#166534;font-weight:700;">5W OK</span>'
        return '<span style="padding:2px 8px;border-radius:999px;background:#fee2e2;color:#991b1b;font-weight:700;">CANH BAO 10W</span>'
    except Exception:
        return '<span style="padding:2px 8px;border-radius:999px;background:#e2e8f0;color:#334155;">PC / DEV</span>'


class SmartCityHubUI(object):
    """Giao dien thi dau hop nhat 3 Tab: Tab 1 (SEE) | Tab 2 (SENSE) | Tab 3 (DECIDE).

    Khi chuyen Tab: tu dong cat ga / DISARM Tab cu de cac bai KHONG bao gio tranh chap xe!
    """

    def __init__(self, driver_kind='nvidia', source_kind='csi', video_path=None,
                 overrides=('configs/smart_city_see.yaml',), record=False,
                 lidar_source='udp', sense_drive_mode='ros_cmd_vel',
                 vehicle_id='jetracer_01', default_tab=0, widgets_mod=None):
        if widgets_mod is None:
            import ipywidgets as widgets_mod
        self._w = widgets_mod

        self.see_ui = SmartCityUI(
            driver_kind=driver_kind, source_kind=source_kind,
            video_path=video_path, overrides=overrides, record=record,
            widgets_mod=widgets_mod,
        )
        self.sense_ui = SenseLidarUI(
            lidar_source=lidar_source,
            drive_mode=sense_drive_mode,
            shared_driver=self.see_ui.engine.driver,
            vehicle_id=vehicle_id,
            widgets_mod=widgets_mod,
        )
        self.decide_ui = DecideLidarCamUI(
            shared_engine=self.see_ui.engine,
            lidar_source=lidar_source,
            drive_mode='nvidia_shared' if sense_drive_mode != 'dryrun' else 'dryrun',
            source_kind=source_kind,
            video_path=video_path,
            widgets_mod=widgets_mod,
        )
        self.engine = self.see_ui.engine  # Giu tuong thich nguoc neu notebook truy cap ui.engine

        w = self._w
        self._pwr_badge = _detect_power_badge()
        self.header_html = w.HTML(value=self._format_header(default_tab))
        self.btn_global_estop = w.Button(
            description='DUNG KHAN CAP TOAN XE (E-STOP)',
            button_style='danger',
            layout=w.Layout(width='270px', height='34px'),
        )
        self.btn_global_estop.on_click(self._on_global_estop)

        self.tabs = w.Tab(children=[self.see_ui.root, self.sense_ui.root, self.decide_ui.root])
        self.tabs.set_title(0, 'Bai 1: SEE (Camera + Bien bao)')
        self.tabs.set_title(1, 'Bai 2: SENSE (Thuan LiDAR 2D)')
        self.tabs.set_title(2, 'Bai 3: DECIDE (LiDAR + Cam Den)')
        self.tabs.selected_index = int(default_tab)
        self.tabs.observe(self._on_tab_change, names='selected_index')

        top_bar = w.HBox(
            [self.header_html, self.btn_global_estop],
            layout=w.Layout(justify_content='space-between', align_items='center'),
        )
        self.root = w.VBox([top_bar, self.tabs])

    def _format_header(self, idx):
        i = int(idx)
        if i == 0:
            name, col = 'TAB 1: BAI 1 — SEE (Camera + Bien bao)', '#0369a1'
        elif i == 1:
            name, col = 'TAB 2: BAI 2 — SENSE (Thuan LiDAR 2D)', '#7c2d12'
        else:
            name, col = 'TAB 3: BAI 3 — DECIDE (LiDAR né vật cản + Cam Đèn Xanh/Đỏ)', '#15803d'
        return (
            '<div style="font-size:14px;padding:4px 0;">'
            '<b style="color:%s;">JetRacer Smart City Hub</b> | Dang chon: <b>%s</b> | %s'
            '</div>' % (col, name, self._pwr_badge)
        )

    def _on_tab_change(self, change):
        old_idx = change.get('old')
        new_idx = change.get('new')
        if old_idx == new_idx:
            return
        # An toan: chuyen tab la cat ga ngay tab cu de tranh tranh chap phan cung!
        if old_idx == 0:
            self.see_ui.disarm_safe()
        elif old_idx == 1:
            self.sense_ui.disarm_safe()
        elif old_idx == 2:
            self.decide_ui.disarm_safe()
        self.header_html.value = self._format_header(new_idx)

    def _on_global_estop(self, _btn=None):
        self.see_ui._on_estop()
        self.sense_ui._on_estop()
        self.decide_ui._on_estop()

    def switch_tab(self, idx):
        self.tabs.selected_index = int(idx)

    def show(self):
        from IPython.display import display
        display(self.root)
        return self

    def close(self):
        try:
            self.decide_ui.close()
        except Exception:
            pass
        try:
            self.sense_ui.close()
        except Exception:
            pass
        try:
            self.see_ui.close()
        except Exception:
            pass


def launch_smart_city_ui(driver_kind='nvidia', source_kind='csi', video_path=None,
                         overrides=('configs/smart_city_see.yaml',), record=False,
                         lidar_source='serial', sense_drive_mode='nvidia_shared',
                         vehicle_id='jetracer_01', default_tab=0, tabs=True):
    """Mo giao dien thi dau. Mac dinh `tabs=True` mo du 2 Tab (Bai 1 SEE + Bai 2 SENSE)."""
    if not tabs:
        return SmartCityUI(
            driver_kind=driver_kind, source_kind=source_kind,
            video_path=video_path, overrides=overrides, record=record,
        ).show()
    return SmartCityHubUI(
        driver_kind=driver_kind, source_kind=source_kind,
        video_path=video_path, overrides=overrides, record=record,
        lidar_source=lidar_source, sense_drive_mode=sense_drive_mode,
        vehicle_id=vehicle_id, default_tab=default_tab,
    ).show()
