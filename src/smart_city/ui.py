# -*- coding: utf-8 -*-
"""Giao dien JupyterLab cho Smart City (SEE - SENSE - DECIDE) tren Jetson Nano.

Python 3.6 compatible.
"""

from __future__ import print_function

import threading
import time

import cv2

from .runner import SmartCityEngine

SLIDER_SPECS = (
    ('v_straight', 'TOC DO thang', 0.12, 0.45, 0.01),
    ('v_corner', 'TOC DO cua / giao lo', 0.10, 0.30, 0.01),
    ('turn_steer_mag', 'BIEN DO lai khi re', 0.50, 1.00, 0.02),
    ('turn_duration_s', 'THOI GIAN re toi da (s)', 0.80, 2.60, 0.05),
    ('right_turn_delay_s', 'TRE re phai qua goc dao (s)', 0.10, 1.40, 0.05),
    ('yolo_conf', 'NGUONG tu tin YOLO SEE', 0.25, 0.75, 0.02),
    ('sign_exec_h', 'CHIEU CAO bien thuc thi (px)', 18.0, 50.0, 1.0),
    ('servo_limit', 'GOC LAI TOI DA', 0.40, 1.00, 0.05),
)


class SmartCityUI(object):
    """Widget ipywidgets mong gan truc tiep vao SmartCityEngine."""

    def __init__(self, driver_kind='nvidia', source_kind='csi', video_path=None,
                 overrides=('configs/smart_city_see.yaml',), record=False, preview_hz=8.0):
        import ipywidgets as widgets
        from IPython.display import display

        self._widgets = widgets
        self._display = display
        self.engine = SmartCityEngine(
            overrides=overrides,
            source_kind=source_kind,
            video_path=video_path,
            driver_kind=driver_kind,
            record=record,
        )
        self.preview_period = 1.0 / max(1.0, float(preview_hz))
        self._running = False
        self._thread = None
        self._build_widgets()

    def _build_widgets(self):
        w = self._widgets
        self.img_widget = w.Image(format='jpeg', width=640, height=280)
        self.status_html = w.HTML(
            value='<b>Trang thai:</b> Chua mo camera | Driver: <code>%s</code> | Lane: <code>%s</code> | SEE: <code>%s</code>'
            % (self.engine.driver_kind, self.engine.lane_model.backend, self.engine.see_model.backend)
        )
        self.log_box = w.HTML(value='<pre style="font-size:11px;max-height:110px;overflow:auto;">San sang...</pre>')

        self.btn_cam = w.Button(description='1. MO CAMERA', button_style='info')
        self.btn_run = w.Button(description='2. CHAY SMART CITY', button_style='success', disabled=True)
        self.btn_stop = w.Button(description='DUNG', button_style='warning', disabled=True)
        self.btn_estop = w.Button(description='DUNG KHAN CAP', button_style='danger')
        self.btn_snap = w.Button(description='CHUP 1 ANH', button_style='')
        self.btn_save = w.Button(description='LUU CONFIG', button_style='primary')

        self.btn_cam.on_click(self._on_open_cam)
        self.btn_run.on_click(self._on_run)
        self.btn_stop.on_click(self._on_stop)
        self.btn_estop.on_click(self._on_estop)
        self.btn_snap.on_click(self._on_snap)
        self.btn_save.on_click(self._on_save)

        sliders = []
        for key, label, mn, mx, step in SLIDER_SPECS:
            val = self.engine.yolo_conf if key == 'yolo_conf' else float(self.engine.ctrl.params[key])
            sl = w.FloatSlider(
                value=val, min=mn, max=mx, step=step, description=label,
                style={'description_width': '185px'},
                layout=w.Layout(width='380px'),
                readout_format='.2f',
            )
            sl.observe(self._make_slider_cb(key), names='value')
            sliders.append(sl)

        btn_row = w.HBox([self.btn_cam, self.btn_run, self.btn_stop, self.btn_estop, self.btn_snap, self.btn_save])
        left_col = w.VBox([self.status_html, self.img_widget, btn_row, self.log_box])
        right_col = w.VBox([w.HTML('<b>Tinh chinh nhanh Smart City (5 phut thi):</b>')] + sliders)
        self.root = w.HBox([left_col, right_col])

    def _make_slider_cb(self, key):
        def _cb(change):
            self.engine.set_param(key, change['new'])
        return _cb

    def _on_open_cam(self, _btn):
        if self._running:
            return
        try:
            self.engine.open_camera()
            self._running = True
            self.btn_cam.disabled = True
            self.btn_run.disabled = False
            self.btn_stop.disabled = False
            self._thread = threading.Thread(target=self._loop)
            self._thread.daemon = True
            self._thread.start()
            self.status_html.value = '<b>Camera DA MO</b> — Kiem tra mat duong xanh + khung bien bao roi bam 2. CHAY SMART CITY.'
        except Exception as exc:
            self.status_html.value = '<b style="color:red;">Loi mo camera:</b> %s' % exc

    def _on_run(self, _btn):
        self.engine.arm()

    def _on_stop(self, _btn):
        self.engine.disarm()

    def _on_estop(self, _btn):
        self.engine.emergency_stop()
        self.status_html.value = '<b style="color:red;">DA DUNG KHAN CAP (GA = 0)</b>'

    def _on_snap(self, _btn):
        p = self.engine.save_snapshot()
        if p:
            self.status_html.value = '<b>Da chup anh:</b> <code>%s</code>' % p

    def _on_save(self, _btn):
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
            if now - last_ui >= self.preview_period:
                last_ui = now
                vis = self.engine.render_preview_bgr()
                if vis is not None:
                    ok, buf = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
                    if ok:
                        self.img_widget.value = buf.tobytes()
                evs = self.engine.ctrl.event_log[-6:]
                lines = ['[t=%5.1fs] %s' % (e['t'], e['msg']) for e in reversed(evs)]
                self.log_box.value = '<pre style="font-size:11px;max-height:110px;overflow:auto;">%s</pre>' % (
                    '\n'.join(lines) if lines else 'Chua co su kien bien bao...'
                )
            slp = period - (time.time() - t0)
            if slp > 0.0:
                time.sleep(slp)

    def show(self):
        self._display(self.root)
        return self

    def close(self):
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.engine.close()


def launch_smart_city_ui(driver_kind='nvidia', source_kind='csi', video_path=None,
                         overrides=('configs/smart_city_see.yaml',), record=False):
    ui = SmartCityUI(
        driver_kind=driver_kind, source_kind=source_kind,
        video_path=video_path, overrides=overrides, record=record,
    )
    return ui.show()
