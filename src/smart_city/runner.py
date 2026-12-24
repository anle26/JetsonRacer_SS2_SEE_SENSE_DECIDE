# -*- coding: utf-8 -*-
"""Dong co chay Smart City (30Hz Model 1 Lane + 10Hz Model 2 SEE + CSV Log Muc 8.6e).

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

from .camera import LatestFrameGrabber, SyncGrabber, build_source, shading_applied_at_source
from .config import load_config, yaml_safe_dump
from .controller import DEFAULT_ROI_TOP, SmartCityController
from .driver import build_driver
from .lane_model import PROC_H, PROC_W, LaneRoadModel
from .preprocess import SeeImagePreprocessor
from .recorder import FrameRecorder
from .see_model import SEE_COLORS_BGR, SEE_SHORT, SeeYoloModel
from .sense import LidarState
from .shading import ShadingCorrector
from .trt_runtime import SHARED_TRT_GPU_LOCK


class _SeeAsyncWorker(object):
    """Chay Model 2 (YOLO SEE) o luong nen ~10 Hz de vong chinh giu 25-30 FPS."""

    def __init__(self, detector, preprocessor, hz=10.0):
        self.detector = detector
        self.preprocessor = preprocessor
        self.period = 1.0 / max(1.0, float(hz))
        self._lock = threading.Lock()
        self._in_frame = None
        self._in_id = -1
        self._last_done_id = -1
        self._dets = []
        self._clean_bgr = None
        self._infer_ms = 0.0
        self._seq = 0
        self._fps = 0.0
        self._conf_override = None
        self._stopped = False
        self._thread = threading.Thread(target=self._loop)
        self._thread.daemon = True

    def start(self):
        self._thread.start()
        return self

    def submit(self, raw_bgr, frame_id, conf_override=None):
        with self._lock:
            self._in_frame = raw_bgr
            self._in_id = int(frame_id)
            self._conf_override = conf_override

    def get(self):
        with self._lock:
            return (list(self._dets), self._infer_ms, self._seq, self._fps, self._clean_bgr)

    def _loop(self):
        dts = []
        last_t = None
        while not self._stopped:
            t0 = time.time()
            with self._lock:
                frame = self._in_frame
                fid = self._in_id
                conf_ov = self._conf_override
            if frame is not None and fid != self._last_done_id:
                try:
                    clean = self.preprocessor.process(frame) if self.preprocessor is not None else frame
                    dets = self.detector.detect(clean, conf_default=conf_ov)
                    ims = float(self.detector.last_infer_ms)
                except Exception:
                    clean = frame
                    dets = []
                    ims = 0.0
                now = time.time()
                if last_t is not None and now > last_t:
                    dts.append(now - last_t)
                    if len(dts) > 20:
                        dts.pop(0)
                last_t = now
                fps = (len(dts) / sum(dts)) if dts and sum(dts) > 0 else 0.0
                with self._lock:
                    self._dets = dets
                    self._clean_bgr = clean
                    self._infer_ms = ims
                    self._seq += 1
                    self._fps = fps
                self._last_done_id = fid
            sleep = self.period - (time.time() - t0)
            if sleep > 0.0:
                time.sleep(sleep)

    def stop(self):
        self._stopped = True
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


class SmartCityCsvLogger(object):
    """Ghi nhat ky van hanh Smart City theo Muc 8.6e The le FA2026."""

    HEADER = (
        'ts', 'sim_t', 'frame_id', 'lane_ms', 'see_ms', 'see_seq', 'see_fps',
        'lane_found', 'cte', 'open_l', 'open_f', 'open_r', 'fwd_depth',
        'fsm_state', 'latched_sign', 'see_dets',
        'lidar_active', 'lidar_front_m', 'lidar_left_m', 'lidar_right_m',
        'armed', 'steer', 'throttle', 'sense_event',
    )

    def __init__(self, log_dir='logs', run_name=None):
        if not os.path.isdir(log_dir):
            os.makedirs(log_dir)
        stem = run_name or ('smartcity_' + time.strftime('%Y%m%d_%H%M%S'))
        self.path = os.path.join(log_dir, stem + '.csv')
        self._fh = io.open(self.path, 'w', encoding='utf-8', newline='')
        self._writer = csv.writer(self._fh)
        self._writer.writerow(self.HEADER)
        self._n = 0

    def log(self, row):
        self._writer.writerow(row)
        self._n += 1
        if self._n % 25 == 0:
            self._fh.flush()

    def close(self):
        if self._fh is not None:
            try:
                self._fh.flush()
                self._fh.close()
            except Exception:
                pass
            self._fh = None


class SmartCityEngine(object):
    """Engine dieu hanh Dual-Model Smart City doc lap (dung chung cho CLI & Jupyter UI)."""

    def __init__(self, config_path='configs/hardware.yaml',
                 overrides=('configs/smart_city_see.yaml',),
                 source_kind='csi', video_path=None, driver_kind='dryrun',
                 sync_see=False, log_dir='logs', record=False, n_frames=300):
        self.config_path = config_path
        self.overrides = list(overrides) if overrides else []
        self.cfg = load_config(config_path, self.overrides)
        self.source_kind = source_kind
        self.video_path = video_path
        self.driver_kind = driver_kind
        self.sync_see = bool(sync_see)
        self.log_dir = log_dir
        self.record_enabled = bool(record)
        self.n_frames = int(n_frames)

        self.proc_w = int(self.cfg.get('pipeline.proc_width', PROC_W))
        self.proc_h = int(self.cfg.get('pipeline.proc_height', PROC_H))
        self.control_hz = float(self.cfg.get('pipeline.control_hz', 30.0))
        self.detect_hz = float(self.cfg.get('smart_city.detect_hz', 10.0))
        self.yolo_stride = max(1, int(self.cfg.get('smart_city.yolo_stride', 3)))

        if shading_applied_at_source(self.cfg):
            self.lane_shading = ShadingCorrector.disabled()
        else:
            self.lane_shading = ShadingCorrector.from_config(self.cfg)

        pre_cfg = self.cfg.get('smart_city.preprocess_config', 'configs/preprocess_see.json')
        self.see_pre = SeeImagePreprocessor(pre_cfg)

        roi_top = float(self.cfg.get('lane.roi_top', DEFAULT_ROI_TOP))
        self.lane_model = LaneRoadModel(
            engine_path=self.cfg.get('lane.engine', 'models/lane_road_only_fast.engine'),
            onnx_path=self.cfg.get('lane.onnx', 'models/lane_road_only_fast.onnx'),
            roi_top=roi_top,
            backend=self.cfg.get('lane.backend', 'auto'),
            gpu_lock=SHARED_TRT_GPU_LOCK,
            road_guard=bool(self.cfg.get('lane.road_guard', False)),
        )

        self.see_model = SeeYoloModel(
            engine_path=self.cfg.get('smart_city.see_engine', 'models/yolov5nu_see_416.engine'),
            onnx_path=self.cfg.get('smart_city.see_onnx', 'models/yolov5nu_see_416.onnx'),
            input_size=int(self.cfg.get('smart_city.see_input_size', 416)),
            backend=self.cfg.get('smart_city.see_backend', 'auto'),
            conf_default=float(self.cfg.get('smart_city.yolo_conf', 0.36)),
            conf_red=float(self.cfg.get('smart_city.conf_red', 0.30)),
            conf_green=float(self.cfg.get('smart_city.conf_green', 0.65)),
            conf_no_entry=float(self.cfg.get('smart_city.conf_no_entry', 0.58)),
            iou_thresh=float(self.cfg.get('smart_city.yolo_iou', 0.45)),
            gpu_lock=SHARED_TRT_GPU_LOCK,
            arrow_verify=bool(self.cfg.get('smart_city.arrow_verify', True)),
            arrow_templates_path=self.cfg.get('smart_city.arrow_templates', 'configs/arrow_templates.json'),
        )

        ctrl_params = SmartCityController.default_params()
        sc_block = self.cfg.get('smart_city', {})
        if isinstance(sc_block, dict):
            for k in list(ctrl_params.keys()):
                if k in sc_block:
                    ctrl_params[k] = float(sc_block[k])
        road_roi_top = float(self.cfg.get('lane.road_roi_top', roi_top))
        warp_src = self.cfg.get('lane.warp_src', None)
        warp_margin = float(self.cfg.get('lane.warp_dst_margin', 0.32))
        if warp_src is not None:
            self.ctrl = SmartCityController(
                params=ctrl_params, roi_top=roi_top, warp_src=warp_src, warp_margin=warp_margin,
                road_roi_top=road_roi_top,
            )
        else:
            self.ctrl = SmartCityController(params=ctrl_params, roi_top=roi_top)
            if road_roi_top != roi_top:
                self.ctrl.set_road_roi_top(road_roi_top)

        self.driver = build_driver(driver_kind, self.cfg)
        self.grabber = None
        self.see_worker = None
        self.logger = None
        self.recorder = None

        self._step_lock = threading.Lock()
        self.armed = False
        self.soft_start_s = 0.8
        self._arm_t = 0.0
        self._sent_steer = 0.0
        self._sent_thr = 0.0
        self._prev_ctrl_mode = 'LANE_FOLLOW'
        self._last_idle_stop_t = 0.0
        self._start_t = time.time()
        self._last_step_t = None
        self._step_idx = 0
        self._last_see_seq = -1
        self._last_see_dets = []
        self._last_see_ms = 0.0
        self._last_see_fps = 0.0
        self._last_lane_ms = 0.0
        self._last_clean_bgr = None
        self._last_raw_bgr = None
        self._last_road_logits = None
        self._last_ctrl = None
        self._fps_dts = []
        self.yolo_conf = float(self.cfg.get('smart_city.yolo_conf', 0.36))

    def open_camera(self):
        if self.grabber is not None:
            return
        source = build_source(
            self.cfg, self.source_kind,
            video_path=self.video_path, n_frames=self.n_frames,
        )
        grabber_cls = SyncGrabber if self.source_kind in ('synthetic', 'video') else LatestFrameGrabber
        self.grabber = grabber_cls(source).start()
        err = getattr(self.grabber, 'error', None)
        if err is not None:
            self.grabber.stop()
            self.grabber = None
            raise RuntimeError('Khong mo duoc nguon camera: %s' % err)

        if not self.sync_see:
            self.see_worker = _SeeAsyncWorker(self.see_model, self.see_pre, hz=self.detect_hz).start()

        self.run_name = 'smartcity_' + time.strftime('%Y%m%d_%H%M%S')
        self.logger = SmartCityCsvLogger(log_dir=self.log_dir, run_name=self.run_name)
        if self.record_enabled:
            vid_path = os.path.join(self.log_dir, self.run_name + '.avi')
            self.recorder = FrameRecorder(vid_path, fps=self.control_hz)
        self._start_t = time.time()
        self._last_step_t = None

    def arm(self):
        with self._step_lock:
            self.ctrl.reset()
            self._prev_ctrl_mode = 'LANE_FOLLOW'
            self.armed = True
            self._arm_t = time.time()

    def disarm(self):
        with self._step_lock:
            self.armed = False
            try:
                self.driver.stop()
            except Exception:
                pass

    def emergency_stop(self):
        self.armed = False
        try:
            self.driver.stop()
        except Exception:
            pass

    def set_param(self, key, val):
        with self._step_lock:
            if key == 'yolo_conf':
                self.yolo_conf = float(val)
            elif key == 'road_roi_top':
                self.ctrl.set_road_roi_top(float(val))
            else:
                self.ctrl.update_params({key: float(val)})

    def save_tuned_config(self, save_path='configs/smart_city_tuned.yaml'):
        payload = {
            'lane': {'road_roi_top': self.ctrl.road_roi_top, 'warp_src': self.ctrl.warp_src},
            'smart_city': dict(self.ctrl.params),
        }
        payload['smart_city']['yolo_conf'] = round(float(self.yolo_conf), 3)
        out_dir = os.path.dirname(os.path.abspath(save_path))
        if out_dir and not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        with io.open(save_path, 'w', encoding='utf-8') as fh:
            fh.write('# Smart City tuned parameters saved on Jetson Nano\n')
            fh.write(yaml_safe_dump(payload))
        return save_path

    def save_snapshot(self, out_dir='data/smart_city_snaps'):
        if self._last_raw_bgr is None:
            return None
        if not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        ts = time.strftime('%Y%m%d_%H%M%S') + ('_%03d' % (int(time.time() * 1000) % 1000))
        raw_p = os.path.join(out_dir, 'raw_' + ts + '.jpg')
        cv2.imwrite(raw_p, self._last_raw_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if self._last_clean_bgr is not None:
            cln_p = os.path.join(out_dir, 'clean_' + ts + '.jpg')
            cv2.imwrite(cln_p, self._last_clean_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        return raw_p

    def step_once(self, lidar_state=None):
        if self.grabber is None:
            return None
        frame, frame_id = self.grabber.read()
        if frame is None:
            return None

        with self._step_lock:
            return self._step_once_locked(frame, frame_id, lidar_state=lidar_state)

    def _step_once_locked(self, frame, frame_id, lidar_state=None):
        now = time.time()
        dt = (now - self._last_step_t) if self._last_step_t is not None else (1.0 / self.control_hz)
        self._last_step_t = now
        sim_t = now - self._start_t
        if dt > 0.0:
            self._fps_dts.append(dt)
            if len(self._fps_dts) > 30:
                self._fps_dts.pop(0)

        if frame.shape[1] != self.proc_w or frame.shape[0] != self.proc_h:
            raw_bgr = cv2.resize(frame, (self.proc_w, self.proc_h), interpolation=cv2.INTER_AREA)
        else:
            raw_bgr = frame
        self._last_raw_bgr = raw_bgr

        lane_bgr = self.lane_shading.apply(raw_bgr)
        road_logits = self.lane_model.infer(lane_bgr)
        self._last_lane_ms = float(self.lane_model.last_infer_ms)
        self._last_road_logits = road_logits

        ran_yolo = False
        if self.see_worker is not None:
            self.see_worker.submit(raw_bgr, frame_id, conf_override=self.yolo_conf)
            dets, see_ms, see_seq, see_fps, clean_bgr = self.see_worker.get()
            if see_seq != self._last_see_seq:
                ran_yolo = True
                self._last_see_seq = see_seq
            self._last_see_dets = dets
            self._last_see_ms = see_ms
            self._last_see_fps = see_fps
            if clean_bgr is not None:
                self._last_clean_bgr = clean_bgr
        else:
            if self._step_idx % self.yolo_stride == 0:
                clean_bgr = self.see_pre.process(raw_bgr)
                self._last_clean_bgr = clean_bgr
                self._last_see_dets = self.see_model.detect(clean_bgr, conf_default=self.yolo_conf)
                self._last_see_ms = float(self.see_model.last_infer_ms)
                self._last_see_seq += 1
                self._last_see_fps = 1000.0 / max(1.0, self._last_see_ms)
                ran_yolo = True

        dark_zone = self.ctrl.sense.is_dark_zone(raw_bgr)
        ctrl_out = self.ctrl.step(
            road_logits, self._last_see_dets, dt, sim_t,
            ran_yolo=ran_yolo, lidar_state=lidar_state, dark_zone=dark_zone,
            frame_bgr=lane_bgr,
        )
        self._last_ctrl = ctrl_out

        cur_mode = ctrl_out['mode']
        prev_mode = self._prev_ctrl_mode
        exiting_turn = (
            prev_mode in ('TURN_LEFT', 'TURN_RIGHT')
            and cur_mode not in ('TURN_LEFT', 'TURN_RIGHT')
        )
        swing_to_turn = (prev_mode == 'SWING_OUT_RIGHT' and cur_mode == 'TURN_RIGHT')
        self._prev_ctrl_mode = cur_mode

        out_steer, out_thr = 0.0, 0.0
        if self.armed:
            ramp = min(1.0, max(0.0, (now - self._arm_t) / max(0.05, self.soft_start_s)))
            tgt_steer = float(ctrl_out['steer'])
            tgt_thr = float(ctrl_out['throttle']) * ramp
            if exiting_turn:
                # Vua ket thuc cu re -> tra banh lai ngay ve gan 0 de tranh over-steer lech khoi lan!
                self._sent_steer = max(-0.25, min(0.25, tgt_steer))
            # Slew-rate du nhanh de be lai cua 90 do, chuyen tu mo cua -> be phai & can thang sau cua
            if swing_to_turn or cur_mode == 'TURN_RIGHT':
                max_ds = max(0.26, 8.5 * dt)
            elif self.ctrl.post_turn_align_rem_s > 0.0:
                max_ds = max(0.22, 8.0 * dt)
            else:
                max_ds = max(0.12, 5.0 * dt)
            max_dt_up = max(0.03, 0.60 * dt)
            max_dt_dn = max(0.08, 3.0 * dt)
            self._sent_steer += max(-max_ds, min(max_ds, tgt_steer - self._sent_steer))
            if cur_mode in ('WAIT_RED', 'STOP_HOLD', 'CONFLICT_PAUSE', 'POST_TURN_REVERSE') and tgt_thr == 0.0:
                # Giu dung neutral khi chuyen pha ESC, dung den do hoac STOP.
                self._sent_thr = 0.0
            else:
                if cur_mode == 'POST_TURN_REVERSE':
                    # Chuoi Phanh -> Neutral -> Lui -> Dung can dut khoat cho ESC 2 nhip nhung khong vuot +-0.24
                    step_t = max(0.16, 4.0 * dt)
                elif abs(tgt_thr) <= abs(self._sent_thr) and (tgt_thr * self._sent_thr >= 0.0):
                    # Giam ga ve 0 (du dang tien hay dang lui) -> dung dut khoat!
                    step_t = max_dt_dn
                elif tgt_thr < 0.0:
                    step_t = max(0.05, 1.20 * dt)
                else:
                    step_t = max_dt_up
                self._sent_thr += max(-step_t, min(step_t, tgt_thr - self._sent_thr))
            out_steer = float(self._sent_steer)
            out_thr = float(self._sent_thr)
            self.driver.set(out_steer, out_thr)
        elif now - self._last_idle_stop_t >= 0.25:
            self._last_idle_stop_t = now
            self._sent_steer = 0.0
            self._sent_thr = 0.0
            self.driver.stop()

        ls = lidar_state if lidar_state is not None else LidarState(active=False)
        op = ctrl_out['openings']
        det_str = ';'.join('%s:%.2f:%.0f' % (d['class_name'], d['conf'], d['h']) for d in self._last_see_dets[:4])
        if self.logger is not None:
            self.logger.log([
                round(now, 3), round(sim_t, 3), int(frame_id),
                round(self._last_lane_ms, 1), round(self._last_see_ms, 1),
                int(self._last_see_seq), round(self._last_see_fps, 1),
                1 if ctrl_out['found'] else 0, round(ctrl_out['cte'], 3),
                round(op['left'], 2), round(op['fwd'], 2), round(op['right'], 2), round(op['fwd_depth'], 1),
                ctrl_out['mode'], ctrl_out['latched_sign'] or '', det_str,
                1 if ls.active else 0, round(ls.min_front_m, 2), round(ls.min_left_m, 2), round(ls.min_right_m, 2),
                1 if self.armed else 0, round(out_steer, 3), round(out_thr, 3), ctrl_out['sense_event'],
            ])

        if self.recorder is not None:
            vis = self._render_preview_locked()
            if vis is not None:
                self.recorder.write(vis)

        self._step_idx += 1
        main_fps = (len(self._fps_dts) / sum(self._fps_dts)) if self._fps_dts and sum(self._fps_dts) > 0 else 0.0
        return {
            'frame_id': int(frame_id),
            'sim_t': round(sim_t, 2),
            'main_fps': round(main_fps, 1),
            'lane_ms': round(self._last_lane_ms, 1),
            'see_ms': round(self._last_see_ms, 1),
            'see_fps': round(self._last_see_fps, 1),
            'armed': self.armed,
            'steer': round(out_steer, 3),
            'throttle': round(out_thr, 3),
            'ctrl': ctrl_out,
            'detections': list(self._last_see_dets),
        }

    def render_preview_bgr(self):
        with self._step_lock:
            return self._render_preview_locked()

    def _render_preview_locked(self):
        if self._last_raw_bgr is None:
            return None
        pw, ph = self.proc_w, self.proc_h
        roi_y0 = self.ctrl.roi_y0

        # Panel trai: Anh camera + lop xanh Model 1 (can khop hinh hoc fisheye) + khung Model 2
        use_clean = self._last_clean_bgr is not None
        base = self._last_clean_bgr if use_clean else self._last_raw_bgr
        panel1 = base.copy()
        if self._last_road_logits is not None:
            r_mask = (self._last_road_logits > 0.0).astype(np.uint8) * 255
            model_y0 = self.ctrl.model_roi_y0
            r_up = cv2.resize(r_mask, (pw, ph - model_y0), interpolation=cv2.INTER_NEAREST)
            full_mask = np.zeros((ph, pw), dtype=np.uint8)
            full_mask[model_y0:, :] = r_up
            full_mask[:roi_y0] = 0
            if use_clean and self.see_pre is not None and self.see_pre._map1 is not None:
                full_mask = cv2.remap(
                    full_mask, self.see_pre._map1, self.see_pre._map2,
                    cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                )
            ov = panel1.copy()
            ov[full_mask > 0] = (38, 175, 42)
            panel1 = cv2.addWeighted(ov, 0.42, panel1, 0.58, 0)
        cv2.line(panel1, (0, roi_y0), (pw, roi_y0), (0, 220, 255), 1)
        # Ve vach ranh gioi vung nhan lenh bien bao BEN PHAI (x >= sign_min_x_frac * pw)
        min_x_px = int(round(float(self.ctrl.params.get('sign_min_x_frac', 0.50)) * pw))
        for y_dash in range(0, ph, 10):
            cv2.line(panel1, (min_x_px, y_dash), (min_x_px, min(ph - 1, y_dash + 5)), (255, 220, 0), 1)
        cv2.putText(panel1, 'BIEN PHAI ->', (min(pw - 76, min_x_px + 3), 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 220, 0), 1, cv2.LINE_AA)
        # Ve vach do ngang chi nguong y_den dung truoc vach khi dang gap den do!
        cur_m_vis = self._last_ctrl.get('mode', '') if self._last_ctrl else ''
        if cur_m_vis in ('APPROACH_RED', 'WAIT_RED'):
            y_red = int(round(float(self.ctrl.params.get('red_stop_cy', 26.0))))
            for xr in range(pw // 2, pw, 10):
                cv2.line(panel1, (xr, y_red), (min(pw - 1, xr + 5), y_red), (40, 40, 255), 1)
            cv2.putText(panel1, 'DUNG DEN DO', (pw - 82, min(ph - 4, y_red + 11)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.33, (60, 60, 255), 1, cv2.LINE_AA)

        prim = self.ctrl.last_primary_det
        prim_bb = prim.get('bbox') if isinstance(prim, dict) else None
        right_cnt = sum(
            1 for d in self._last_see_dets
            if (float(d.get('cx', 0.0)) >= min_x_px) or (d['class_name'] in ('tl_red', 'tl_yellow', 'tl_green', 'sign_stop'))
        )
        for d in self._last_see_dets:
            x1, y1, x2, y2 = [int(round(v)) for v in d['bbox']]
            in_right = (float(d.get('cx', 0.0)) >= min_x_px) or (d['class_name'] in ('tl_red', 'tl_yellow', 'tl_green', 'sign_stop'))
            is_prim = (prim_bb is not None and d.get('bbox') == prim_bb)
            if not in_right:
                col, thick, tag = (130, 130, 130), 1, '[BO] '
            elif right_cnt >= 2 and prim_bb is not None and not is_prim and d['class_name'] != 'tl_green':
                col, thick, tag = (160, 160, 160), 1, '[NGOAI] '
            else:
                col = SEE_COLORS_BGR.get(d['class_id'], (0, 255, 255))
                thick = 3 if (right_cnt >= 2 and is_prim) else 2
                tag = '[*] ' if (right_cnt >= 2 and is_prim) else ''
            cv2.rectangle(panel1, (x1, y1), (x2, y2), col, thick)
            lbl = '%s%s %.2f (%dpx)' % (tag, SEE_SHORT.get(d['class_id'], d['class_name']), d['conf'], int(round(d['h'])))
            cv2.putText(panel1, lbl, (max(2, x1), max(14, y1 - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, col, 1, cv2.LINE_AA)

        panel2 = np.zeros((ph, pw, 3), dtype=np.uint8)
        if self.ctrl.debug_road_bev is not None:
            rb_vis = self.ctrl.debug_road_bev
            if rb_vis.shape[0] != ph or rb_vis.shape[1] != pw:
                rb_vis = cv2.resize(rb_vis, (pw, ph), interpolation=cv2.INTER_NEAREST)
            panel2[rb_vis > 0] = (28, 125, 32)
        if self.ctrl.debug_white_bev is not None:
            wb_vis = self.ctrl.debug_white_bev
            if wb_vis.shape[0] != ph or wb_vis.shape[1] != pw:
                wb_vis = cv2.resize(wb_vis, (pw, ph), interpolation=cv2.INTER_NEAREST)
            panel2[wb_vis > 0] = (235, 235, 235)
        if self.ctrl.debug_yellow_bev is not None:
            yb_vis = self.ctrl.debug_yellow_bev
            if yb_vis.shape[0] != ph or yb_vis.shape[1] != pw:
                yb_vis = cv2.resize(yb_vis, (pw, ph), interpolation=cv2.INTER_NEAREST)
            panel2[yb_vis > 0] = (0, 235, 255)
        # Ve vach CAM danh dau goc ngang trang (GOC_L / GOC_R) & vach TIM danh dau CROSSWALK!
        if self.ctrl.corner_l_y is not None:
            yl = int(round(self.ctrl.corner_l_y))
            cv2.line(panel2, (8, yl), (140, yl), (0, 165, 255), 2)
        if self.ctrl.corner_r_y is not None:
            yr = int(round(self.ctrl.corner_r_y))
            cv2.line(panel2, (180, yr), (pw - 8, yr), (0, 165, 255), 2)
        if self.ctrl.crosswalk_y is not None:
            ycw = int(round(self.ctrl.crosswalk_y))
            cv2.line(panel2, (90, ycw), (pw - 90, ycw), (255, 110, 255), 2)
            cv2.putText(panel2, 'CW', (92, max(14, ycw - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 150, 255), 1, cv2.LINE_AA)
        trig_y = int(round(float(self.ctrl.params.get('white_corner_trigger_y', 172.0))))
        if self._last_ctrl and self._last_ctrl.get('mode', '').startswith(('ARM_TURN', 'DELAY_TURN')):
            for xd in range(8, pw - 8, 12):
                cv2.line(panel2, (xd, trig_y), (min(pw - 8, xd + 6), trig_y), (0, 140, 255), 1)
        cv2.line(panel2, (pw // 2, 0), (pw // 2, ph), (70, 70, 70), 1)
        if len(self.ctrl.debug_bev_pts) >= 2:
            pts = np.array([[int(p[0]), int(p[1])] for p in self.ctrl.debug_bev_pts], np.int32)
            path_col = (255, 255, 0) if self.ctrl.yellow_active else (0, 220, 255)
            cv2.polylines(panel2, [pts], False, path_col, 2)
        if self.ctrl.debug_target is not None:
            cv2.circle(panel2, (int(self.ctrl.debug_target[0]), int(self.ctrl.debug_target[1])),
                       6, (255, 80, 255), -1)

        c = self._last_ctrl or {'mode': 'IDLE', 'latched_sign': None, 'steer': 0.0, 'throttle': 0.0}
        op = self.ctrl.debug_open
        mode_txt = c['mode']
        if mode_txt in ('DELAY_TURN_LEFT', 'DELAY_TURN_RIGHT'):
            mode_txt = '%s (%.1f/%.1fs)' % (mode_txt.replace('DELAY_TURN_', 'DI_THANG_'), self.ctrl.delay_elapsed_s, self.ctrl.delay_target_s)
        elif mode_txt == 'SWING_OUT_RIGHT':
            mode_txt = 'MO_CUA_PHAI (%.2f/%.2fs)' % (self.ctrl.swing_elapsed_s, self.ctrl.swing_target_s)
        elif mode_txt == 'POST_TURN_REVERSE':
            reverse_labels = ('PHANH', 'GA 0', 'LUI THANG', 'QUET BIEN', 'XONG')
            mode_txt = 'SAU CUA: ' + reverse_labels[self.ctrl.reverse_phase]
        elif mode_txt in ('TURN_LEFT', 'TURN_RIGHT'):
            mode_txt = '%s (%.1f/%.1fs)' % (mode_txt, self.ctrl.turn_elapsed_s, float(self.ctrl.params['turn_duration_s']))
        cv2.putText(panel2, 'FSM: %s' % mode_txt, (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 240, 255), 1, cv2.LINE_AA)
        latch_txt = c['latched_sign'] or (
            'BEV_AUTO' if (c['mode'] in ('TURN_LEFT', 'TURN_RIGHT') and self.ctrl.last_turn_source == 'bev_auto_corner') else 'NONE'
        )
        cv2.putText(panel2, 'LATCH: %s' % latch_txt, (8, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (120, 255, 160), 1, cv2.LINE_AA)
        if self.ctrl.yellow_active:
            yel_tag = 'YEL=GIU' if self.ctrl.yellow_gap_t >= 0.14 else 'YEL=LAN'
        else:
            yel_tag = 'YEL=MAT' if self.ctrl.yellow_seen_rem_s > 0.0 else 'YEL=--'
        cv2.putText(panel2, 'OPEN L=%.2f F=%.2f R=%.2f d=%.0f | %s' % (
            op['left'], op['fwd'], op['right'], op.get('fwd_depth', 0.0), yel_tag),
            (8, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (215, 225, 235), 1, cv2.LINE_AA)

        body = np.hstack([panel1, panel2])
        bar_col = (24, 90, 32) if self.armed else (35, 35, 45)
        banner = np.full((34, body.shape[1], 3), bar_col, dtype=np.uint8)
        main_fps = (len(self._fps_dts) / sum(self._fps_dts)) if self._fps_dts and sum(self._fps_dts) > 0 else 0.0
        rd_pct = (100.0 * float(np.mean(self._last_road_logits > 0.0))) if self._last_road_logits is not None else 0.0
        txt = '%s | FPS=%.1f | Lane=%.1fms(%.0f%%) | SEE=%.1fms | lai=%+.2f ga=%.2f | obeyed=%d' % (
            'CHAY THAT' if self.armed else 'DUNG',
            main_fps, self._last_lane_ms, rd_pct,
            self._last_see_ms,
            float(c['steer']), float(c['throttle']), len(self.ctrl.signs_obeyed),
        )
        cv2.putText(banner, txt, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (240, 250, 255), 1, cv2.LINE_AA)
        return np.vstack([banner, body])

    def run_cli(self, max_seconds=240.0, max_frames=None, auto_arm=True):
        self.open_camera()
        if auto_arm:
            self.arm()
        t_end = time.time() + float(max_seconds)
        period = 1.0 / max(1.0, self.control_hz)
        last_print = 0.0
        try:
            while time.time() < t_end:
                if max_frames is not None and self._step_idx >= int(max_frames):
                    break
                t0 = time.time()
                info = self.step_once()
                if info is None:
                    if self.source_kind in ('synthetic', 'video'):
                        break
                    time.sleep(0.01)
                    continue
                if time.time() - last_print >= 1.0:
                    last_print = time.time()
                    print('[SC t=%5.1fs] fps=%4.1f | lane=%4.1fms | see=%4.1fms | mode=%-14s | latch=%-16s | steer=%+.2f thr=%.2f | dets=%d' % (
                        info['sim_t'], info['main_fps'], info['lane_ms'], info['see_ms'],
                        info['ctrl']['mode'], str(info['ctrl']['latched_sign']),
                        info['steer'], info['throttle'], len(info['detections']),
                    ))
                slp = period - (time.time() - t0)
                if slp > 0.0 and self.source_kind != 'synthetic':
                    time.sleep(slp)
        except KeyboardInterrupt:
            print('\n[SC] Nhan Ctrl+C -> dung xe an toan.')
        finally:
            self.close()

    def close(self):
        self.emergency_stop()
        if self.see_worker is not None:
            self.see_worker.stop()
            self.see_worker = None
        if self.grabber is not None:
            try:
                self.grabber.stop()
            except Exception:
                pass
            self.grabber = None
        if self.recorder is not None:
            try:
                self.recorder.close()
            except Exception:
                pass
            self.recorder = None
        if self.logger is not None:
            try:
                self.logger.close()
            except Exception:
                pass
            self.logger = None
        if self.see_model is not None:
            self.see_model.close()
        if self.lane_model is not None:
            self.lane_model.close()
        if self.driver is not None:
            try:
                self.driver.close()
            except Exception:
                pass
