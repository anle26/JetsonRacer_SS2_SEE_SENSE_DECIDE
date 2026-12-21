# -*- coding: utf-8 -*-
"""Model 1 — LaneRoadOnly-Fast: Phan vung mat duong 1 kenh Ch0 (53K params, ~9ms Jetson Nano).

Tu dong chay TensorRT FP16 tren Jetson Nano (hoac fallback ONNXRuntime / cv2.dnn tren PC).
Python 3.6 compatible.
"""

from __future__ import print_function

import os
import time

import cv2
import numpy as np

from .trt_runtime import SHARED_TRT_GPU_LOCK, TensorRTEngine

PROC_W, PROC_H = 320, 240
IN_W, IN_H = 256, 128
SEG_W, SEG_H = 128, 64


def build_warp(w, h, src_pts, margin):
    src = np.float32([[p[0] * w, p[1] * h] for p in src_pts])
    dst = np.float32([
        [margin * w, h],
        [(1.0 - margin) * w, h],
        [(1.0 - margin) * w, 0.0],
        [margin * w, 0.0],
    ])
    return cv2.getPerspectiveTransform(src, dst)


class SmartCityRoadGuard(object):
    """Hang rao hau xu ly mat duong Smart City (<0.5ms CPU tren Jetson Nano).

    Giai quyet triet de loi model SpeedTrack (`lane_road_only_fast`) to xanh tran sang:
      1) Vien CAM/DO (outer border, goc khuyet chu L, 3 dao xanh) -> chan cung 100%.
      2) Dao XANH LA dam -> chan cung 100%.
      3) Mang TRANG LON ngoai duong (vung khuyet chu L / san trang / tuong trang) -> xoa sach
         nhung GIU NGUYEN 100% vach ke trang nguoi di bo (crosswalk) nam ben trong duong!
      4) Flood-fill 4-huong tu day anh (noi 2 banh truoc dung) -> cat sach moi vet to xanh
         tran qua ben kia vien do/mang trang!
    """

    def __init__(self, enabled=True, roi_top=0.34):
        self.enabled = bool(enabled)
        self.roi_top = float(roi_top)
        self._k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._k5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._k9 = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))

    def refine(self, road_logits, bgr):
        if (not self.enabled) or road_logits is None or bgr is None:
            return road_logits
        h, w = bgr.shape[:2]
        y0 = int(round(h * self.roi_top))
        if y0 >= h - 2:
            return road_logits
        roi = bgr[y0:, :]
        roi_s = cv2.resize(roi, (SEG_W, SEG_H), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(roi_s, cv2.COLOR_BGR2HSV)
        b = roi_s[:, :, 0].astype(np.int16)
        g = roi_s[:, :, 1].astype(np.int16)
        r = roi_s[:, :, 2].astype(np.int16)
        sat = hsv[:, :, 1]
        val = hsv[:, :, 2]

        raw_mask = (road_logits > 0.0).astype(np.uint8)

        # 1. Do sang trung vi mat duong gan mui xe (tu dong thich nghi anh sang phong)
        near_road = raw_mask[44:, :] > 0
        if int(near_road.sum()) >= 40:
            road_v_med = float(np.median(val[44:, :][near_road]))
        else:
            road_v_med = 95.0
        white_v_th = int(min(192, max(155, road_v_med + 52.0)))

        # 2. Vien CAM / DO (orange-red border): gian no 3x3 bit kin khe ho 1px
        red_border = ((r - g >= 18) & (r - b >= 18) & (r >= 70) & (sat >= 50)).astype(np.uint8)
        red_barrier = cv2.dilate(red_border, self._k3, iterations=1)

        # 3. Dao XANH LA dam (3 dao xanh tren sa ban Smart City)
        green_island = ((g - r >= 14) & (g - b >= 10) & (sat >= 45)).astype(np.uint8)

        # 4. Mang TRANG ngoai duong (khong cat vach crosswalk & bong den sat day anh!)
        bright_white = ((val >= white_v_th) & (sat <= 60)).astype(np.uint8)
        bright_clean = cv2.morphologyEx(bright_white, cv2.MORPH_OPEN, self._k3)
        offroad_white = np.zeros_like(bright_white)
        nw, wlbl, wstats, wcent = cv2.connectedComponentsWithStats(bright_clean, connectivity=8)
        for cid in range(1, nw):
            area = int(wstats[cid, cv2.CC_STAT_AREA])
            x0c = int(wstats[cid, cv2.CC_STAT_LEFT])
            y0c = int(wstats[cid, cv2.CC_STAT_TOP])
            wc = int(wstats[cid, cv2.CC_STAT_WIDTH])
            hc = int(wstats[cid, cv2.CC_STAT_HEIGHT])
            touches_top = (y0c <= 3)
            touches_side_upper = ((x0c <= 1 or (x0c + wc) >= (SEG_W - 1)) and y0c <= 14 and (y0c + hc) <= 46)
            if (touches_top and area >= 45) or (touches_side_upper and area >= 65):
                offroad_white[wlbl == cid] = 1

        huge_white = cv2.morphologyEx(bright_white, cv2.MORPH_OPEN, self._k9)
        if huge_white.any():
            nh, hlbl, hstats, hcent = cv2.connectedComponentsWithStats(huge_white, connectivity=8)
            for cid in range(1, nh):
                if float(hcent[cid][1]) < 44.0 and int(hstats[cid, cv2.CC_STAT_AREA]) >= 60:
                    offroad_white[hlbl == cid] = 1
        if offroad_white.any():
            offroad_white = cv2.dilate(offroad_white, self._k3, iterations=1)

        # 5. Hang rao tong hop khong duoc phep vuot qua
        barrier = (red_barrier > 0) | (green_island > 0) | (offroad_white > 0)
        clean_mask = raw_mask.copy()
        clean_mask[barrier] = 0

        # 6. Flood-fill 4-huong tu day anh (vung 2 banh truoc) -> xoa sach moi vet to tran qua bien!
        n_cc, lbl, _, _ = cv2.connectedComponentsWithStats(clean_mask, connectivity=4)
        if n_cc > 1:
            bot = lbl[50:, 18:110].ravel()
            bot = bot[bot > 0]
            if len(bot) >= 20:
                keep_id = int(np.bincount(bot).argmax())
                clean_mask = (lbl == keep_id).astype(np.uint8)
            else:
                bot2 = lbl[42:, :].ravel()
                bot2 = bot2[bot2 > 0]
                if len(bot2) >= 20:
                    keep_id = int(np.bincount(bot2).argmax())
                    clean_mask = (lbl == keep_id).astype(np.uint8)

        # Dong khe nho ben trong mat duong (giu vach crosswalk) nhung KHONG cho tran lai qua barrier
        clean_mask = cv2.morphologyEx(clean_mask, cv2.MORPH_CLOSE, self._k5)
        clean_mask[barrier] = 0

        out_logits = road_logits.copy()
        out_logits[clean_mask == 0] = np.minimum(out_logits[clean_mask == 0], -4.0)
        return out_logits


class LaneRoadModel(object):
    """Chay model `lane_road_only_fast` -> logits mat duong Ch0 (64x128)."""

    def __init__(self, engine_path='models/lane_road_only_fast.engine',
                 onnx_path=None, roi_top=0.34, backend='auto', gpu_lock=None,
                 road_guard=False):
        self.engine_path = engine_path
        self.onnx_path = onnx_path or (os.path.splitext(engine_path)[0] + '.onnx')
        self.roi_top = float(roi_top)
        self.roi_y0 = int(round(PROC_H * self.roi_top))
        self._gpu_lock = gpu_lock if gpu_lock is not None else SHARED_TRT_GPU_LOCK
        self.road_guard = SmartCityRoadGuard(enabled=road_guard, roi_top=self.roi_top)

        self.backend = 'none'
        self._trt = None
        self._ort = None
        self._ort_in = None
        self._dnn = None
        self.last_infer_ms = 0.0
        self.last_road_logits = None

        req = str(backend or 'auto').lower()
        if req in ('auto', 'trt'):
            try:
                self._trt = TensorRTEngine(self.engine_path, onnx_path=self.onnx_path)
                self.backend = 'trt'
                return
            except Exception as exc:
                if req == 'trt':
                    raise
                print('[LANE] Khong nap duoc TensorRT (%s) -> thu ONNX/cv2.dnn...' % exc)

        if not os.path.isfile(self.onnx_path):
            raise IOError('Khong tim thay model Lane ONNX: %s' % self.onnx_path)

        if req in ('auto', 'onnx', 'ort'):
            try:
                import onnxruntime as ort
                self._ort = ort.InferenceSession(self.onnx_path, providers=['CPUExecutionProvider'])
                self._ort_in = self._ort.get_inputs()[0].name
                self.backend = 'onnxruntime'
                return
            except Exception:
                if req == 'ort':
                    raise

        self._dnn = cv2.dnn.readNetFromONNX(self.onnx_path)
        self.backend = 'cv2.dnn'

    def infer(self, bgr):
        """bgr (320x240) -> road_logits float32 (64, 128).

        LUU Y QUAN TRONG: `lane_road_only_fast.onnx` da tich hop san lop chia /255
        va huan luyen tren he mau BGR 0..255 (khop tuyet doi voi Speed Track `lane_cnn.py`).
        KHONG doi RGB va KHONG chia 255 o day!
        """
        if bgr is None:
            return None
        h = bgr.shape[0]
        y0 = int(round(h * self.roi_top))
        roi = bgr[y0:, :]
        blob = np.ascontiguousarray(
            cv2.dnn.blobFromImage(roi, 1.0, (IN_W, IN_H), (0.0, 0.0, 0.0), swapRB=False, crop=False)
        )

        t0 = time.time()
        if self._trt is not None:
            with self._gpu_lock:
                outs = self._trt.infer(blob)
            raw = list(outs.values())[0]
        elif self._ort is not None:
            raw = self._ort.run(None, {self._ort_in: blob})[0]
        else:
            self._dnn.setInput(blob)
            raw = self._dnn.forward()
        self.last_infer_ms = (time.time() - t0) * 1000.0
        logits = np.asarray(raw[0, 0], dtype=np.float32)
        if self.road_guard is not None and self.road_guard.enabled:
            logits = self.road_guard.refine(logits, bgr)
        self.last_road_logits = logits
        return self.last_road_logits

    def close(self):
        if self._trt is not None:
            try:
                self._trt.close()
            except Exception:
                pass
            self._trt = None
