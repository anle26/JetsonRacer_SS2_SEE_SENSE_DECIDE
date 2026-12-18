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


class LaneRoadModel(object):
    """Chay model `lane_road_only_fast` -> logits mat duong Ch0 (64x128)."""

    def __init__(self, engine_path='models/lane_road_only_fast.engine',
                 onnx_path=None, roi_top=0.34, backend='auto', gpu_lock=None):
        self.engine_path = engine_path
        self.onnx_path = onnx_path or (os.path.splitext(engine_path)[0] + '.onnx')
        self.roi_top = float(roi_top)
        self.roi_y0 = int(round(PROC_H * self.roi_top))
        self._gpu_lock = gpu_lock if gpu_lock is not None else SHARED_TRT_GPU_LOCK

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
        self.last_road_logits = np.asarray(raw[0, 0], dtype=np.float32)
        return self.last_road_logits

    def close(self):
        if self._trt is not None:
            try:
                self._trt.close()
            except Exception:
                pass
            self._trt = None
