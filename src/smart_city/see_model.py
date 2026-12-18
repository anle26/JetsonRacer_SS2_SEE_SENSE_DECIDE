# -*- coding: utf-8 -*-
"""Model 2 — YOLO SEE (10 lop bien bao & den giao thong) cho Jetson Nano & PC.

Tu dong chay TensorRT FP16 (libcuda.so khong can pycuda) tren Jetson Nano,
fallback sang ONNXRuntime / cv2.dnn tren laptop.
Python 3.6 compatible.
"""

from __future__ import print_function

import os
import time

import cv2
import numpy as np

from .trt_runtime import SHARED_TRT_GPU_LOCK, TensorRTEngine

SEE_CLASSES = (
    'sign_stop',         # 0
    'sign_speed_limit',  # 1
    'sign_turn_left',    # 2
    'sign_turn_right',   # 3
    'sign_go_straight',  # 4
    'sign_no_entry',     # 5
    'sign_pedestrian',   # 6
    'tl_red',            # 7
    'tl_yellow',         # 8
    'tl_green',          # 9
)

SEE_COLORS_BGR = {
    0: (40, 40, 240),
    1: (0, 145, 255),
    2: (246, 130, 59),
    3: (212, 182, 6),
    4: (94, 197, 34),
    5: (80, 72, 236),
    6: (255, 190, 40),
    7: (30, 30, 255),
    8: (0, 220, 255),
    9: (40, 220, 40),
}

SEE_SHORT = {
    0: 'STOP',
    1: 'SPEED',
    2: 'LEFT',
    3: 'RIGHT',
    4: 'STRAIGHT',
    5: 'NO_ENTRY',
    6: 'PED',
    7: 'RED',
    8: 'YELLOW',
    9: 'GREEN',
}


def letterbox_bgr(img, new_size=416, color=(114, 114, 114)):
    h, w = img.shape[:2]
    r = min(float(new_size) / float(h), float(new_size) / float(w))
    nw = int(round(w * r))
    nh = int(round(h * r))
    dw = (new_size - nw) * 0.5
    dh = (new_size - nh) * 0.5
    if (w, h) != (nw, nh):
        img = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))
    padded = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return padded, r, left, top


def decode_yolo_output(raw_out, img_w, img_h, ratio, pad_x, pad_y,
                       conf_default=0.36, conf_red=0.30, conf_green=0.65,
                       conf_no_entry=0.58, iou_thresh=0.45, classes=SEE_CLASSES):
    arr = np.asarray(raw_out, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    if arr.shape[1] < 5:
        return []

    boxes_xywh = arr[:, :4]
    cls_scores = arr[:, 4:]
    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls_ids)), cls_ids]

    min_conf = min(float(conf_default), float(conf_red))
    keep = scores >= min_conf
    if not np.any(keep):
        return []

    boxes_xywh = boxes_xywh[keep]
    cls_ids = cls_ids[keep]
    scores = scores[keep]

    final_keep = []
    for i in range(len(cls_ids)):
        cid = int(cls_ids[i])
        cname = classes[cid] if cid < len(classes) else str(cid)
        if cname == 'tl_red':
            th = float(conf_red)
        elif cname == 'tl_green':
            th = float(conf_green)
        elif cname == 'sign_no_entry':
            th = max(float(conf_default), float(conf_no_entry))
        else:
            th = float(conf_default)
        if float(scores[i]) >= th:
            final_keep.append(i)
    if not final_keep:
        return []

    idx = np.array(final_keep, dtype=np.int32)
    boxes_xywh = boxes_xywh[idx]
    cls_ids = cls_ids[idx]
    scores = scores[idx]

    cx = (boxes_xywh[:, 0] - pad_x) / ratio
    cy = (boxes_xywh[:, 1] - pad_y) / ratio
    bw = boxes_xywh[:, 2] / ratio
    bh = boxes_xywh[:, 3] / ratio
    x1 = np.clip(cx - bw * 0.5, 0.0, float(img_w))
    y1 = np.clip(cy - bh * 0.5, 0.0, float(img_h))
    x2 = np.clip(cx + bw * 0.5, 0.0, float(img_w))
    y2 = np.clip(cy + bh * 0.5, 0.0, float(img_h))

    nms_boxes = []
    for i in range(len(scores)):
        nms_boxes.append([float(x1[i]), float(y1[i]), float(max(1.0, x2[i] - x1[i])), float(max(1.0, y2[i] - y1[i]))])

    nms_idx = cv2.dnn.NMSBoxes(nms_boxes, [float(s) for s in scores], min_conf, float(iou_thresh))
    if nms_idx is None or len(nms_idx) == 0:
        return []

    out = []
    area_img = max(1.0, float(img_w * img_h))
    for k in np.array(nms_idx).reshape(-1):
        i = int(k)
        cid = int(cls_ids[i])
        bx1, by1, bx2, by2 = float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i])
        w_px = max(1.0, bx2 - bx1)
        h_px = max(1.0, by2 - by1)
        out.append({
            'class_id': cid,
            'class_name': classes[cid] if cid < len(classes) else str(cid),
            'conf': round(float(scores[i]), 3),
            'bbox': [round(bx1, 1), round(by1, 1), round(bx2, 1), round(by2, 1)],
            'cx': round((bx1 + bx2) * 0.5, 1),
            'cy': round((by1 + by2) * 0.5, 1),
            'w': round(w_px, 1),
            'h': round(h_px, 1),
            'area_ratio': round((w_px * h_px) / area_img, 5),
        })
    out.sort(key=lambda d: -d['h'])
    return out


class SeeYoloModel(object):
    """Chay YOLO SEE bang TensorRT FP16 (Jetson Nano) hoac ONNX/cv2.dnn (PC)."""

    def __init__(self, engine_path='models/yolov5nu_see_416.engine', onnx_path=None,
                 input_size=416, backend='auto', conf_default=0.36, conf_red=0.30,
                 conf_green=0.65, conf_no_entry=0.58, iou_thresh=0.45,
                 classes=SEE_CLASSES, gpu_lock=None):
        self.engine_path = engine_path
        self.onnx_path = onnx_path or (os.path.splitext(engine_path)[0] + '.onnx')
        self.input_size = int(input_size)
        self.conf_default = float(conf_default)
        self.conf_red = float(conf_red)
        self.conf_green = float(conf_green)
        self.conf_no_entry = float(conf_no_entry)
        self.iou_thresh = float(iou_thresh)
        self.classes = tuple(classes)
        self._gpu_lock = gpu_lock if gpu_lock is not None else SHARED_TRT_GPU_LOCK

        self.backend = 'none'
        self._trt = None
        self._ort = None
        self._ort_in = None
        self._dnn = None
        self.last_infer_ms = 0.0

        req = str(backend or 'auto').lower()
        if req in ('auto', 'trt'):
            try:
                self._trt = TensorRTEngine(self.engine_path, onnx_path=self.onnx_path)
                self.backend = 'trt'
                return
            except Exception as exc:
                if req == 'trt':
                    raise
                print('[SEE] Khong nap duoc TensorRT (%s) -> thu ONNX/cv2.dnn...' % exc)

        if not os.path.isfile(self.onnx_path):
            raise IOError('Khong tim thay model SEE ONNX: %s' % self.onnx_path)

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

    def detect(self, bgr, conf_default=None):
        if bgr is None:
            return []
        h, w = bgr.shape[:2]
        padded, ratio, pad_x, pad_y = letterbox_bgr(bgr, self.input_size)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.ascontiguousarray(
            np.transpose(rgb.astype(np.float32) * (1.0 / 255.0), (2, 0, 1))[None, ...]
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

        c_def = self.conf_default if conf_default is None else float(conf_default)
        return decode_yolo_output(
            raw, w, h, ratio, pad_x, pad_y,
            conf_default=c_def, conf_red=self.conf_red, conf_green=self.conf_green,
            conf_no_entry=self.conf_no_entry, iou_thresh=self.iou_thresh, classes=self.classes,
        )

    def close(self):
        if self._trt is not None:
            try:
                self._trt.close()
            except Exception:
                pass
            self._trt = None
