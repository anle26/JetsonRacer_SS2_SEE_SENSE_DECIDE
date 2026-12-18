# -*- coding: utf-8 -*-
"""Tien xu ly anh rieng cho Model 2 (SEE): khu shading hong IMX219 + khu meo fisheye 160 deg.

Python 3.6 compatible.
"""

from __future__ import print_function

import io
import json
import os

import cv2
import numpy as np


class SeeImagePreprocessor(object):
    """Khu am hong ria IMX219 + khu meo fisheye bang ban do LUT cache (~1.5ms/frame)."""

    def __init__(self, config_path=None):
        self.enabled = False
        self.shading_enabled = False
        self.undistort_enabled = False
        self.cfg = {}
        self._cache_shape = None
        self._gain_map = None
        self._map1 = None
        self._map2 = None

        if config_path and os.path.isfile(config_path):
            with io.open(config_path, 'r', encoding='utf-8') as fh:
                self.cfg = json.load(fh)
            sh = self.cfg.get('shading', {})
            un = self.cfg.get('undistort', {})
            self.shading_enabled = bool(sh.get('enabled', False))
            self.undistort_enabled = bool(un.get('enabled', False))
            self.enabled = self.shading_enabled or self.undistort_enabled

    def _build_maps(self, h, w):
        self._cache_shape = (h, w)
        if self.shading_enabled:
            sh = self.cfg.get('shading', {})
            cx = float(sh.get('center_x_ratio', 0.5)) * w
            cy = float(sh.get('center_y_ratio', 0.5)) * h
            max_r = max(1.0, float(np.hypot(max(cx, w - cx), max(cy, h - cy))))
            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            r2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (max_r * max_r)
            r4 = r2 * r2
            g_b = 1.0 + float(sh.get('blue_k1', 0.0)) * r2 + float(sh.get('blue_k2', 0.0)) * r4
            g_g = 1.0 + float(sh.get('green_k1', 0.0)) * r2 + float(sh.get('green_k2', 0.0)) * r4
            g_r = 1.0 + float(sh.get('red_k1', 0.0)) * r2 + float(sh.get('red_k2', 0.0)) * r4
            self._gain_map = np.stack([g_b, g_g, g_r], axis=-1).astype(np.float32)
        else:
            self._gain_map = None

        if self.undistort_enabled:
            un = self.cfg.get('undistort', {})
            ref_w = float(un.get('ref_w', w))
            ref_h = float(un.get('ref_h', h))
            sx = float(w) / max(1.0, ref_w)
            sy = float(h) / max(1.0, ref_h)
            fx = float(un.get('fx', 210.0)) * sx
            fy = float(un.get('fy', 210.0)) * sy
            cx = float(un.get('cx', ref_w * 0.5)) * sx
            cy = float(un.get('cy', ref_h * 0.5)) * sy
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            dist = np.array(
                [float(un.get('k1', -0.24)), float(un.get('k2', 0.06)),
                 float(un.get('p1', 0.0)), float(un.get('p2', 0.0))],
                dtype=np.float64,
            )
            alpha = float(un.get('alpha', 0.15))
            new_K, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), alpha, (w, h))
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                K, dist, None, new_K, (w, h), cv2.CV_16SC2,
            )
        else:
            self._map1 = None
            self._map2 = None

    def process(self, bgr):
        if bgr is None or not self.enabled:
            return bgr
        h, w = bgr.shape[:2]
        if self._cache_shape != (h, w):
            self._build_maps(h, w)
        out = bgr
        if self._gain_map is not None:
            out = np.clip(out.astype(np.float32) * self._gain_map, 0.0, 255.0).astype(np.uint8)
        if self._map1 is not None:
            out = cv2.remap(out, self._map1, self._map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return out
