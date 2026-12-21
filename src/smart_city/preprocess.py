# -*- coding: utf-8 -*-
"""Tien xu ly anh CHUAN BIT-EXACT cho Model 2 (SEE):
  1) Khu am hong ria IMX219 bang da thuc bac 3 (`coeff_r`, `coeff_b`, `max_gain`)
  2) Khu meo fisheye 160 deg (`fx`, `fy`, `cx`, `cy`, `dist_coeffs`, `alpha`)

Khop 100% cong thuc luc tao tap huan luyen `dataset_see_clean` (`preprocess_see_data.py`),
giup bien bao xanh o sat ria phai khong bi rua mau hong/tim!

Python 3.6 compatible.
"""

from __future__ import print_function

import io
import json
import os

import cv2
import numpy as np


class SeeImagePreprocessor(object):
    """Khu shading hong IMX219 + khu meo fisheye bang LUT cache (~1.5ms/frame)."""

    def __init__(self, config_path=None):
        self.enabled = False
        self.shading_enabled = False
        self.undistort_enabled = False
        self.cfg = {}
        self._cache_shape = None
        self._inv_r = None
        self._inv_b = None
        self._gain3 = None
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
            cr = sh.get('coeff_r', [0.0, 0.0, 0.0])
            cb = sh.get('coeff_b', [0.0, 0.0, 0.0])
            max_gain = float(sh.get('max_gain', 3.0))

            yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
            cx = (w - 1) * 0.5
            cy = (h - 1) * 0.5
            u = (xx - cx) / max(1.0, cx)
            v = (yy - cy) / max(1.0, cy)
            r2 = (u * u + v * v) * 0.5

            poly_r = np.clip(
                1.0 + float(cr[0]) * r2 + float(cr[1]) * (r2 ** 2) + float(cr[2]) * (r2 ** 3),
                1.0 / max_gain, max_gain,
            )
            poly_b = np.clip(
                1.0 + float(cb[0]) * r2 + float(cb[1]) * (r2 ** 2) + float(cb[2]) * (r2 ** 3),
                1.0 / max_gain, max_gain,
            )
            self._inv_r = (1.0 / poly_r).astype(np.float32)
            self._inv_b = (1.0 / poly_b).astype(np.float32)
            self._gain3 = np.ascontiguousarray(
                np.dstack([self._inv_b, np.ones((h, w), dtype=np.float32), self._inv_r])
            )
        else:
            self._inv_r = None
            self._inv_b = None
            self._gain3 = None

        if self.undistort_enabled:
            un = self.cfg.get('undistort', {})
            img_sz = self.cfg.get('image_size', [w, h])
            ref_w = float(img_sz[0]) if len(img_sz) >= 2 else float(w)
            ref_h = float(img_sz[1]) if len(img_sz) >= 2 else float(h)
            sx = float(w) / max(1.0, ref_w)
            sy = float(h) / max(1.0, ref_h)

            fx = float(un.get('fx', 155.0)) * sx
            fy = float(un.get('fy', 206.66666666666666)) * sy
            cx = float(un.get('cx', ref_w * 0.5)) * sx
            cy = float(un.get('cy', ref_h * 0.5)) * sy
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

            dc = un.get('dist_coeffs', [-0.24, 0.055, 0.0, 0.0, 0.0])
            D = np.array([float(x) for x in dc], dtype=np.float64)
            alpha = float(un.get('alpha', 0.65))
            new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), alpha, (w, h))
            self._map1, self._map2 = cv2.initUndistortRectifyMap(
                K, D, None, new_K, (w, h), cv2.CV_16SC2,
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
        if self._gain3 is not None:
            f = np.multiply(out, self._gain3, dtype=np.float32)
            np.clip(f, 0.0, 255.0, out=f)
            out = f.astype(np.uint8)
        if self._map1 is not None:
            out = cv2.remap(out, self._map1, self._map2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        return out
