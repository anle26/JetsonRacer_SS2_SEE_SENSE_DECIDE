# -*- coding: utf-8 -*-
"""Build & kiem tra TensorRT FP16 engine cho Smart City tren Jetson Nano (JetPack 4.5.1).

Chay tren Jetson Nano sau khi `git pull`:
    python3 tools/setup_jetson_models.py                  # Tu giai nen tu models/trt_engines_jp451.zip (neu co) hoac build moi
    python3 tools/setup_jetson_models.py --pack-zip       # Dong goi cac file .engine da build vao models/trt_engines_jp451.zip de push Git
    python3 tools/setup_jetson_models.py --model see_v8   # Build them model du phong YOLOv8n SEE
    python3 tools/setup_jetson_models.py --force          # Ep build lai tat ca (bo qua zip)

Python 3.6 compatible.
"""

from __future__ import print_function

import argparse
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from smart_city.lane_model import LaneRoadModel  # noqa: E402
from smart_city.see_model import SeeYoloModel  # noqa: E402
from smart_city.trt_runtime import (  # noqa: E402
    _CudaDriverRuntime,
    _CudartRuntime,
    auto_build_trt_engine,
    default_prebuilt_engine_zip,
    extract_prebuilt_trt_engine,
    find_trtexec,
    pack_prebuilt_trt_engines,
)

MODELS = {
    'lane': {
        'kind': 'lane',
        'label': 'Model 1 — LaneRoadOnly-Fast (bam mat duong BEV, ~9ms Nano)',
        'onnx': 'models/lane_road_only_fast.onnx',
        'engine': 'models/lane_road_only_fast.engine',
    },
    'see_v5': {
        'kind': 'see',
        'label': 'Model 2 (MAC DINH) — YOLOv5nu SEE 416 (10 lop bien bao & den, opset=11)',
        'onnx': 'models/yolov5nu_see_416.onnx',
        'engine': 'models/yolov5nu_see_416.engine',
    },
    'see_v8': {
        'kind': 'see',
        'label': 'Model 2 (DU PHONG) — YOLOv8n SEE 416 (10 lop bien bao & den, opset=11)',
        'onnx': 'models/yolov8n_see_416.onnx',
        'engine': 'models/yolov8n_see_416.engine',
    },
}


def check_env():
    print('=== BUOC 1: KIEM TRA MOI TRUONG JETSON NANO ===')
    print('Python :', sys.version.split()[0])
    ok = True
    has_pycuda = False
    for mod, req in (('cv2', True), ('numpy', True), ('tensorrt', True), ('pycuda.driver', False)):
        try:
            __import__(mod)
            print('  [ OK ] %s' % mod)
            if mod == 'pycuda.driver':
                has_pycuda = True
        except ImportError as exc:
            print('  [%s] %s (%s)' % ('THIEU' if req else 'FALLBACK', mod, exc))
            if req:
                ok = False
    if not has_pycuda:
        try:
            _CudaDriverRuntime()
            print('  [ OK ] libcuda.so (Driver API ctypes -> KHONG can cai pycuda!)')
        except Exception:
            try:
                _CudartRuntime()
                print('  [ OK ] libcudart.so (du phong)')
            except Exception as exc:
                print('  [THIEU] Khong nap duoc CUDA runtime: %s' % exc)
                ok = False
    return ok


def verify_model(info):
    dummy = np.zeros((240, 320, 3), dtype=np.uint8)
    onnx_p = os.path.join(ROOT, info['onnx'])
    eng_p = os.path.join(ROOT, info['engine'])
    if info['kind'] == 'lane':
        m = LaneRoadModel(engine_path=eng_p, onnx_path=onnx_p, backend='trt')
        try:
            m.infer(dummy)
            ts = []
            for _ in range(30):
                m.infer(dummy)
                ts.append(m.last_infer_ms)
            p50 = float(np.percentile(np.array(ts), 50))
            print('  [ OK ] Lane TRT (%s) | p50=%.2fms (~%.0f FPS)' % (info['engine'], p50, 1000.0 / max(p50, 1e-6)))
        finally:
            m.close()
    else:
        m = SeeYoloModel(engine_path=eng_p, onnx_path=onnx_p, backend='trt')
        try:
            m.detect(dummy)
            ts = []
            for _ in range(20):
                m.detect(dummy)
                ts.append(m.last_infer_ms)
            p50 = float(np.percentile(np.array(ts), 50))
            print('  [ OK ] SEE TRT  (%s) | p50=%.1fms (~%.1f FPS)' % (info['engine'], p50, 1000.0 / max(p50, 1e-6)))
        finally:
            m.close()


def main():
    ap = argparse.ArgumentParser(description='Setup TensorRT FP16 cho Smart City tren Jetson Nano')
    ap.add_argument('--model', choices=['all', 'lane', 'see_v5', 'see_v8'], default='all',
                    help='all = lane + see_v5 (mac dinh)')
    ap.add_argument('--workspace', type=int, default=256)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--check-only', action='store_true')
    ap.add_argument('--pack-zip', action='store_true',
                    help='Dong goi cac file .engine hien co vao models/trt_engines_jp451.zip de dua len Git')
    ap.add_argument('--zip-path', default=os.path.join('models', default_prebuilt_engine_zip()),
                    help='Duong dan file zip prebuilt (mac dinh tu chon: jp46 cho TRT 8.x, jp451 cho TRT 7.x)')
    args = ap.parse_args()

    zip_abs = args.zip_path if os.path.isabs(args.zip_path) else os.path.join(ROOT, args.zip_path)
    if args.pack_zip:
        keys = ['lane', 'see_v5', 'see_v8'] if args.model == 'all' else [args.model]
        eng_list = []
        onnx_map = {}
        for k in keys:
            info = MODELS[k]
            ep = os.path.join(ROOT, info['engine'])
            op = os.path.join(ROOT, info['onnx'])
            if os.path.isfile(ep) and os.path.getsize(ep) > 0:
                eng_list.append(ep)
                onnx_map[ep] = op
            else:
                print('  [BO QUA] Chua co %s' % info['engine'])
        if not eng_list:
            print('[LOI] Chua co file .engine nao trong models/. Hay build xong truoc khi --pack-zip!')
            return 1
        packed, nbytes = pack_prebuilt_trt_engines(eng_list, zip_abs, onnx_map=onnx_map)
        print('[ OK ] Da dong goi %d engine (%s) -> %s (%.2f MB)' % (
            len(packed), ', '.join(packed), args.zip_path, nbytes / (1024.0 * 1024.0)))
        print('De dua len Git dung chung cho moi xe cung ban JetPack:')
        print('  git add %s && git commit -m "Add prebuilt TensorRT engines zip (%s)" && git push origin main'
              % (args.zip_path, os.path.basename(args.zip_path)))
        return 0

    env_ok = check_env()
    trtexec = find_trtexec()
    print('\n=== BUOC 2: KIEM TRA TRTEXEC & ONNX ===')
    print('trtexec:', trtexec or 'KHONG TIM THAY')

    selected = ['lane', 'see_v5'] if args.model == 'all' else [args.model]
    for k in selected:
        info = MODELS[k]
        op = os.path.join(ROOT, info['onnx'])
        ex = os.path.isfile(op)
        mb = (os.path.getsize(op) / (1024.0 * 1024.0)) if ex else 0.0
        print('  [%s] %s (%.2f MB)' % (' OK ' if ex else 'THIEU', info['onnx'], mb))

    if args.check_only:
        return 0 if (env_ok and trtexec) else 1
    if not trtexec:
        print('\n[DUNG] Khong thay trtexec. Hay chay script nay TREN JETSON NANO.')
        return 2

    all_ok = True
    print('\n=== BUOC 3: BUILD & KIEM TRA TENSORRT FP16 ===')
    for k in selected:
        info = MODELS[k]
        print('\n--- %s ---' % info['label'])
        op = os.path.join(ROOT, info['onnx'])
        ep = os.path.join(ROOT, info['engine'])
        if args.force or not (os.path.isfile(ep) and os.path.getsize(ep) > 0):
            extracted = (not args.force) and extract_prebuilt_trt_engine(ep, onnx_path=op, archive_path=zip_abs)
            if not extracted:
                if not auto_build_trt_engine(op, ep, workspace_mb=args.workspace):
                    all_ok = False
                    continue
        else:
            print('  [BO QUA] %s da co san (dung --force de build lai).' % info['engine'])
        if env_ok:
            try:
                verify_model(info)
            except Exception as exc:
                print('  [LOI] Verify that bai: %s' % exc)
                all_ok = False

    print('\n=== HOAN TAT ===')
    if all_ok:
        print('San sang test Smart City tren sa ban:')
        print('  1. Test camera + 2 model KHONG QUAY BANH:')
        print('       python3 tools/run_smart_city.py --driver dryrun --source csi')
        print('  2. Mo giao dien JupyterLab (smart_city.ipynb):')
        print('       jupyter lab --ip=0.0.0.0 --no-browser')
        return 0
    return 1


if __name__ == '__main__':
    sys.exit(main())
