# -*- coding: utf-8 -*-
"""Chay Smart City (SEE - SENSE - DECIDE) bang CLI tren Jetson Nano hoac PC.

Vi du tren Jetson Nano:
  1. Test camera + 2 model TensorRT KHONG QUAY BANH:
       python3 tools/run_smart_city.py --driver dryrun --source csi --max-seconds 60
  2. Chay that tren sa ban + ghi log CSV (Muc 8.6e) & video:
       python3 tools/run_smart_city.py --driver nvidia --source csi --record
  3. Dung model du phong YOLOv8n:
       python3 tools/run_smart_city.py --driver nvidia --source csi --see-model yolov8n

Python 3.6 compatible.
"""

from __future__ import print_function

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from smart_city.runner import SmartCityEngine  # noqa: E402
from smart_city.see_model import SeeYoloModel  # noqa: E402
from smart_city.trt_runtime import SHARED_TRT_GPU_LOCK  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description='JetRacer Smart City Dual-Model CLI')
    ap.add_argument('--driver', choices=['dryrun', 'nvidia', 'ros'], default='dryrun',
                    help='dryrun = khong quay banh | nvidia = chay xe that')
    ap.add_argument('--source', choices=['csi', 'video', 'synthetic'], default='csi')
    ap.add_argument('--video', default=None)
    ap.add_argument('--frames', type=int, default=200)
    ap.add_argument('--config', default='configs/hardware.yaml')
    ap.add_argument('--override', action='append', default=[])
    ap.add_argument('--see-model', choices=['yolov5nu', 'yolov8n'], default='yolov5nu')
    ap.add_argument('--sync-see', action='store_true')
    ap.add_argument('--max-seconds', type=float, default=240.0)
    ap.add_argument('--log-dir', default='logs')
    ap.add_argument('--record', action='store_true')
    args = ap.parse_args()

    overrides = ['configs/smart_city_see.yaml'] + list(args.override)
    eng = SmartCityEngine(
        config_path=args.config,
        overrides=overrides,
        source_kind=args.source,
        video_path=args.video,
        driver_kind=args.driver,
        sync_see=args.sync_see,
        log_dir=args.log_dir,
        record=args.record,
        n_frames=args.frames,
    )
    if args.see_model == 'yolov8n':
        eng.see_model.close()
        eng.see_model = SeeYoloModel(
            engine_path='models/yolov8n_see_416.engine',
            onnx_path='models/yolov8n_see_416.onnx',
            input_size=416,
            backend=eng.cfg.get('smart_city.see_backend', 'auto'),
            conf_default=eng.yolo_conf,
            gpu_lock=SHARED_TRT_GPU_LOCK,
        )

    print('=================================================================')
    print(' JetRacer Smart City (SEE - SENSE - DECIDE)')
    print(' Driver : %s | Source: %s' % (args.driver, args.source))
    print(' Model 1: Lane (%s) | Model 2: %s (%s)' % (
        eng.lane_model.backend, args.see_model, eng.see_model.backend))
    print(' Log dir: %s | Record video: %s' % (args.log_dir, args.record))
    print(' Nhan Ctrl+C bat cu luc nao de dung xe an toan.')
    print('=================================================================')
    max_frames = args.frames if args.source == 'synthetic' else None
    eng.run_cli(max_seconds=args.max_seconds, max_frames=max_frames, auto_arm=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
