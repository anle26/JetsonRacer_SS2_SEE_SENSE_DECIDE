# -*- coding: utf-8 -*-
"""Kiem thu tu dong toan bo repo Smart City (SEE - SENSE - DECIDE).

    python tests/test_smart_city.py

Python 3.6 compatible.
"""

from __future__ import print_function

import os
import shutil
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from smart_city.controller import SmartCityController  # noqa: E402
from smart_city.decide import AckermannParkingSpec  # noqa: E402
from smart_city.lane_model import LaneRoadModel  # noqa: E402
from smart_city.preprocess import SeeImagePreprocessor  # noqa: E402
from smart_city.runner import SmartCityEngine  # noqa: E402
from smart_city.see_model import SeeYoloModel  # noqa: E402
from smart_city.sense import LidarState  # noqa: E402


def _make_road_logits(left_open=False, right_open=False, fwd_open=True):
    logits = np.full((64, 128), -4.0, dtype=np.float32)
    y0 = 0 if fwd_open else 34
    logits[y0:, 40:88] = 4.0
    if left_open:
        logits[18:52, 0:55] = 4.0
    if right_open:
        logits[18:52, 73:128] = 4.0
    return logits


def test_preprocess_and_parking_spec():
    pre = SeeImagePreprocessor(os.path.join(ROOT, 'configs', 'preprocess_see.json'))
    assert pre.enabled and pre.shading_enabled and pre.undistort_enabled
    out = pre.process(np.full((240, 320, 3), 120, dtype=np.uint8))
    assert out.shape == (240, 320, 3)
    # Kiem tra shading thuc su giam kenh DO o ria goc (chong am hong IMX219)
    assert pre._inv_r is not None and float(pre._inv_r[0, 319]) < 0.85
    assert pre._inv_b is not None and float(pre._inv_b[0, 319]) < 0.98
    spec = AckermannParkingSpec()
    assert spec.min_turn_radius_m > 0.15 and spec.min_hold_stop_s >= 3.0
    print('[OK] test_preprocess_and_parking_spec')


def test_real_models():
    dummy = np.zeros((240, 320, 3), dtype=np.uint8)
    lm = LaneRoadModel(
        engine_path=os.path.join(ROOT, 'models', 'lane_road_only_fast.engine'),
        onnx_path=os.path.join(ROOT, 'models', 'lane_road_only_fast.onnx'),
    )
    try:
        logits = lm.infer(dummy)
        assert logits.shape == (64, 128)
        print('[OK] Model 1 Lane (%s | %.1fms)' % (lm.backend, lm.last_infer_ms))
    finally:
        lm.close()

    for fn in ('yolov5nu_see_416.onnx', 'yolov8n_see_416.onnx'):
        op = os.path.join(ROOT, 'models', fn)
        sm = SeeYoloModel(engine_path=op.replace('.onnx', '.engine'), onnx_path=op)
        try:
            dets = sm.detect(dummy)
            assert isinstance(dets, list)
            print('[OK] Model 2 SEE  (%s | %s | %.1fms)' % (fn, sm.backend, sm.last_infer_ms))
        finally:
            sm.close()


def test_fsm_see_sense_decide():
    ctrl = SmartCityController()
    road_str = _make_road_logits(False, False, True)
    road_tl = _make_road_logits(True, False, False)

    # 1. SEE Red -> Green light
    o = ctrl.step(road_str, [{'class_id': 7, 'class_name': 'tl_red', 'conf': 0.8, 'h': 20.0}], 0.033, 0.1)
    assert o['mode'] == 'WAIT_RED' and o['throttle'] == 0.0
    o = ctrl.step(road_str, [{'class_id': 9, 'class_name': 'tl_green', 'conf': 0.85, 'h': 20.0}], 0.033, 0.2)
    assert o['mode'] != 'WAIT_RED'

    # 2. SEE NO_ENTRY (du gan >= 26px) -> BEV checks left open -> TURN_LEFT
    ctrl.reset()
    ne = [{'class_id': 5, 'class_name': 'sign_no_entry', 'conf': 0.9, 'h': 28.0, 'cx': 220.0}]
    ctrl.step(road_tl, ne, 0.033, 1.0, ran_yolo=True)
    o = ctrl.step(road_tl, ne, 0.033, 1.1, ran_yolo=True)
    assert o['mode'] == 'TURN_LEFT' and o['steer'] < -0.2

    # 3. SENSE LiDAR emergency stop + dark corridor centering
    ctrl.reset()
    st_blk = LidarState(active=True, min_front_m=0.25, min_left_m=1.0, min_right_m=1.0)
    o = ctrl.step(road_str, [], 0.033, 1.5, lidar_state=st_blk)
    assert o['throttle'] == 0.0 and o['sense_event'] == 'LIDAR_STOP'

    st_dark = LidarState(active=True, min_front_m=2.0, min_left_m=0.25, min_right_m=0.55)
    o = ctrl.step(road_str, [], 0.033, 1.6, lidar_state=st_dark, dark_zone=True)
    assert o['sense_event'] == 'LIDAR_DARK_CORRIDOR' and o['steer'] > 0.0

    # 4. Pass-sign straight delay: sees sign_turn_right -> stays straight while visible ->
    #    after sign exits frame -> DELAY_TURN_RIGHT for right_turn_delay_s -> THEN TURN_RIGHT!
    ctrl.reset()
    ctrl.update_params({'right_turn_delay_s': 0.50, 'sign_exec_h': 26.0})
    tr = [{'class_id': 3, 'class_name': 'sign_turn_right', 'conf': 0.9, 'h': 32.0}]
    ctrl.step(road_str, tr, 0.1, 2.0, ran_yolo=True)
    o = ctrl.step(road_str, tr, 0.1, 2.1, ran_yolo=True)
    assert o['mode'] == 'ARM_TURN_RIGHT', 'Should NOT turn while sign still visible: %s' % o['mode']
    # Sign leaves frame -> enters DELAY_TURN_RIGHT (keeps driving straight!)
    o = ctrl.step(road_str, [], 0.1, 2.2, ran_yolo=True)
    assert o['mode'] == 'DELAY_TURN_RIGHT' and abs(o['steer']) < 0.4
    for k in range(3):
        o = ctrl.step(road_str, [], 0.1, 2.3 + k * 0.1, ran_yolo=True)
    assert o['mode'] == 'DELAY_TURN_RIGHT'
    # After 0.50s delay elapses -> executes TURN_RIGHT!
    o = ctrl.step(road_str, [], 0.1, 2.6, ran_yolo=True)
    assert o['mode'] == 'TURN_RIGHT' and o['steer'] > 0.5

    # 5. DECIDE conflict: sign_turn_left (passed) vs LiDAR left blocked -> CONFLICT_PAUSE
    ctrl.reset()
    ctrl.update_params({'left_turn_delay_s': 0.0})
    tl = [{'class_id': 2, 'class_name': 'sign_turn_left', 'conf': 0.9, 'h': 42.0}]
    blk_l = LidarState(active=True, min_front_m=2.0, min_left_m=0.30, min_right_m=2.0)
    ctrl.step(road_tl, tl, 0.05, 3.0, ran_yolo=True, lidar_state=blk_l)
    ctrl.step(road_tl, tl, 0.05, 3.05, ran_yolo=True, lidar_state=blk_l)
    o = ctrl.step(road_tl, [], 0.06, 3.11, ran_yolo=True, lidar_state=blk_l)
    assert o['mode'] == 'CONFLICT_PAUSE' and o['throttle'] == 0.0

    # 6. SEE STOP sign -> STOP_HOLD
    ctrl.reset()
    sd = [{'class_id': 0, 'class_name': 'sign_stop', 'conf': 0.9, 'h': 36.0}]
    ctrl.step(road_str, sd, 0.033, 4.0, ran_yolo=True)
    o = ctrl.step(road_str, sd, 0.033, 4.1, ran_yolo=True)
    assert o['mode'] == 'STOP_HOLD' and o['throttle'] == 0.0

    # 7. Loc bien BEN PHAI + uu tien bien gan (tranh NO_ENTRY nho o xa) + tra thang sau cua
    ctrl.reset()
    ctrl.update_params({'sign_min_x_frac': 0.50, 'left_turn_delay_s': 0.30, 'turn_duration_s': 0.60, 'turn_min_s': 0.45})
    # Bien o ben TRAI (cx=80 < 160) PHAI bi bo qua!
    left_side = [{'class_id': 2, 'class_name': 'sign_turn_left', 'conf': 0.95, 'h': 45.0, 'cx': 80.0}]
    ctrl.step(road_str, left_side, 0.1, 5.0, ran_yolo=True)
    o = ctrl.step(road_str, left_side, 0.1, 5.1, ran_yolo=True)
    assert o['mode'] == 'LANE_FOLLOW' and o['latched_sign'] is None, 'Left-side sign must be ignored!'

    # Bien sign_turn_left GAN ben PHAI (cx=275, h=48) + NO_ENTRY NHO o xa (cx=205, h=20)
    # -> PHAI chon sign_turn_left, di qua -> DELAY_TURN_LEFT -> TURN_LEFT -> tra thang!
    mixed = [
        {'class_id': 5, 'class_name': 'sign_no_entry', 'conf': 0.65, 'h': 20.0, 'cx': 205.0},
        {'class_id': 2, 'class_name': 'sign_turn_left', 'conf': 0.88, 'h': 48.0, 'cx': 275.0},
    ]
    ctrl.step(road_str, mixed, 0.1, 5.2, ran_yolo=True)
    o = ctrl.step(road_str, mixed, 0.1, 5.3, ran_yolo=True)
    assert o['mode'] == 'ARM_TURN_LEFT' and o['latched_sign'] == 'sign_turn_left'
    # Di qua bien -> DELAY_TURN_LEFT
    o = ctrl.step(road_str, [], 0.1, 5.4, ran_yolo=True)
    assert o['mode'] == 'DELAY_TURN_LEFT'
    # Het delay 0.30s -> TURN_LEFT
    for k in range(3):
        o = ctrl.step(road_str, [], 0.1, 5.5 + k * 0.1, ran_yolo=True)
    assert o['mode'] == 'TURN_LEFT' and o['steer'] < -0.5
    # Het thoi gian cua 0.60s -> thoat cua, bat post_turn_align_rem_s > 0
    for k in range(7):
        o = ctrl.step(road_str, [], 0.1, 5.8 + k * 0.1, ran_yolo=True)
    assert o['mode'] == 'LANE_FOLLOW' and ctrl.post_turn_align_rem_s > 0.0
    print('[OK] test_fsm_see_sense_decide')


def test_engine_synthetic_and_log():
    tmp = tempfile.mkdtemp(prefix='sc_repo_test_')
    try:
        eng = SmartCityEngine(
            config_path=os.path.join(ROOT, 'configs', 'hardware.yaml'),
            overrides=[os.path.join(ROOT, 'configs', 'smart_city_see.yaml')],
            source_kind='synthetic',
            driver_kind='dryrun',
            sync_see=True,
            log_dir=tmp,
            n_frames=6,
        )
        eng.open_camera()
        eng.arm()
        log_path = eng.logger.path
        for _ in range(5):
            info = eng.step_once()
            assert info is not None
        vis = eng.render_preview_bgr()
        assert vis is not None and vis.shape[1] == 640
        eng.close()
        assert os.path.isfile(log_path) and os.path.getsize(log_path) > 100
        print('[OK] test_engine_synthetic_and_log (%s)' % os.path.basename(log_path))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    test_preprocess_and_parking_spec()
    test_real_models()
    test_fsm_see_sense_decide()
    test_engine_synthetic_and_log()
    print('ALL SMART CITY TESTS PASSED!')
    return 0


if __name__ == '__main__':
    sys.exit(main())
