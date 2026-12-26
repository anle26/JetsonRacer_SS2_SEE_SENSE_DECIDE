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

from smart_city.config import load_config  # noqa: E402
from smart_city.controller import SmartCityController  # noqa: E402
from smart_city.decide import AckermannParkingSpec  # noqa: E402
from smart_city.lane_model import LaneRoadModel, SmartCityRoadGuard  # noqa: E402
from smart_city.preprocess import SeeImagePreprocessor  # noqa: E402
from smart_city.runner import SmartCityEngine  # noqa: E402
from smart_city.see_model import DirectionalArrowVerifier, SeeYoloModel  # noqa: E402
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
        assert not lm.road_guard.enabled, 'road_guard must be OFF by default for official black-road mat'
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

    # 4. Pass-sign straight delay: NEVER turns early even when sign is huge (h=65px) or flickers 1 frame!
    #    Only enters DELAY_TURN_RIGHT after sign is truly gone (>= 0.22s), runs FULL right_turn_delay_s,
    #    and runs FULL turn_duration_s (>90 deg, never cut short by aligned_ahead!).
    ctrl.reset()
    ctrl.update_params({'right_turn_delay_s': 0.50, 'right_swing_out_s': 0.0, 'alley_align_frac': 1.0, 'sign_exec_h': 26.0, 'turn_duration_s': 0.60})
    tr_big = [{'class_id': 3, 'class_name': 'sign_turn_right', 'conf': 0.9, 'h': 65.0, 'cx': 275.0}]
    ctrl.step(road_str, tr_big, 0.1, 2.0, ran_yolo=True)
    o = ctrl.step(road_str, tr_big, 0.1, 2.1, ran_yolo=True)
    assert o['mode'] == 'ARM_TURN_RIGHT', 'Huge visible sign (h=65px) must NOT turn early: %s' % o['mode']
    # 1-frame flicker (0.10s < 0.22s) then sign still visible -> MUST stay ARM_TURN_RIGHT!
    o = ctrl.step(road_str, [], 0.1, 2.2, ran_yolo=True)
    assert o['mode'] == 'ARM_TURN_RIGHT', 'Brief 0.1s flicker must NOT trigger delay early: %s' % o['mode']
    o = ctrl.step(road_str, tr_big, 0.1, 2.3, ran_yolo=True)
    assert o['mode'] == 'ARM_TURN_RIGHT'
    # Sign truly exits frame (>= 0.22s missing) -> enters DELAY_TURN_RIGHT (delay_elapsed_s starts at 0.12s)
    ctrl.step(road_str, [], 0.12, 2.42, ran_yolo=True)
    o = ctrl.step(road_str, [], 0.12, 2.54, ran_yolo=True)
    assert o['mode'] == 'DELAY_TURN_RIGHT' and abs(o['steer']) < 0.4
    # If sign reappears while in DELAY_TURN_RIGHT -> holds timer at 0.0 (car hasn't passed sign yet!)
    o = ctrl.step(road_str, tr_big, 0.1, 2.64, ran_yolo=True)
    assert o['mode'] == 'DELAY_TURN_RIGHT' and ctrl.delay_elapsed_s == 0.0
    # Now sign gone -> must stay in DELAY_TURN_RIGHT for FULL 0.50s (4 x 0.1s = 0.4s < 0.5s)
    for k in range(4):
        o = ctrl.step(road_str, [], 0.1, 2.74 + k * 0.1, ran_yolo=True)
        assert o['mode'] == 'DELAY_TURN_RIGHT', 'Delay aborted early at step %d: %s' % (k, o['mode'])
    # Next 0.12s -> 0.52s >= 0.50s -> executes TURN_RIGHT for FULL turn_duration_s (0.60s)!
    o = ctrl.step(road_str, [], 0.12, 3.16, ran_yolo=True)
    assert o['mode'] == 'TURN_RIGHT' and o['steer'] > 0.5
    for k in range(4):
        o = ctrl.step(road_str, [], 0.1, 3.26 + k * 0.1, ran_yolo=True)
        assert o['mode'] == 'TURN_RIGHT', 'Turn must NOT cut short before full duration: %s' % o['mode']

    # 5. DECIDE conflict: sign_turn_left (truly passed) vs LiDAR left blocked -> CONFLICT_PAUSE
    ctrl.reset()
    ctrl.update_params({'left_turn_delay_s': 0.0})
    tl = [{'class_id': 2, 'class_name': 'sign_turn_left', 'conf': 0.9, 'h': 42.0, 'cx': 270.0}]
    blk_l = LidarState(active=True, min_front_m=2.0, min_left_m=0.30, min_right_m=2.0)
    ctrl.step(road_tl, tl, 0.05, 4.0, ran_yolo=True, lidar_state=blk_l)
    ctrl.step(road_tl, tl, 0.05, 4.05, ran_yolo=True, lidar_state=blk_l)
    ctrl.step(road_tl, [], 0.12, 4.17, ran_yolo=True, lidar_state=blk_l)
    o = ctrl.step(road_tl, [], 0.12, 4.29, ran_yolo=True, lidar_state=blk_l)
    assert o['mode'] == 'CONFLICT_PAUSE' and o['throttle'] == 0.0

    # 6. SEE STOP sign -> STOP_HOLD
    ctrl.reset()
    sd = [{'class_id': 0, 'class_name': 'sign_stop', 'conf': 0.9, 'h': 36.0}]
    ctrl.step(road_str, sd, 0.033, 5.0, ran_yolo=True)
    o = ctrl.step(road_str, sd, 0.033, 5.1, ran_yolo=True)
    assert o['mode'] == 'STOP_HOLD' and o['throttle'] == 0.0

    # 7. Loc bien BEN PHAI + uu tien bien gan (tranh NO_ENTRY nho o xa) + tra thang sau cua >90 deg
    ctrl.reset()
    ctrl.update_params({'sign_min_x_frac': 0.50, 'left_turn_delay_s': 0.30, 'turn_duration_s': 0.60, 'alley_align_frac': 1.0, 'post_turn_reverse_s': 0.0})
    # Bien o ben TRAI (cx=80 < 160) PHAI bi bo qua!
    left_side = [{'class_id': 2, 'class_name': 'sign_turn_left', 'conf': 0.95, 'h': 45.0, 'cx': 80.0}]
    ctrl.step(road_str, left_side, 0.1, 6.0, ran_yolo=True)
    o = ctrl.step(road_str, left_side, 0.1, 6.1, ran_yolo=True)
    assert o['mode'] == 'LANE_FOLLOW' and o['latched_sign'] is None, 'Left-side sign must be ignored!'

    # Bien sign_turn_left GAN ben PHAI (cx=275, h=48) + NO_ENTRY NHO o xa (cx=205, h=20)
    # -> PHAI chon sign_turn_left, di qua han (>=0.22s) -> DELAY_TURN_LEFT -> TURN_LEFT du 0.6s -> tra thang!
    mixed = [
        {'class_id': 5, 'class_name': 'sign_no_entry', 'conf': 0.65, 'h': 20.0, 'cx': 205.0},
        {'class_id': 2, 'class_name': 'sign_turn_left', 'conf': 0.88, 'h': 48.0, 'cx': 275.0},
    ]
    ctrl.step(road_str, mixed, 0.1, 6.2, ran_yolo=True)
    o = ctrl.step(road_str, mixed, 0.1, 6.3, ran_yolo=True)
    assert o['mode'] == 'ARM_TURN_LEFT' and o['latched_sign'] == 'sign_turn_left'
    # Di qua han bien (>= 0.22s mat khoi khung hinh) -> DELAY_TURN_LEFT
    ctrl.step(road_str, [], 0.12, 6.42, ran_yolo=True)
    o = ctrl.step(road_str, [], 0.12, 6.54, ran_yolo=True)
    assert o['mode'] == 'DELAY_TURN_LEFT'
    # Het delay 0.30s -> TURN_LEFT
    for k in range(3):
        o = ctrl.step(road_str, [], 0.11, 6.65 + k * 0.11, ran_yolo=True)
    assert o['mode'] == 'TURN_LEFT' and o['steer'] < -0.5
    # Het DU thoi gian cua 0.60s -> thoat cua, bat post_turn_align_rem_s > 0
    for k in range(7):
        o = ctrl.step(road_str, [], 0.1, 7.0 + k * 0.1, ran_yolo=True)
    assert o['mode'] == 'LANE_FOLLOW' and ctrl.post_turn_align_rem_s > 0.0

    # 8. BEV Auto-Corner: Goc chu L (phia truoc cut, CHI ben PHAI mo, KHONG co bien bao) -> tu dong TURN_RIGHT!
    ctrl.reset()
    road_l_right = np.full((64, 128), -4.0, dtype=np.float32)
    road_l_right[20:, 40:88] = 4.0
    road_l_right[20:46, 70:128] = 4.0
    for k in range(3):
        o = ctrl.step(road_l_right, [], 0.1, 8.0 + k * 0.1, ran_yolo=True)
    assert o['mode'] == 'TURN_RIGHT' and o['steer'] > 0.5 and ctrl.last_turn_source == 'bev_auto_corner'

    # 9. BEV Auto-Corner: Nga 3 chu T bi khuat bien (ca 2 ben mo, ben TRAI rong hon) -> uu tien nhanh RONG hon (TURN_LEFT)!
    ctrl.reset()
    road_t_wide_l = np.full((64, 128), -4.0, dtype=np.float32)
    road_t_wide_l[22:, 40:88] = 4.0
    road_t_wide_l[18:48, 0:60] = 4.0   # Nhanh trai rong hon
    road_t_wide_l[24:40, 74:128] = 4.0 # Nhanh phai hep hon
    for k in range(4):
        o = ctrl.step(road_t_wide_l, [], 0.1, 9.0 + k * 0.1, ran_yolo=True)
    assert o['mode'] == 'TURN_LEFT' and o['steer'] < -0.5 and ctrl.last_turn_source == 'bev_auto_corner'

    # 10. Nga 4 co duong di thang mo (fwd_open=True, KHONG co bien bao) -> PHAI di thang, KHONG tu cua nham!
    ctrl.reset()
    road_4way = _make_road_logits(True, True, True)
    for k in range(5):
        o = ctrl.step(road_4way, [], 0.1, 10.0 + k * 0.1, ran_yolo=True)
    assert o['mode'] == 'LANE_FOLLOW', '4-way with open forward must NOT auto-turn: %s' % o['mode']

    # 11. Mo cua re phai (SWING_OUT_RIGHT) + khoa an toan mep trai BEV!
    # 11a. Duong ben trai rong -> mo cua sang trai (steer < -0.25) trong right_swing_out_s roi chuyen TURN_RIGHT!
    ctrl.reset()
    ctrl.update_params({'right_turn_delay_s': 0.20, 'right_swing_out_s': 0.30, 'sign_exec_h': 26.0})
    road_wide_l = np.full((64, 128), -4.0, dtype=np.float32)
    road_wide_l[:, 14:108] = 4.0
    tr_s = [{'class_id': 3, 'class_name': 'sign_turn_right', 'conf': 0.9, 'h': 38.0, 'cx': 275.0}]
    ctrl.step(road_wide_l, tr_s, 0.1, 11.0, ran_yolo=True)
    ctrl.step(road_wide_l, tr_s, 0.1, 11.1, ran_yolo=True)
    # Qua bien (>= 0.22s) -> DELAY_TURN_RIGHT
    ctrl.step(road_wide_l, [], 0.12, 11.22, ran_yolo=True)
    o = ctrl.step(road_wide_l, [], 0.12, 11.34, ran_yolo=True)
    assert o['mode'] == 'DELAY_TURN_RIGHT'
    # Het delay 0.20s -> vao SWING_OUT_RIGHT (danh trai nhe steer < -0.25!)
    o = ctrl.step(road_wide_l, [], 0.10, 11.44, ran_yolo=True)
    assert o['mode'] == 'SWING_OUT_RIGHT' and o['steer'] < -0.25
    # Het 0.30s mo cua -> chuyen ngay sang TURN_RIGHT (steer > 0.5!)
    ctrl.step(road_wide_l, [], 0.10, 11.54, ran_yolo=True)
    o = ctrl.step(road_wide_l, [], 0.12, 11.66, ran_yolo=True)
    assert o['mode'] == 'TURN_RIGHT' and o['steer'] > 0.5

    # 11b. Mep trai SAT vien ngoai (d_l = 14px < 36px) -> BEV khoa an toan phai bo qua SWING_OUT_RIGHT & re PHAI ngay!
    ctrl.reset()
    ctrl.update_params({'right_turn_delay_s': 0.0, 'right_swing_out_s': 0.35, 'sign_exec_h': 26.0})
    road_tight_l = np.full((64, 128), -4.0, dtype=np.float32)
    road_tight_l[:, 54:110] = 4.0
    ctrl.step(road_tight_l, tr_s, 0.1, 12.0, ran_yolo=True)
    ctrl.step(road_tight_l, tr_s, 0.1, 12.1, ran_yolo=True)
    ctrl.step(road_tight_l, [], 0.12, 12.22, ran_yolo=True)
    o = ctrl.step(road_tight_l, [], 0.12, 12.34, ran_yolo=True)
    assert o['mode'] == 'TURN_RIGHT' and o['steer'] > 0.5, 'BEV guard must skip swing-out near left border: %s' % o['mode']

    # 12. Both turns complete the reverse sequence, even with the next sign latched.
    for direction, previous_sign, next_sign in ((-1, tl, tr_s), (1, tr_s, tl)):
        ctrl.reset()
        ctrl.update_params({'turn_duration_s': 0.40, 'alley_align_frac': 1.0,
                            'post_turn_reverse_s': 0.40, 'post_turn_scan_s': 0.20})
        ctrl._start_turn(direction, previous_sign[0]['class_name'], 13.0, ctrl.debug_open, None)
        ctrl.step(road_str, [], 0.10, 13.1)
        ctrl.step(road_str, [], 0.10, 13.2)
        ctrl.step(road_str, next_sign if direction < 0 else [], 0.10, 13.3)
        o = ctrl.step(road_str, next_sign if direction < 0 else [], 0.10, 13.4)
        assert o['mode'] == 'POST_TURN_REVERSE' and o['throttle'] == -0.18
        if direction < 0:
            assert o['latched_sign'] == next_sign[0]['class_name'], 'Next sign should already be latched'

        commands = []
        for i in range(10):
            o = ctrl.step(road_str, next_sign, 0.10, 13.5 + i * 0.1)
            assert o['mode'] == 'POST_TURN_REVERSE' and o['steer'] == 0.0
            commands.append(o['throttle'])
        reverse = -ctrl.params['v_reverse']
        assert commands[0] == -0.18 and commands[1] == 0.0
        assert commands.count(reverse) >= 4
        assert commands[commands.index(reverse) + commands.count(reverse)] == 0.0
        assert o['latched_sign'] == next_sign[0]['class_name']
        for i in range(3):
            o = ctrl.step(road_str, next_sign, 0.10, 14.6 + i * 0.1)
            if o['mode'] != 'POST_TURN_REVERSE':
                break
        assert o['mode'] != 'POST_TURN_REVERSE' and o['throttle'] > 0.0

    # 13. Bam vach VANG giua duong (YELLOW_FOLLOW) + Mat line vang chot mieng hem + Bat truc hem som!
    import cv2  # noqa: E402
    ctrl.reset()
    ctrl.update_params({'left_turn_delay_s': 1.50, 'alley_offset_s': 0.15, 'turn_duration_s': 1.0, 'turn_min_s': 0.60, 'alley_align_frac': 0.60})
    road_wide = np.full((64, 128), 4.0, dtype=np.float32)
    # 13a. Tao anh duong den voi vach vang dut lech sang PHAI (x=195) -> xe PHAI bam YELLOW_FOLLOW va danh lai PHAI (>0)!
    img_yel_r = np.full((240, 320, 3), (18, 18, 18), dtype=np.uint8)
    for yk in range(95, 232, 26):
        cv2.rectangle(img_yel_r, (190, yk), (202, yk + 16), (20, 225, 235), -1)
    o = ctrl.step(road_wide, [], 0.10, 15.0, ran_yolo=True, frame_bgr=img_yel_r)
    assert o['mode'] == 'YELLOW_FOLLOW' and o['steer'] > 0.08, 'Must follow yellow centerline right: %s' % o

    # 13b. Khoa bien sign_turn_left khi dang bam line vang -> qua bien -> vao DELAY_TURN_LEFT (1.50s) ->
    #      line vang BIEN MAT tai mieng hem + BEV mo nhanh TRAI -> tu dong chot mieng hem & TURN_LEFT sau ~0.15s!
    tl_a = [{'class_id': 2, 'class_name': 'sign_turn_left', 'conf': 0.9, 'h': 38.0, 'cx': 270.0}]
    ctrl.step(road_wide, tl_a, 0.10, 15.1, ran_yolo=True, frame_bgr=img_yel_r)
    ctrl.step(road_wide, tl_a, 0.10, 15.2, ran_yolo=True, frame_bgr=img_yel_r)
    ctrl.step(road_wide, [], 0.12, 15.32, ran_yolo=True, frame_bgr=img_yel_r)
    o = ctrl.step(road_wide, [], 0.12, 15.44, ran_yolo=True, frame_bgr=img_yel_r)
    assert o['mode'] == 'DELAY_TURN_LEFT'
    # Den mieng hem: vach vang bien mat (nen den tron) + BEV mo ben TRAI!
    img_no_yel = np.full((240, 320, 3), (18, 18, 18), dtype=np.uint8)
    road_alley_l = _make_road_logits(True, False, True)
    for k in range(5):
        o = ctrl.step(road_alley_l, [], 0.10, 15.54 + k * 0.10, ran_yolo=True, frame_bgr=img_no_yel)
    assert o['mode'] == 'TURN_LEFT', 'Yellow-line break + left opening must trigger TURN_LEFT early (not wait 1.5s): %s' % o['mode']

    # 13c. Trong luc dang TURN_LEFT (>= 60% cua 1.0s = 0.6s), BEV thay hem thang giua -> thoat som bam giua hem!
    for k in range(8):
        o = ctrl.step(road_str, [], 0.10, 16.1 + k * 0.10, ran_yolo=True, frame_bgr=img_no_yel)
    assert o['mode'] == 'POST_TURN_REVERSE'
    assert ctrl.turn_elapsed_s < 1.0

    # 14. Tach bien bang LINE TRANG lien net (Polar Raycast) cat sach 2 dao xanh soc den ma GIU NGUYEN crosswalk!
    ctrl.reset()
    alley = np.full((240, 320, 3), (20, 20, 20), dtype=np.uint8)
    pts_l = np.array([[0, 240], [70, 240], [125, 82], [0, 82]], np.int32)
    pts_r = np.array([[320, 240], [250, 240], [195, 82], [320, 82]], np.int32)
    cv2.fillPoly(alley, [pts_l], (22, 65, 22))
    cv2.fillPoly(alley, [pts_r], (22, 65, 22))
    cv2.line(alley, (70, 240), (125, 82), (225, 225, 225), 4)
    cv2.line(alley, (250, 240), (195, 82), (225, 225, 225), 4)
    for xk in range(122, 198, 13):
        cv2.rectangle(alley, (xk, 140), (xk + 6, 158), (225, 225, 225), -1)
    # Gia lap model road to tran 100% ca 2 dao xanh 2 ben!
    o = ctrl.step(road_wide, [], 0.10, 17.0, ran_yolo=True, frame_bgr=alley)
    op = o['openings']
    assert op['left'] < 0.15 and op['right'] < 0.15, 'Islands behind white borders must be cut: %s' % op
    assert op['fwd'] >= 0.65 and op['fwd_depth'] >= 220.0, 'Crosswalk in alley must stay open: %s' % op

    # 15. Chot diem re trong hem nho dua vao GOC NGANG TRANG (white_corner_trigger_y):
    #     Khoa sign_turn_right -> qua bien (delay=1.50s) -> vach ngang goc trang tien sat banh truoc (y>=172)
    #     -> tu dong chot diem re sau ~0.15s (KHONG can doi het 1.50s)!
    ctrl.reset()
    ctrl.update_params({'right_turn_delay_s': 1.50, 'right_swing_out_s': 0.0, 'alley_offset_s': 0.15, 'white_corner_trigger_y': 170.0})
    # Tao anh hem co vach ngang trang gan banh truoc ben PHAI (y_img=185 -> BEV y ~ 195 >= 170!)
    alley_corner = np.full((240, 320, 3), (20, 20, 20), dtype=np.uint8)
    cv2.line(alley_corner, (75, 240), (120, 95), (230, 230, 230), 4)
    cv2.line(alley_corner, (235, 240), (218, 178), (230, 230, 230), 4)
    cv2.line(alley_corner, (218, 178), (318, 178), (230, 230, 230), 5)  # goc ngang trang ben PHAI!
    tr_c = [{'class_id': 3, 'class_name': 'sign_turn_right', 'conf': 0.9, 'h': 38.0, 'cx': 270.0}]
    ctrl.step(road_wide, tr_c, 0.10, 18.0, ran_yolo=True, frame_bgr=alley)
    ctrl.step(road_wide, tr_c, 0.10, 18.1, ran_yolo=True, frame_bgr=alley)
    ctrl.step(road_wide, [], 0.12, 18.22, ran_yolo=True, frame_bgr=alley)
    o = ctrl.step(road_wide, [], 0.12, 18.34, ran_yolo=True, frame_bgr=alley)
    assert o['mode'] == 'DELAY_TURN_RIGHT'
    # Goc ngang trang ben PHAI xuat hien sat banh truoc -> phai chot & TURN_RIGHT ngay trong <=0.30s!
    for k in range(3):
        o = ctrl.step(road_wide, [], 0.10, 18.44 + k * 0.10, ran_yolo=True, frame_bgr=alley_corner)
    assert ctrl.corner_r_y is not None and ctrl.corner_r_y >= 170.0
    assert o['mode'] == 'TURN_RIGHT', 'White horizontal corner line must lock turn point: %s' % o['mode']

    # 16. Chot diem re tai nga tu bang VACH QUA DUONG (CROSSWALK):
    #     Khoa sign_turn_left -> qua bien (delay=1.50s) -> banh truoc di qua vach crosswalk (y>=190) -> chot re!
    ctrl.reset()
    ctrl.update_params({'left_turn_delay_s': 1.50, 'alley_offset_s': 0.15, 'white_corner_trigger_y': 170.0})
    alley_no_cw = np.full((240, 320, 3), (20, 20, 20), dtype=np.uint8)
    cv2.line(alley_no_cw, (70, 240), (125, 82), (225, 225, 225), 4)
    cv2.line(alley_no_cw, (250, 240), (195, 82), (225, 225, 225), 4)
    alley_near_cw = alley_no_cw.copy()
    for xk in range(105, 215, 16):
        cv2.rectangle(alley_near_cw, (xk, 185), (xk + 7, 208), (230, 230, 230), -1)
    tl_cw = [{'class_id': 2, 'class_name': 'sign_turn_left', 'conf': 0.9, 'h': 38.0, 'cx': 270.0}]
    ctrl.step(road_wide, tl_cw, 0.10, 19.0, ran_yolo=True, frame_bgr=alley_no_cw)
    ctrl.step(road_wide, tl_cw, 0.10, 19.1, ran_yolo=True, frame_bgr=alley_no_cw)
    ctrl.step(road_wide, [], 0.12, 19.22, ran_yolo=True, frame_bgr=alley_no_cw)
    o = ctrl.step(road_wide, [], 0.12, 19.34, ran_yolo=True, frame_bgr=alley_no_cw)
    assert o['mode'] == 'DELAY_TURN_LEFT'
    for k in range(3):
        o = ctrl.step(road_wide, [], 0.10, 19.44 + k * 0.10, ran_yolo=True, frame_bgr=alley_near_cw)
    assert ctrl.crosswalk_y is not None and ctrl.crosswalk_y >= 188.0
    assert o['mode'] == 'TURN_LEFT', 'Crosswalk before intersection must lock turn point: %s' % o['mode']

    # 17. Hai bien cung xuat hien ben phai (1 bien gan duong o giua, 1 bien xa o lan ngoai):
    # 17a. Cung tam gan (vd STRAIGHT cx=205 h=44 vs RIGHT cx=265 h=48) -> PHAI chon bien GAN DUONG O GIUA NHAT (STRAIGHT)!
    ctrl.reset()
    two_parallel = [
        {'class_id': 3, 'class_name': 'sign_turn_right', 'conf': 0.90, 'h': 48.0, 'cx': 265.0, 'bbox': [245, 95, 285, 143]},
        {'class_id': 4, 'class_name': 'sign_go_straight', 'conf': 0.85, 'h': 44.0, 'cx': 205.0, 'bbox': [187, 97, 223, 141]},
    ]
    ctrl.step(road_str, two_parallel, 0.10, 20.0, ran_yolo=True)
    o = ctrl.step(road_str, two_parallel, 0.10, 20.1, ran_yolo=True)
    assert o['latched_sign'] == 'sign_go_straight' and o['mode'] == 'STRAIGHT_LOCK', (
        'Inner sign closest to center road must beat outer parallel-lane sign: %s' % o
    )
    # 17b. Bien nho xiu o nga tu phia xa (h=18, cx=185) vs bien lon ngay sat xe (h=58, cx=268) -> VAN chon bien gan (h=58)!
    ctrl.reset()
    near_vs_far = [
        {'class_id': 4, 'class_name': 'sign_go_straight', 'conf': 0.85, 'h': 18.0, 'cx': 185.0, 'bbox': [178, 95, 192, 113]},
        {'class_id': 3, 'class_name': 'sign_turn_right', 'conf': 0.90, 'h': 58.0, 'cx': 268.0, 'bbox': [243, 88, 293, 146]},
    ]
    ctrl.step(road_str, near_vs_far, 0.10, 20.5, ran_yolo=True)
    o = ctrl.step(road_str, near_vs_far, 0.10, 20.6, ran_yolo=True)
    assert o['latched_sign'] == 'sign_turn_right' and o['mode'] == 'ARM_TURN_RIGHT', (
        'Close curb sign must still beat tiny far next-intersection sign: %s' % o
    )

    # 18. Bien CAM VAO (sign_no_entry): TUYET DOI KHONG DI THANG!
    #     Uu tien di theo bien lenh di kem neu co; neu chi co sign_no_entry -> re nhanh mo (random TRAI/PHAI neu ca 2 mo).
    import random  # noqa: E402

    # 18a. Co bien lenh di kem (sign_turn_right) du sign_no_entry nam gan tam hon (cx=200 vs 265) -> PHAI di theo bien di kem!
    ctrl.reset()
    ne_with_right = [
        {'class_id': 5, 'class_name': 'sign_no_entry', 'conf': 0.90, 'h': 32.0, 'cx': 200.0},
        {'class_id': 3, 'class_name': 'sign_turn_right', 'conf': 0.88, 'h': 28.0, 'cx': 265.0},
    ]
    ctrl.step(road_4way, ne_with_right, 0.10, 21.0, ran_yolo=True)
    o = ctrl.step(road_4way, ne_with_right, 0.10, 21.1, ran_yolo=True)
    assert o['latched_sign'] == 'sign_turn_right' and o['mode'] == 'ARM_TURN_RIGHT', (
        'Companion sign alongside NO_ENTRY must take priority: %s' % o
    )

    # 18b. Da khoa sign_no_entry truoc (khi chua toi nga tu), sau do bien di kem (sign_turn_left) xuat hien -> ghi de ngay!
    ctrl.reset()
    ne_far = [{'class_id': 5, 'class_name': 'sign_no_entry', 'conf': 0.90, 'h': 24.5, 'cx': 205.0}]
    ne_plus_left = [
        {'class_id': 5, 'class_name': 'sign_no_entry', 'conf': 0.90, 'h': 28.0, 'cx': 205.0},
        {'class_id': 2, 'class_name': 'sign_turn_left', 'conf': 0.88, 'h': 30.0, 'cx': 268.0},
    ]
    ctrl.step(road_str, ne_far, 0.10, 21.3, ran_yolo=True)
    o = ctrl.step(road_str, ne_far, 0.10, 21.4, ran_yolo=True)
    assert o['latched_sign'] == 'sign_no_entry' and o['mode'] == 'ARM_NO_ENTRY'
    # Khung 1 thay bien di kem -> khong random re som; khung 2 du vote -> ghi de ngay sang sign_turn_left!
    o = ctrl.step(road_4way, ne_plus_left, 0.10, 21.5, ran_yolo=True)
    assert o['mode'] == 'ARM_NO_ENTRY', 'Must wait 1 vote for visible companion sign: %s' % o
    o = ctrl.step(road_4way, ne_plus_left, 0.10, 21.6, ran_yolo=True)
    assert o['latched_sign'] == 'sign_turn_left' and o['mode'] == 'ARM_TURN_LEFT', (
        'Companion sign must override latched NO_ENTRY immediately: %s' % o
    )

    # 18c. Chi co sign_no_entry tai nga 4 (L, F, R deu mo) -> KHONG BAO GIO di thang, random ca TRAI & PHAI!
    random.seed(42)
    ne_close = [{'class_id': 5, 'class_name': 'sign_no_entry', 'conf': 0.90, 'h': 30.0, 'cx': 205.0}]
    chosen_modes = set()
    for trial in range(20):
        ctrl.reset()
        ctrl.step(road_4way, ne_close, 0.10, 22.0 + trial * 0.5, ran_yolo=True)
        o = ctrl.step(road_4way, ne_close, 0.10, 22.1 + trial * 0.5, ran_yolo=True)
        assert o['mode'] in ('TURN_LEFT', 'TURN_RIGHT'), (
            'NO_ENTRY on 4-way must NEVER go straight, got: %s' % o
        )
        chosen_modes.add(o['mode'])
    assert chosen_modes == set(['TURN_LEFT', 'TURN_RIGHT']), (
        'NO_ENTRY with both L & R open must randomly pick both left and right: %s' % chosen_modes
    )

    # 18d. Chi co nhanh PHAI mo (L cut, F cam, R mo) -> PHAI re PHAI; va khi LiDAR chan PHAI -> PHAI re TRAI!
    ctrl.reset()
    road_r_fwd = _make_road_logits(False, True, True)
    ctrl.step(road_r_fwd, ne_close, 0.10, 22.0, ran_yolo=True)
    o = ctrl.step(road_r_fwd, ne_close, 0.10, 22.1, ran_yolo=True)
    assert o['mode'] == 'TURN_RIGHT' and o['steer'] > 0.5, (
        'NO_ENTRY with only right branch open must turn RIGHT: %s' % o
    )
    ctrl.reset()
    blk_r = LidarState(active=True, min_front_m=2.0, min_left_m=2.0, min_right_m=0.30)
    ctrl.step(road_4way, ne_close, 0.10, 22.3, ran_yolo=True, lidar_state=blk_r)
    o = ctrl.step(road_4way, ne_close, 0.10, 22.4, ran_yolo=True, lidar_state=blk_r)
    assert o['mode'] == 'TURN_LEFT' and o['steer'] < -0.5, (
        'NO_ENTRY with right blocked by LiDAR must turn LEFT: %s' % o
    )

    # 19. Den giao thong 2 pha (APPROACH_RED -> WAIT_RED dung dung truoc vach & van thay den + giu yen qua khoang tat!):
    ctrl.reset()
    ctrl.update_params({'red_stop_cy': 26.0, 'v_red_approach': 0.17, 'red_clear_s': 4.0})
    # 19a. Den do o xa (cy=50px > 26px) -> vao APPROACH_RED (bo cham lai vach, KHONG dung qua xa!)
    red_far = [{'class_id': 7, 'class_name': 'tl_red', 'conf': 0.85, 'h': 14.0, 'cx': 225.0, 'cy': 50.0}]
    o = ctrl.step(road_str, red_far, 0.10, 23.0, ran_yolo=True)
    assert o['mode'] == 'APPROACH_RED' and 0.0 < o['throttle'] <= 0.18, 'Far red must creep gently: %s' % o
    # 19b. Xe tien sat vach, den do dang len y=22px <= 26px -> DUNG NGAY (WAIT_RED, throttle=0) truoc vach!
    red_stop = [{'class_id': 7, 'class_name': 'tl_red', 'conf': 0.88, 'h': 18.0, 'cx': 258.0, 'cy': 22.0}]
    o = ctrl.step(road_str, red_stop, 0.10, 23.1, ran_yolo=True)
    assert o['mode'] == 'WAIT_RED' and o['throttle'] == 0.0, 'Must stop right at stop-line cy: %s' % o
    # 19c. Khoang tat chuyen giao (0 box trong 2.5s < 4.0s) -> VAN DUNG YEN, KHONG vuot som!
    for k in range(25):
        o = ctrl.step(road_str, [], 0.10, 23.2 + k * 0.10, ran_yolo=True)
        assert o['mode'] == 'WAIT_RED' and o['throttle'] == 0.0, 'Must hold through dark gap at step %d: %s' % (k, o)
    # 19d. Den XANH bat sang -> chay tiep NGAY LAP TUC!
    grn_on = [{'class_id': 9, 'class_name': 'tl_green', 'conf': 0.85, 'h': 20.0, 'cx': 258.0, 'cy': 18.0}]
    o = ctrl.step(road_str, grn_on, 0.10, 25.8, ran_yolo=True)
    assert o['mode'] == 'LANE_FOLLOW' and o['throttle'] > 0.0, 'Green light must resume immediately: %s' % o
    # 19e. Luoi an toan: dang APPROACH_RED gan vach (cy=34px) ma den chuyen sang khoang tat -> DUNG NGAY!
    ctrl.reset()
    ctrl.update_params({'red_stop_cy': 26.0, 'red_clear_s': 4.0})
    red_mid = [{'class_id': 7, 'class_name': 'tl_red', 'conf': 0.85, 'h': 17.0, 'cx': 242.0, 'cy': 34.0}]
    o = ctrl.step(road_str, red_mid, 0.10, 26.0, ran_yolo=True)
    assert o['mode'] == 'APPROACH_RED'
    o = ctrl.step(road_str, [], 0.10, 26.1, ran_yolo=True)
    assert o['mode'] == 'WAIT_RED' and o['throttle'] == 0.0, 'Dark gap right near stop line must stop safely: %s' % o
    # 19f. Loc bao nham den giao thong duoi mat duong (cy=125 > 108) -> PHAI BO QUA;
    #      nhung van bat duoc den do goc xien o nua tren (cx=92 >= 80, cy=32 <= 108)!
    ctrl.reset()
    fake_road_red = [{'class_id': 7, 'class_name': 'tl_red', 'conf': 0.80, 'h': 14.0, 'cx': 170.0, 'cy': 125.0}]
    o = ctrl.step(road_str, fake_road_red, 0.10, 27.0, ran_yolo=True)
    assert o['mode'] == 'LANE_FOLLOW', 'Road-surface false TL (cy>108) must be ignored: %s' % o
    angled_red = [{'class_id': 7, 'class_name': 'tl_red', 'conf': 0.85, 'h': 16.0, 'cx': 92.0, 'cy': 32.0}]
    o = ctrl.step(road_str, angled_red, 0.10, 27.1, ran_yolo=True)
    assert o['mode'] == 'APPROACH_RED', 'Angled overhead TL (cx=92, cy=32) must be detected: %s' % o

    # 20. Bao dam khong bi cua som khi `alley_offset_s == 0.0` (mac dinh) + xoa bo nho CW/corner cu!
    # 20a. `alley_offset_s == 0.0`, `left_turn_delay_s == 1.10`: du co vach CROSSWALK + mat line vang + goc trang
    #      ngay sau khi qua bien -> PHAI di thang DU 1.10s, KHONG duoc cat som!
    ctrl.reset()
    ctrl.update_params({'left_turn_delay_s': 1.10, 'alley_offset_s': 0.0, 'white_corner_trigger_y': 170.0})
    ctrl.step(road_wide, tl_cw, 0.10, 28.0, ran_yolo=True, frame_bgr=img_yel_r)
    ctrl.step(road_wide, tl_cw, 0.10, 28.1, ran_yolo=True, frame_bgr=img_yel_r)
    ctrl.step(road_wide, [], 0.12, 28.22, ran_yolo=True, frame_bgr=alley_near_cw)
    o = ctrl.step(road_wide, [], 0.12, 28.34, ran_yolo=True, frame_bgr=alley_near_cw)
    assert o['mode'] == 'DELAY_TURN_LEFT'
    # 9 buoc x 0.10s = 0.90s (+0.10s dau = 1.00s < 1.10s) du crosswalk & mat line vang -> VAN PHAI DELAY_TURN_LEFT!
    for k in range(9):
        o = ctrl.step(road_alley_l, [], 0.10, 28.44 + k * 0.10, ran_yolo=True, frame_bgr=alley_near_cw)
        assert o['mode'] == 'DELAY_TURN_LEFT', 'alley_offset_s=0 must NEVER cut 1.10s short (step %d): %s' % (k, o['mode'])
    # Buoc thu 10 (1.10s >= 1.10s) -> bat dau TURN_LEFT!
    o = ctrl.step(road_alley_l, [], 0.12, 29.46, ran_yolo=True, frame_bgr=alley_near_cw)
    assert o['mode'] == 'TURN_LEFT', 'Must turn after full 1.10s delay: %s' % o['mode']

    # 20b. Khi BAT cat som (`alley_offset_s = 0.20`), CW/goc trang nhin thay TRUOC khi qua bien
    #      phai bi xoa sach khi vao DELAY_TURN -> KHONG duoc cat som o t=0.10s!
    ctrl.reset()
    ctrl.update_params({'left_turn_delay_s': 1.10, 'alley_offset_s': 0.20, 'white_corner_trigger_y': 170.0})
    ctrl.step(road_wide, tl_cw, 0.10, 30.0, ran_yolo=True, frame_bgr=alley_near_cw)
    ctrl.step(road_wide, tl_cw, 0.10, 30.1, ran_yolo=True, frame_bgr=alley_near_cw)
    ctrl.step(road_wide, [], 0.12, 30.22, ran_yolo=True, frame_bgr=alley_near_cw)
    # Luc vao DELAY_TURN_LEFT: khung hinh nay KHONG con crosswalk -> bo nho cu phai bi reset!
    o = ctrl.step(road_wide, [], 0.12, 30.34, ran_yolo=True, frame_bgr=alley_no_cw)
    assert o['mode'] == 'DELAY_TURN_LEFT'
    for k in range(5):
        o = ctrl.step(road_wide, [], 0.10, 30.44 + k * 0.10, ran_yolo=True, frame_bgr=alley_no_cw)
        assert o['mode'] == 'DELAY_TURN_LEFT', 'Stale CW from before sign must NOT cut delay early (step %d): %s' % (k, o['mode'])

    # 20c. Duong thang co vien trang + vach vang dut (khong co crosswalk) -> KHONG bao nham CW!
    ctrl.reset()
    straight_yel_white = alley_no_cw.copy()
    for yk in range(110, 232, 26):
        cv2.rectangle(straight_yel_white, (156, yk), (164, yk + 14), (20, 225, 235), -1)
    ctrl.step(road_wide, [], 0.10, 31.0, ran_yolo=True, frame_bgr=straight_yel_white)
    assert ctrl.crosswalk_y is None, 'Straight road with white borders + yellow dashes must NOT fake CW: %s' % ctrl.crosswalk_y
    print('[OK] test_fsm_see_sense_decide')


def test_yellow_outer_lane_and_high_camera():
    import cv2

    cfg = load_config(os.path.join(ROOT, 'configs', 'hardware.yaml'),
                      [os.path.join(ROOT, 'configs', 'smart_city_see.yaml')])
    ctrl = SmartCityController(
        roi_top=cfg.get('lane.roi_top'), road_roi_top=cfg.get('lane.road_roi_top'),
        warp_src=cfg.get('lane.warp_src'), warp_margin=cfg.get('lane.warp_dst_margin'),
    )
    assert ctrl.model_roi_y0 == 82 and ctrl.roi_y0 == 115
    assert ctrl._road_seg_valid[0].sum() == 0 and ctrl._road_seg_valid[-1].all()
    road = np.full((64, 128), 4.0, dtype=np.float32)
    image = np.full((240, 320, 3), 45, dtype=np.uint8)
    # Vach vang dut mo nhu camera that.
    for y in range(137, 210, 22):
        cv2.rectangle(image, (156, y), (164, y + 12), (78, 104, 114), -1)
    o = ctrl.step(road, [], 0.1, 0.1, frame_bgr=image)
    assert o['mode'] == 'YELLOW_FOLLOW' and o['steer'] > 0.08, o
    detected = ctrl._process_bev_markings(ctrl.debug_road_bev, image)['y_path']
    center_by_y = dict((y, x) for x, y in detected)
    # Tat ca diem lai o ben phai vach vang va van trong mask mat duong.
    assert len(ctrl.debug_bev_pts) >= 3
    for x, y in ctrl.debug_bev_pts:
        assert x > center_by_y[y] + 1.0
        assert ctrl.debug_road_bev[int(round(y / ctrl._bev_sy)), int(round(x / ctrl._bev_sx))]

    # Khi mat vai vach dut, xe giu nua duong phai trong khi cho phat hien lai.
    blank = np.full_like(image, 45)
    for i in range(1, 4):
        o = ctrl.step(road, [], 0.1, 0.1 + i * 0.1, frame_bgr=blank)
        assert o['mode'] == 'YELLOW_FOLLOW' and o['steer'] > 0.0
    for i in range(4, 7):
        o = ctrl.step(road, [], 0.1, 0.1 + i * 0.1, frame_bgr=blank)
    assert o['mode'] == 'LANE_FOLLOW'

    # Doi ROI se cap nhat warp tuong ung. Do vat vang phia tren khong duoc tinh la vach.
    old_warp = ctrl.M_bev.copy()
    ctrl.set_road_roi_top(0.52)
    assert ctrl.roi_y0 == 125 and ctrl.model_roi_y0 == 82
    assert not np.allclose(ctrl.M_bev, old_warp)
    sky = blank.copy()
    cv2.rectangle(sky, (150, 65), (170, 116), (0, 220, 240), -1)
    o = ctrl.step(road, [], 0.1, 1.0, frame_bgr=sky)
    assert not ctrl.yellow_active and ctrl.debug_yellow_bev.sum() == 0
    orange = blank.copy()
    cv2.line(orange, (155, 225), (155, 145), (75, 95, 140), 5)
    ctrl.step(road, [], 0.1, 1.05, frame_bgr=orange)
    assert not ctrl.yellow_active, 'Orange border must not be used as a yellow divider'

    red = [{'class_name': 'tl_red', 'h': 20.0, 'cx': 250.0, 'cy': 22.0}]
    o = ctrl.step(road, red, 0.1, 1.1, frame_bgr=sky)
    assert o['mode'] == 'WAIT_RED' and o['throttle'] == 0.0
    print('[OK] test_yellow_outer_lane_and_high_camera')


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
        assert eng.lane_model.roi_y0 == 82 and eng.ctrl.roi_y0 == 115
        eng.set_param('road_roi_top', 0.52)
        assert eng.ctrl.roi_y0 == 125 and eng.lane_model.roi_y0 == 82
        tuned = os.path.join(tmp, 'smart_city_tuned.yaml')
        eng.save_tuned_config(tuned)
        cfg = load_config(os.path.join(ROOT, 'configs', 'hardware.yaml'),
                          [os.path.join(ROOT, 'configs', 'smart_city_see.yaml'), tuned])
        assert cfg.get('lane.road_roi_top') == 0.52
        assert np.isclose(cfg.get('lane.warp_src')[2][1], 0.60)
        eng.open_camera()
        eng.arm()
        log_path = eng.logger.path
        for _ in range(5):
            info = eng.step_once()
            assert info is not None
        eng.ctrl._start_turn(1, 'sign_turn_right', 0.0, eng.ctrl.debug_open, None)
        eng.ctrl.turn_elapsed_s = eng.ctrl.params['turn_duration_s']
        info = eng.step_once()
        assert info['ctrl']['mode'] == 'POST_TURN_REVERSE'
        vis = eng.render_preview_bgr()
        assert vis is not None and vis.shape[1] == 640
        eng.close()
        assert os.path.isfile(log_path) and os.path.getsize(log_path) > 100
        print('[OK] test_engine_synthetic_and_log (%s)' % os.path.basename(log_path))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_arrow_verifier():
    av = DirectionalArrowVerifier(os.path.join(ROOT, 'configs', 'arrow_templates.json'))
    assert av.enabled and len(av.templates) == 3

    def _draw_blue_sign(kind):
        # Tao anh gia lap bien tron xanh + mui ten trang tren nen phong tu do
        im = np.full((60, 60, 3), (120, 125, 130), dtype=np.uint8)
        cv2.circle(im, (30, 30), 22, (165, 95, 45), -1)
        if kind == 'sign_turn_left':
            cv2.rectangle(im, (33, 21), (39, 46), (240, 240, 240), -1)
            cv2.rectangle(im, (21, 20), (38, 26), (240, 240, 240), -1)
            pts = np.array([[14, 23], [24, 15], [24, 31]], np.int32)
            cv2.fillPoly(im, [pts], (240, 240, 240))
        elif kind == 'sign_turn_right':
            cv2.rectangle(im, (21, 21), (27, 46), (240, 240, 240), -1)
            cv2.rectangle(im, (22, 20), (39, 26), (240, 240, 240), -1)
            pts = np.array([[46, 23], [36, 15], [36, 31]], np.int32)
            cv2.fillPoly(im, [pts], (240, 240, 240))
        elif kind == 'sign_go_straight':
            cv2.rectangle(im, (27, 22), (33, 46), (240, 240, 240), -1)
            pts = np.array([[30, 12], [21, 24], [39, 24]], np.int32)
            cv2.fillPoly(im, [pts], (240, 240, 240))
        return im

    import cv2  # noqa: E402
    for true_cls in ('sign_turn_left', 'sign_turn_right', 'sign_go_straight'):
        img = _draw_blue_sign(true_cls)
        # Gia lap YOLO bi lech nhan sang sign_turn_right -> ArrowVerifier phai sua ve dung true_cls!
        dets = [{'class_id': 3, 'class_name': 'sign_turn_right', 'conf': 0.80, 'bbox': [8.0, 8.0, 52.0, 52.0]}]
        av.verify_detections(img, dets)
        assert dets[0]['class_name'] == true_cls, 'Expected %s, got %s' % (true_cls, dets[0]['class_name'])
    print('[OK] test_arrow_verifier')


def test_road_barrier_guard():
    import cv2  # noqa: E402
    guard = SmartCityRoadGuard(enabled=True, roi_top=0.34)
    # Tao anh mo phong goc khuyet chu L tren sa ban B:
    # - Nua duoi: mat duong xam Smart City + vach ke trang crosswalk ben trong duong
    # - Giua: vien CAM/DO chan ngang
    # - Nua tren: mang TRANG LON ngoai duong (vong tron xanh la!)
    img = np.full((240, 320, 3), (225, 225, 225), dtype=np.uint8)
    img[155:240, :] = (90, 92, 90)
    # Vach crosswalk mong ben trong mat duong (phai duoc GIU NGUYEN!)
    for xk in range(40, 260, 28):
        cv2.rectangle(img, (xk, 188), (xk + 10, 206), (220, 220, 220), -1)
    # Vien cam/do ngan cach duong va vung trang ngoai duong
    cv2.line(img, (0, 155), (320, 155), (35, 85, 215), 5)

    # Gia lap model SpeedTrack bi to xanh tran 100% ca vung trang ngoai duong!
    raw_logits = np.full((64, 128), 3.0, dtype=np.float32)
    out = guard.refine(raw_logits, img)
    # Vung trang ngoai duong (top rows 0..24) PHAI bi chan sach (<= 0)!
    assert float((out[:24, :] > 0.0).mean()) == 0.0, 'Off-road white region must be blocked 100%!'
    # Mat duong xam + vach crosswalk ben duoi (rows 42..62) PHAI duoc giu nguyen (> 85%)!
    assert float((out[42:62, 16:112] > 0.0).mean()) > 0.85, 'Road + crosswalk inside road must be preserved!'
    print('[OK] test_road_barrier_guard')


def test_prebuilt_engine_zip_pack_and_extract():
    import shutil  # noqa: E402
    import tempfile  # noqa: E402
    import zipfile  # noqa: E402
    from smart_city.trt_runtime import (  # noqa: E402
        extract_prebuilt_trt_engine,
        pack_prebuilt_trt_engines,
    )

    tmp = tempfile.mkdtemp(prefix='sc_trt_zip_')
    try:
        src_dir = os.path.join(tmp, 'src_models')
        dst_dir = os.path.join(tmp, 'dst_models')
        os.makedirs(src_dir)
        os.makedirs(dst_dir)

        onnx_a = os.path.join(src_dir, 'lane_road_only_fast.onnx')
        eng_a = os.path.join(src_dir, 'lane_road_only_fast.engine')
        with open(onnx_a, 'wb') as fh:
            fh.write(b'ONNX_LANE_V1')
        with open(eng_a, 'wb') as fh:
            fh.write(b'TRT_ENGINE_LANE_V1_DATA')

        zpath = os.path.join(dst_dir, 'trt_engines_jp451.zip')
        packed, nbytes = pack_prebuilt_trt_engines([eng_a], zpath, onnx_map={eng_a: onnx_a})
        assert packed == ['lane_road_only_fast.engine'] and nbytes > 0

        # 1. ONNX giong nhau -> tu dong giai nen thanh cong
        dst_onnx = os.path.join(dst_dir, 'lane_road_only_fast.onnx')
        dst_eng = os.path.join(dst_dir, 'lane_road_only_fast.engine')
        with open(dst_onnx, 'wb') as fh:
            fh.write(b'ONNX_LANE_V1')
        assert extract_prebuilt_trt_engine(dst_eng, onnx_path=dst_onnx) is True
        with open(dst_eng, 'rb') as fh:
            assert fh.read() == b'TRT_ENGINE_LANE_V1_DATA'

        # 2. ONNX thay doi -> bo qua engine cu trong zip de build lai dung model moi
        os.remove(dst_eng)
        with open(dst_onnx, 'wb') as fh:
            fh.write(b'ONNX_LANE_V2_NEW')
        assert extract_prebuilt_trt_engine(dst_eng, onnx_path=dst_onnx) is False
        assert not os.path.isfile(dst_eng)

        # 3. File zip nen thu cong (khong co manifest.json) van giai nen duoc
        zmanual = os.path.join(tmp, 'manual.zip')
        with zipfile.ZipFile(zmanual, 'w') as zf:
            zf.writestr('yolov5nu_see_416.engine', b'MANUAL_YOLO_ENG')
        dst_yolo = os.path.join(dst_dir, 'yolov5nu_see_416.engine')
        assert extract_prebuilt_trt_engine(dst_yolo, archive_path=zmanual) is True
        with open(dst_yolo, 'rb') as fh:
            assert fh.read() == b'MANUAL_YOLO_ENG'

        # 4. Tu dong chon dung goi zip theo ban JetPack (jp46 cho TRT 8.x, jp451 cho TRT 7.x)
        from smart_city.trt_runtime import default_prebuilt_engine_zip  # noqa: E402
        assert default_prebuilt_engine_zip('8.2.1.8') == 'trt_engines_jp46.zip'
        assert default_prebuilt_engine_zip('7.1.3.0') == 'trt_engines_jp451.zip'
        z46 = os.path.join(dst_dir, 'trt_engines_jp46.zip')
        with open(eng_a, 'wb') as fh:
            fh.write(b'TRT_ENGINE_JP46_DATA')
        with open(dst_onnx, 'wb') as fh:
            fh.write(b'ONNX_LANE_V1')
        pack_prebuilt_trt_engines([eng_a], z46, onnx_map={eng_a: onnx_a})
        if os.path.exists(dst_eng):
            os.remove(dst_eng)
        assert extract_prebuilt_trt_engine(dst_eng, onnx_path=dst_onnx, trt_version='8.2.1.8') is True
        with open(dst_eng, 'rb') as fh:
            assert fh.read() == b'TRT_ENGINE_JP46_DATA'
        os.remove(dst_eng)
        assert extract_prebuilt_trt_engine(dst_eng, onnx_path=dst_onnx, trt_version='7.1.3.0') is True
        with open(dst_eng, 'rb') as fh:
            assert fh.read() == b'TRT_ENGINE_LANE_V1_DATA'
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('[OK] test_prebuilt_engine_zip_pack_and_extract')


def main():
    test_preprocess_and_parking_spec()
    test_road_barrier_guard()
    test_arrow_verifier()
    test_prebuilt_engine_zip_pack_and_extract()
    test_real_models()
    test_fsm_see_sense_decide()
    test_yellow_outer_lane_and_high_camera()
    test_engine_synthetic_and_log()
    print('ALL SMART CITY TESTS PASSED!')
    return 0


if __name__ == '__main__':
    sys.exit(main())
