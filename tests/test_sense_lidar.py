# -*- coding: utf-8 -*-
"""Kiem thu tu dong cho Bai 2 - SENSE (Thuan LiDAR) & Giao dien 2 Tab (SEE + SENSE).

    python tests/test_sense_lidar.py

Python 3.6 compatible.
"""

from __future__ import print_function

import csv
import io
import json
import math
import os
import shutil
import socket
import sys
import tempfile
import threading
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))
sys.path.insert(0, os.path.join(ROOT, 'tools'))

from smart_city.lidar_io import (  # noqa: E402
    RPLIDAR_CMD_EXPRESS_LEGACY,
    RPLIDAR_CMD_SCAN,
    RPLIDAR_DESC_EXPRESS_LEGACY,
    RPLIDAR_DESC_SCAN,
    SerialRplidarSource,
    UdpLidarSource,
    _rplidar_pwm_cmd,
    canonical_angles_deg,
    load_lidar_session,
    load_sense_config,
    pack_cmd_vel_udp,
    pack_lidar_udp_packet,
    parse_rplidar_express_capsule84,
    parse_rplidar_packet5,
    render_radar_bgr,
    resample_scan_minpool,
    unpack_cmd_vel_udp,
    unpack_express_capsule_points,
    unpack_lidar_udp_packet,
)
from smart_city.sense import (  # noqa: E402
    LidarGapNavigator,
    LidarScanMatcher2D,
    reconstruct_sparse_scan,
)
from smart_city.sense_ui import SenseLidarUI  # noqa: E402
from smart_city.sense_web_drive import (  # noqa: E402
    KeyboardRampController,
    SenseKeyboardWebServer,
    StandaloneKeyboardSenseApp,
)
from smart_city.ui import SmartCityHubUI  # noqa: E402
import check_lidar_calib  # noqa: E402
import collect_lidar_data  # noqa: E402
import inspect_lidar_dataset  # noqa: E402


# =============================================================================
# FAKE IPYWIDGETS (test giao dien 2 Tab khong can mo trinh duyet / Jupyter)
# =============================================================================

class _FakeWidget(object):
    def __init__(self, *args, **kwargs):
        self._cbs = []
        self._click_cbs = []
        self._value = args[0] if args else kwargs.get('value', None)
        self._selected_index = kwargs.get('selected_index', 0)
        self.disabled = kwargs.get('disabled', False)
        self.description = kwargs.get('description', '')
        self.button_style = kwargs.get('button_style', '')
        self.children = list(kwargs.get('children', []))
        self.titles = {}
        self.axes = []
        for k, v in kwargs.items():
            if k not in ('value', 'selected_index', 'children'):
                setattr(self, k, v)

    @property
    def value(self):
        return self._value

    @value.setter
    def value(self, v):
        old = self._value
        self._value = v
        for cb, name in self._cbs:
            if name in (None, 'value'):
                cb({'old': old, 'new': v})

    @property
    def selected_index(self):
        return self._selected_index

    @selected_index.setter
    def selected_index(self, idx):
        old = self._selected_index
        self._selected_index = int(idx)
        for cb, name in self._cbs:
            if name in (None, 'selected_index'):
                cb({'old': old, 'new': self._selected_index})

    def observe(self, cb, names=None):
        self._cbs.append((cb, names))

    def on_click(self, cb):
        self._click_cbs.append(cb)

    def click(self):
        for cb in self._click_cbs:
            cb(self)

    def set_title(self, idx, title):
        self.titles[int(idx)] = str(title)


class _FakeWidgetsMod(object):
    Image = _FakeWidget
    HTML = _FakeWidget
    Button = _FakeWidget
    FloatSlider = _FakeWidget
    Dropdown = _FakeWidget
    Checkbox = _FakeWidget
    Text = _FakeWidget
    ToggleButtons = _FakeWidget
    Controller = _FakeWidget
    Layout = _FakeWidget
    HBox = staticmethod(lambda children=(), **kw: _FakeWidget(children=children, **kw))
    VBox = staticmethod(lambda children=(), **kw: _FakeWidget(children=children, **kw))
    Tab = staticmethod(lambda children=(), **kw: _FakeWidget(children=children, **kw))


# =============================================================================
# TESTS
# =============================================================================

def test_minpool_and_udp():
    n_raw = 720
    raw = np.full(n_raw, 3.0, dtype=np.float32)
    ang = np.linspace(-math.pi, math.pi, n_raw, endpoint=False)
    raw[int(np.argmin(np.abs(ang)))] = 0.62  # 1 tia duy nhat (chan khung sat 2cm)
    r180, v180 = resample_scan_minpool(raw, -math.pi, 2.0 * math.pi / n_raw, n_beams=180)
    assert v180[90] == 1 and abs(float(r180[90]) - 0.62) < 1e-4

    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    src = UdpLidarSource(host='127.0.0.1', port=port, cmd_port=port + 1).start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        pkt = pack_lidar_udp_packet(
            3, 1700000001.0, -math.pi, math.pi, 2.0 * math.pi / 360.0, 0.12, 6.0,
            np.full(360, 1.5, dtype=np.float32), odom=[0.5, 0.2, 0.1, 0.2, 0.0], odom_valid=True,
        )
        assert unpack_lidar_udp_packet(pkt).seq == 3
        tx.sendto(pkt, ('127.0.0.1', port))
        fr, cnt = src.read(wait_s=1.0)
        assert fr is not None and cnt >= 1 and fr.odom_valid
        _ts, lx, az = unpack_cmd_vel_udp(pack_cmd_vel_udp(0.22, -0.8))
        assert abs(lx - 0.22) < 1e-5 and abs(az - (-0.8)) < 1e-5
    finally:
        tx.close()
        src.stop()
    print('[OK] test_minpool_and_udp')


def test_lidar_gap_navigator():
    nav = LidarGapNavigator()
    ang = canonical_angles_deg(180)
    v = np.ones(180, dtype=np.uint8)

    # 1. Vat can ben PHAI (-30..+10 deg) -> phai lai sang TRAI (steer < 0)!
    r_obs_right = np.full(180, 2.0, dtype=np.float32)
    r_obs_right[(ang >= -35.0) & (ang <= 10.0)] = 0.45
    o1 = nav.step(r_obs_right, v, 0.1, 0.1)
    assert o1['steer'] < -0.15 and o1['throttle'] > 0.0, 'Phai ne sang TRAI: %s' % o1

    # 2. Ngo cut / sat tuong (min_front = 0.18m < 0.23m) + ben TRAI rong -> kich hoat REVERSE_RECOVERY!
    nav.reset()
    r_dead = np.full(180, 0.30, dtype=np.float32)
    r_dead[np.abs(ang) <= 30.0] = 0.18
    r_dead[(ang >= 45.0) & (ang <= 100.0)] = 1.50  # ben trai rong
    o2 = nav.step(r_dead, v, 0.1, 1.0)
    assert o2['mode'] == 'REVERSE_RECOVERY' and o2['throttle'] < 0.0
    # Sau pha phanh + neutral (>0.28s) -> lui be lai PHAI (+steer) de quay mui sang TRAI
    for k in range(4):
        o3 = nav.step(r_dead, v, 0.1, 1.1 + k * 0.1)
    assert o3['mode'] == 'REVERSE_RECOVERY' and o3['throttle'] < 0.0 and o3['steer'] > 0.3

    # 3. Theo doi hoan thanh 1 vong quay ve diem xuat phat (0, 0)
    nav.reset()
    nav.update_params({'loop_min_dist_m': 2.0, 'loop_goal_radius_m': 0.35, 'stop_at_loop_end': 1.0})
    r_open = np.full(180, 2.0, dtype=np.float32)
    pts = [(0.0, 0.0), (0.4, 0.0), (0.8, 0.0), (1.1, 0.3), (0.8, 0.6), (0.4, 0.5), (0.1, 0.1)]
    for i, (px, py) in enumerate(pts):
        o_lp = nav.step(r_open, v, 0.1, 2.0 + i * 0.1, odom=np.array([px, py, 0.0, 0.2, 0.0]), odom_valid=True)
    assert o_lp['loop_completed'] is True and o_lp['mode'] == 'LOOP_DONE' and o_lp['throttle'] == 0.0
    print('[OK] test_lidar_gap_navigator (FTG avoid + reverse recovery + loop tracker)')


def test_cli_calib_collect_inspect():
    tmp = tempfile.mkdtemp(prefix='sc_sense_cli_')
    try:
        tuned_p = os.path.join(tmp, 'sense_tuned.json')
        rc1 = check_lidar_calib.main([
            '--source', 'synthetic', '--sim-offset-deg', '180.0',
            '--calibrate-front', '--known-dist', '0.50', '--thin-test',
            '--seconds', '1.1', '--save-config', '--save-to', tuned_p, '--no-radar',
        ])
        assert rc1 == 0 and os.path.isfile(tuned_p)
        saved = json.load(io.open(tuned_p, 'r', encoding='utf-8'))
        off = float(saved['lidar']['angle_offset_deg'])
        assert abs(((off - 180.0 + 180.0) % 360.0) - 180.0) < 3.0

        data_dir = os.path.join(tmp, 'data')
        rc2 = collect_lidar_data.main([
            '--source', 'synthetic', '--out', data_dir,
            '--vehicle-id', 'jetracer_01', '--scenario', 'clean', '--seconds', '1.2',
        ])
        assert rc2 == 0
        sessions = inspect_lidar_dataset.find_sessions(data_dir)
        assert len(sessions) == 1
        _m, d = load_lidar_session(sessions[0])
        assert d['ranges_180'].shape[1] == 180 and d['ranges_180'].shape[0] >= 8

        rc3 = inspect_lidar_dataset.main(['--data', data_dir, '--save-previews'])
        assert rc3 == 0 and os.path.isfile(os.path.join(sessions[0], 'preview.png'))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print('[OK] test_cli_calib_collect_inspect')


def test_unified_two_tab_ui():
    hub = SmartCityHubUI(
        driver_kind='dryrun',
        source_kind='synthetic',
        overrides=(os.path.join(ROOT, 'configs', 'smart_city_see.yaml'),),
        lidar_source='synthetic',
        sense_drive_mode='dryrun',
        default_tab=0,
        widgets_mod=_FakeWidgetsMod,
    )
    try:
        # 1. Kiem tra 3 Tab: Tab 0 = Bai 1 SEE, Tab 1 = Bai 2 SENSE (Hybrid v3 / Manhattan), Tab 2 = Bai 3 DECIDE
        assert hub.tabs.selected_index == 0
        assert 'SEE' in hub.tabs.titles[0] and 'SENSE' in hub.tabs.titles[1] and 'DECIDE' in hub.tabs.titles[2]
        assert hub.sense_ui.shared_driver is hub.see_ui.engine.driver
        assert hub.decide_ui.shared_engine is hub.see_ui.engine
        assert hub.sense_ui.chk_manhattan.value is True
        assert hub.sense_ui.nav.params['use_manhattan_lines'] == 1.0
        assert abs(hub.sense_ui.nav.params['avoid_dist_m'] - 0.78) < 1e-6
        hub.sense_ui.chk_manhattan.value = False
        assert hub.sense_ui.nav.params['use_manhattan_lines'] == 0.0
        hub.sense_ui.chk_manhattan.value = True
        assert hub.sense_ui.nav.params['use_manhattan_lines'] == 1.0

        # 2. Gia lap dang ARM Tab 1 -> chuyen sang Tab 2 PHAI tu dong DISARM Tab 1!
        hub.see_ui.engine.arm()
        assert hub.see_ui.is_armed is True
        hub.switch_tab(1)
        assert hub.tabs.selected_index == 1
        assert hub.see_ui.is_armed is False, 'Chuyen sang Tab 2 phai tu dong DISARM Tab 1!'

        # 3. Mo LiDAR o Tab 2 (synthetic) + chay tu hanh + chuyen sang Tab 3 DECIDE -> PHAI tu dong DISARM Tab 2!
        hub.sense_ui.chk_run_bag.value = False
        hub.sense_ui._on_open_lidar()
        hub.sense_ui._on_start_auto()
        time.sleep(0.35)
        assert hub.sense_ui.is_armed is True
        hub.switch_tab(2)
        assert hub.sense_ui.is_armed is False, 'Chuyen sang Tab 3 phai tu dong DISARM Tab 2!'

        # 3b. Mo LiDAR + Camera o Tab 3 DECIDE (synthetic) -> PHAI render ra anh JPEG camera & radar!
        hub.decide_ui._on_open()
        t_wait = time.time()
        while time.time() - t_wait < 2.5:
            if len(hub.decide_ui.img_cam.value or b'') > 100 and len(hub.decide_ui.img_radar.value or b'') > 100:
                break
            time.sleep(0.05)
        assert len(hub.decide_ui.img_cam.value or b'') > 100, 'Tab 3 DECIDE camera JPEG khong hien thi!'
        assert len(hub.decide_ui.img_radar.value or b'') > 100, 'Tab 3 DECIDE radar JPEG khong hien thi!'
        # Kiem tra thanh truot uu tien nga re `junction_bias` co tren Tab 3 DECIDE va cap nhat xuong nav!
        hub.decide_ui.nav.update_params({'junction_bias': -0.8})
        assert abs(hub.decide_ui.nav.lidar_nav.params['junction_bias'] + 0.8) < 1e-6
        from smart_city.decide_ui import DECIDE_SLIDER_SPECS
        assert any(s[0] == 'junction_bias' for s in DECIDE_SLIDER_SPECS), 'Thieu slider junction_bias tren Tab 3!'

        # 4. Global E-STOP tat dong thoi ca 3 Tab
        hub.see_ui.engine.arm()
        hub.sense_ui._on_start_auto()
        hub._on_global_estop()
        assert hub.see_ui.is_armed is False and hub.sense_ui.is_armed is False and hub.decide_ui.is_armed is False
    finally:
        hub.close()
    print('[OK] test_unified_two_tab_ui (Tab 1 SEE <-> Tab 2 SENSE <-> Tab 3 DECIDE interlock + Global E-STOP)')


def test_auto_scan_cadence_with_slow_radar_and_scan_loss():
    radar_entered = threading.Event()
    release_radar = threading.Event()
    commands_during_render = threading.Event()
    scan_pause = threading.Event()
    stopped = threading.Event()

    class DryDriver(object):
        def __init__(self):
            self.positive = 0
            self.throttle = 0.0

        def set(self, steer, throttle):
            self.throttle = throttle
            if radar_entered.is_set() and throttle > 0.0:
                self.positive += 1
                if self.positive >= 2:
                    commands_during_render.set()

        def stop(self):
            self.throttle = 0.0
            stopped.set()

    driver = DryDriver()
    with tempfile.TemporaryDirectory(prefix='sense_scan_timing_') as log_dir:
        panel = SenseLidarUI(lidar_source='synthetic', drive_mode='nvidia_shared',
                             shared_driver=driver, log_dir=log_dir, widgets_mod=_FakeWidgetsMod)

        def slow_radar(*_args):
            radar_entered.set()
            release_radar.wait(3.0)

        panel._render_radar = slow_radar
        try:
            panel._on_open_lidar()
            read = panel.source.read
            next_scan = [0.0]
            intervals = iter((0.11, 0.16, 0.13, 0.15))

            def read_with_gaps(wait_s=0.0, last_seq=None):
                if scan_pause.wait(wait_s) or time.monotonic() < next_scan[0]:
                    return None, last_seq
                next_scan[0] = time.monotonic() + next(intervals, 0.13)
                return read(wait_s=0.0, last_seq=last_seq)

            panel.source.read = read_with_gaps
            panel._on_start_auto()
            log_path = panel._run_logger.path
            assert commands_during_render.wait(2.0), 'Radar chan nhan scan hoac lenh lai'
            assert panel.control_state == 'AUTO' and driver.throttle > 0.0

            # Mot khoang dut scan 570ms khong dung xe; scan moi tu dong tiep tuc dieu huong.
            throttle_before_gap = driver.throttle
            scan_pause.set()
            time.sleep(0.57)
            assert panel.control_state == 'AUTO' and not stopped.is_set()
            assert driver.throttle == throttle_before_gap
            commands_during_render.clear()
            scan_pause.clear()
            assert commands_during_render.wait(0.5), 'Xe khong nhan lai lenh tu scan moi'

            scan_pause.set()
            assert stopped.wait(1.2), 'Khong cat ga khi mat scan keo dai'
            assert panel.control_state == 'IDLE' and driver.throttle == 0.0
            scan_pause.clear()
            time.sleep(0.16)
            assert driver.throttle == 0.0 and panel._scan_timeouts == 1
        finally:
            release_radar.set()
            panel.close()
        with io.open(log_path, encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert len(rows) >= 3 and rows[-1]['mode'] == 'SCAN_TIMEOUT'
        assert float(rows[-1]['scan_age_ms']) >= panel.AUTO_SCAN_TIMEOUT_S * 1000.0
        assert all(0.0 <= float(row['scan_age_ms']) < panel.AUTO_MAX_SCAN_AGE_S * 1000.0 for row in rows[:-1])
        assert all(float(row['throttle_sent']) > 0.0 for row in rows[:-1])
    print('[OK] test_auto_scan_cadence_with_slow_radar_and_scan_loss')


def test_pure_pyserial_rplidar_parser():
    # 1. Kiem tra checksum lenh motor PWM RPLIDAR A2/A3
    assert _rplidar_pwm_cmd(660) == b'\xa5\xf0\x02\x94\x02\xc1'
    assert _rplidar_pwm_cmd(0) == b'\xa5\xf0\x02\x00\x00\x57'

    # 2. Tao stream 2 vong quet chuan SLAMTEC 5-byte (co 1 byte rac o dau de test tu dong bo)
    def _mk_pkt(new_scan, quality, deg_cw, dist_m):
        b0 = ((quality & 0x3F) << 2) | (0x01 if new_scan else 0x02)
        aq6 = int(round(deg_cw * 64.0)) & 0x7FFF
        b1 = ((aq6 & 0x7F) << 1) | 0x01
        b2 = (aq6 >> 7) & 0xFF
        dq2 = int(round(dist_m * 4000.0)) & 0xFFFF
        b3 = dq2 & 0xFF
        b4 = (dq2 >> 8) & 0xFF
        return bytes(bytearray([b0, b1, b2, b3, b4]))

    # Them 5 byte rac o dau truoc descriptor de test `_find_descriptor` (chong loi FIFO sot byte!)
    stream = bytearray(b'\x11\x22\x33\x44\x55\xa5\x5a\x05\x00\x00\x40\x81')  # Standard SCAN descriptor
    stream.append(0xFF)  # 1 byte rac de test 3-packet resync
    for rev in range(2):
        for k in range(60):
            deg = k * 6.0
            d = 0.55 if abs(deg - 0.0) < 3.0 else 1.80
            stream.extend(_mk_pkt(k == 0, 15, deg, d))
    stream.extend(_mk_pkt(True, 15, 0.0, 0.55))  # Kich emit vong 2

    holder = {}

    class _MockSerial(object):
        def __init__(self, data):
            self._buf = bytearray(data)
            self.dtr = True

        @property
        def in_waiting(self):
            return len(self._buf)

        def write(self, _b):
            return len(_b)

        def reset_input_buffer(self):
            pass

        def read(self, n):
            if not self._buf:
                time.sleep(0.01)
                return b''
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

        def close(self):
            pass

    def _mk_ser():
        holder['ser'] = _MockSerial(stream)
        return holder['ser']

    src = SerialRplidarSource(port='mock', baudrate=115200, external_power_switch=True, serial_factory=_mk_ser)
    src.start()
    try:
        fr, cnt = src.read(wait_s=1.5)
        assert fr is not None and cnt >= 1
        r180, v180 = resample_scan_minpool(fr.ranges, fr.angle_min, fr.angle_increment, n_beams=180)
        assert v180[90] == 1 and abs(float(r180[90]) - 0.55) < 0.02
    finally:
        src.stop()
    # Cong tac vat ly ngoai -> stop() KHONG duoc dat dtr=True lam tat motor!
    assert holder['ser'].dtr is False, 'external_power_switch=True khong duoc dat dtr=True khi stop!'
    print('[OK] test_pure_pyserial_rplidar_parser (zero-install RPLIDAR + FIFO resync + cong tac ngoai)')


def test_express_scan_capsule84_and_fallback():
    # 1. Ham dong goi 1 capsule Express Scan Legacy 84 byte chuan SLAMTEC 0x82
    def _mk_cap84(new_scan, start_deg, dists_mm, dthetas_deg):
        assert len(dists_mm) == 32 and len(dthetas_deg) == 32
        payload = bytearray()
        sa_q6 = int(round((start_deg % 360.0) * 64.0)) & 0x7FFF
        if new_scan:
            sa_q6 |= 0x8000
        payload.append(sa_q6 & 0xFF)
        payload.append((sa_q6 >> 8) & 0xFF)
        for pos in range(16):
            d1 = int(dists_mm[2 * pos]) & 0x3FFF
            d2 = int(dists_mm[2 * pos + 1]) & 0x3FFF
            dt1_v = float(dthetas_deg[2 * pos])
            dt2_v = float(dthetas_deg[2 * pos + 1])
            s1 = 1 if dt1_v < 0.0 else 0
            s2 = 1 if dt2_v < 0.0 else 0
            m1 = min(31, int(round(abs(dt1_v) * 8.0)))
            m2 = min(31, int(round(abs(dt2_v) * 8.0)))
            w1 = (d1 << 2) | (s1 << 1) | ((m1 >> 4) & 0x01)
            w2 = (d2 << 2) | (s2 << 1) | ((m2 >> 4) & 0x01)
            off_b = (m1 & 0x0F) | ((m2 & 0x0F) << 4)
            payload.extend([w1 & 0xFF, (w1 >> 8) & 0xFF, w2 & 0xFF, (w2 >> 8) & 0xFF, off_b])
        chk = 0
        for bv in payload:
            chk ^= bv
        hdr = bytearray([0xA0 | (chk & 0x0F), 0x50 | ((chk >> 4) & 0x0F)])
        return bytes(hdr + payload)

    # Kiem tra giai ma chinh xac + dau dtheta am/duong + wrap 350 -> 12 deg + tu choi checksum sai
    d_a = [550 if k == 0 else 1800 for k in range(32)]
    dt_a = [0.5 if (k % 2 == 0) else -1.25 for k in range(32)]
    cap1 = _mk_cap84(False, 350.0, d_a, dt_a)
    cap2 = _mk_cap84(True, 12.0, [1800] * 32, [0.0] * 32)
    ok1, ns1, sa1, ds1, dts1 = parse_rplidar_express_capsule84(cap1)
    ok2, ns2, sa2, ds2, dts2 = parse_rplidar_express_capsule84(cap2)
    assert ok1 and (not ns1) and abs(sa1 - 350.0) < 0.02
    assert ok2 and ns2 and abs(sa2 - 12.0) < 0.02
    assert abs(ds1[0] - 0.550) < 0.002 and abs(dts1[0] - 0.5) < 0.01 and abs(dts1[1] - (-1.25)) < 0.01
    bad_cap = bytearray(cap1)
    bad_cap[10] ^= 0xFF
    assert parse_rplidar_express_capsule84(bytes(bad_cap))[0] is False
    pts = unpack_express_capsule_points((ns1, sa1, ds1, dts1), (ns2, sa2, ds2, dts2))
    assert len(pts) == 32 and abs(pts[0][1] - 349.5) < 0.05 and abs(pts[0][2] - 0.55) < 0.002

    # 2. Stream Express 0x82 day du 2 vong quet (co byte rac truoc descriptor & truoc capsule)
    stream_exp = bytearray(b'\x99\x88\x77' + RPLIDAR_DESC_EXPRESS_LEGACY + b'\xFE')
    for rev in range(2):
        for ci in range(16):
            sa = (ci * 22.5) % 360.0
            d_list = []
            for k in range(32):
                ang = (sa + (22.5 / 32.0) * k) % 360.0
                # Vat can phia truoc (0 deg) cach 0.55m, con lai 1.80m
                is_front = (ang < 3.0) or (ang > 357.0)
                d_list.append(550 if is_front else 1800)
            stream_exp.extend(_mk_cap84(ci == 0, sa, d_list, [0.0] * 32))
    # Them 1 capsule cua vong 3 de chot vong 2
    stream_exp.extend(_mk_cap84(True, 0.0, [550] * 32, [0.0] * 32))

    class _MockExpressSerial(object):
        def __init__(self, data):
            self._buf = bytearray(data)
            self.dtr = True
            self.cmds = []

        @property
        def in_waiting(self):
            return len(self._buf)

        def write(self, b):
            self.cmds.append(bytes(b))
            return len(b)

        def reset_input_buffer(self):
            pass

        def read(self, n):
            if not self._buf:
                time.sleep(0.01)
                return b''
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

        def close(self):
            pass

    holder = {}

    def _mk_exp():
        holder['ser'] = _MockExpressSerial(stream_exp)
        return holder['ser']

    src = SerialRplidarSource(
        port='mock_exp', baudrate=115200, external_power_switch=True,
        scan_mode='express', serial_factory=_mk_exp,
    )
    src.start()
    try:
        assert src.active_scan_mode == 'express'
        assert RPLIDAR_CMD_EXPRESS_LEGACY in holder['ser'].cmds
        fr, cnt = src.read(wait_s=1.5)
        assert fr is not None and cnt >= 1 and len(fr.ranges) == 720
        r180, v180 = resample_scan_minpool(fr.ranges, fr.angle_min, fr.angle_increment, n_beams=180)
        assert v180[90] == 1 and abs(float(r180[90]) - 0.55) < 0.02
        assert int(v180.sum()) >= 175
    finally:
        src.stop()
    assert holder['ser'].dtr is False

    # 3. Kiem tra tu dong fallback sang Standard 0x20 neu thiet bi im lang truoc lenh 0x82
    def _mk_pkt5(new_scan, quality, deg_cw, dist_m):
        b0 = ((quality & 0x3F) << 2) | (0x01 if new_scan else 0x02)
        aq6 = int(round(deg_cw * 64.0)) & 0x7FFF
        b1 = ((aq6 & 0x7F) << 1) | 0x01
        b2 = (aq6 >> 7) & 0xFF
        dq2 = int(round(dist_m * 4000.0)) & 0xFFFF
        return bytes(bytearray([b0, b1, b2, dq2 & 0xFF, (dq2 >> 8) & 0xFF]))

    std_payload = bytearray(RPLIDAR_DESC_SCAN)
    for k in range(60):
        std_payload.extend(_mk_pkt5(k == 0, 15, k * 6.0, 0.62 if k == 0 else 1.70))
    std_payload.extend(_mk_pkt5(True, 15, 0.0, 0.62))

    class _MockFallbackSerial(object):
        def __init__(self):
            self._buf = bytearray()
            self.dtr = True
            self.cmds = []

        @property
        def in_waiting(self):
            return len(self._buf)

        def write(self, b):
            cb = bytes(b)
            self.cmds.append(cb)
            if cb == RPLIDAR_CMD_SCAN:
                self._buf.extend(std_payload)
            return len(b)

        def reset_input_buffer(self):
            self._buf = bytearray()

        def read(self, n):
            if not self._buf:
                time.sleep(0.01)
                return b''
            out = bytes(self._buf[:n])
            del self._buf[:n]
            return out

        def close(self):
            pass

    fb_holder = {}

    def _mk_fb():
        fb_holder['ser'] = _MockFallbackSerial()
        return fb_holder['ser']

    src_fb = SerialRplidarSource(
        port='mock_fb', baudrate=115200, external_power_switch=True,
        scan_mode='express', serial_factory=_mk_fb,
    )
    src_fb.start()
    try:
        assert src_fb.active_scan_mode == 'standard'
        assert RPLIDAR_CMD_EXPRESS_LEGACY in fb_holder['ser'].cmds
        assert RPLIDAR_CMD_SCAN in fb_holder['ser'].cmds
        fr2, cnt2 = src_fb.read(wait_s=1.5)
        assert fr2 is not None and cnt2 >= 1
        r180_2, v180_2 = resample_scan_minpool(fr2.ranges, fr2.angle_min, fr2.angle_increment, n_beams=180)
        assert v180_2[90] == 1 and abs(float(r180_2[90]) - 0.62) < 0.02
    finally:
        src_fb.stop()

    # 4. Kiem tra ve radar co lop tai tao (mask==2), PersistentMap (mask==3), doan tuong thang Manhattan, chu U & Tuong Ao
    r360 = np.full(360, 1.5, dtype=np.float32)
    v360 = np.ones(360, dtype=np.uint8)
    rc180 = np.full(180, 1.2, dtype=np.float32)
    rm180 = np.zeros(180, dtype=np.uint8)
    rm180[45:60] = 2
    rm180[120:135] = 3
    img_base = render_radar_bgr(r360, v360, recon_canon=rc180, recon_mask=rm180)
    img = render_radar_bgr(
        r360, v360, recon_canon=rc180, recon_mask=rm180,
        manhattan_segs=[(0.2, 0.35, 1.4, 0.35, 'H'), (0.2, -0.35, 1.4, -0.35, 'H')],
        u_pocket_segs=[(1.4, -0.35, 1.4, 0.35)],
        virtual_walls_ego=[(0.8, -0.35, 0.8, 0.35)],
    )
    assert img.shape == (340, 340, 3)
    assert int(np.sum(np.any(img != img_base, axis=2))) > 80, 'Khong ve duoc doan Manhattan / chu U / Tuong Ao len radar'
    print('[OK] test_express_scan_capsule84_and_fallback (Express 0x82 + 720-bin + fallback 0x20 + Manhattan/U-pocket radar)')


def test_keyboard_wasd_ramp_and_web_server():
    try:
        from urllib.request import Request, urlopen
    except ImportError:
        from urllib2 import Request, urlopen

    # 1. Kiem tra bo ramp ban phim WASD + Shift + ESC 2 nhip lui + Watchdog 0.4s
    kb = KeyboardRampController(v_fwd=0.26, v_rev=0.22, steer_max=0.88, steer_ramp_s=0.20, watchdog_s=0.35)
    t0 = 100.0
    kb._last_rx = t0
    kb.keys['w'] = True
    kb.keys['a'] = True
    # Sau 0.10s giu W+A -> lai tang muot nua goc (khong giat cuc) va ga tien > 0
    s1, th1, st1 = kb.step(0.10, now_mono=t0 + 0.10)
    assert not st1 and (-0.60 < s1 < -0.30) and th1 > 0.10, 'Ramp W+A sai: (%s, %s)' % (s1, th1)
    # Qua watchdog (> 0.35s khong nhan tin hieu) -> TU DONG cat ga = 0!
    s2, th2, st2 = kb.step(0.05, now_mono=t0 + 0.50)
    assert st2 is True and th2 == 0.0, 'Watchdog khong cat ga: (%s, %s)' % (s2, th2)

    # 2. Kiem tra HTTP server thuc te (GET /, POST /api/action, POST /api/keys, GET /api/state, GET /radar.jpg)
    tmp = tempfile.mkdtemp(prefix='sc_kb_web_')
    app = StandaloneKeyboardSenseApp(lidar_source='synthetic', driver_kind='dryrun', vehicle_id='jetracer_kb')
    app.data_root = tmp
    app.start()
    srv = SenseKeyboardWebServer(app, host='127.0.0.1', port=0).start()
    base = 'http://127.0.0.1:%d' % srv.port
    try:
        html = urlopen(base + '/').read().decode('utf-8')
        assert 'WASD' in html and '/api/keys' in html

        def _post(ep, obj):
            req = Request(base + ep, data=json.dumps(obj).encode('utf-8'), headers={'Content-Type': 'application/json'})
            return json.loads(urlopen(req).read().decode('utf-8'))

        _post('/api/action', {'action': 'arm'})
        _post('/api/action', {'action': 'start_rec'})
        _post('/api/keys', {'w': True, 'd': True, 'a': False, 's': False, 'shift': False})
        time.sleep(0.35)
        st = json.loads(urlopen(base + '/api/state').read().decode('utf-8'))
        assert st['armed'] is True and st['recording'] is True
        assert st['steer'] > 0.2 and st['throttle'] > 0.1
        jpg = urlopen(base + '/radar.jpg').read()
        assert len(jpg) > 500

        _post('/api/action', {'action': 'estop'})
        _post('/api/action', {'action': 'stop_rec'})
        st2 = json.loads(urlopen(base + '/api/state').read().decode('utf-8'))
        assert st2['armed'] is False and st2['recording'] is False
        sessions = inspect_lidar_dataset.find_sessions(tmp)
        assert len(sessions) == 1
    finally:
        srv.stop()
        app.close()
        shutil.rmtree(tmp, ignore_errors=True)
    print('[OK] test_keyboard_wasd_ramp_and_web_server (WASD ramp + watchdog + HTTP + record)')


def test_sparse_recon_and_manhattan_odom():
    # 1. Test sua lo thua Poisson (1-2 bin) + mat tia goc liec tuong phai + chan sector mat goi ben trai
    r = np.full(180, 1.35, dtype=np.float32)
    v = np.ones(180, dtype=np.uint8)
    ang = canonical_angles_deg(180)
    # Tuong ben trai (+45..+90) cach 0.36m, tuong phai (-90..-40) cach 0.36m
    for i, a in enumerate(ang):
        if 35.0 <= a <= 115.0:
            r[i] = min(1.35, 0.36 / max(0.2, math.sin(math.radians(a))))
        elif -115.0 <= a <= -35.0:
            r[i] = min(1.35, 0.36 / max(0.2, abs(math.sin(math.radians(a)))))
    # Tao lo thua 1 bin trong tuong trai & mat tia goc liec (-38..-16 deg) & mat sector lon (+60..+110 deg)
    v[(ang == 50.0) | (ang == -50.0)] = 0
    v[(ang >= -38.0) & (ang <= -16.0)] = 0
    v[(ang >= 60.0) & (ang <= 110.0)] = 0

    recon_r, recon_m = reconstruct_sparse_scan(r, v, max_range_m=4.0)
    # Khong co bat ky bin nao bi phong thanh khe gia 4.0m tai tuong ben hoac goc liec!
    assert float(recon_r[ang == 50.0][0]) < 0.65, 'Lo 1-bin chua duoc noi suy'
    assert float(np.max(recon_r[(ang >= -38.0) & (ang <= -16.0)])) < 1.50, 'Goc liec bi tao khe gia 4.0m'
    assert float(np.max(recon_r[(ang >= 60.0) & (ang <= 110.0)])) < 0.85, 'Sector mat goi tao khe gia 4.0m'

    # 2. Test FTG v2 khong bi keo vao tuong ben khi mat tia goc liec + mat sector
    nav = LidarGapNavigator()
    out = nav.step(r, v, dt=0.128, sim_t=0.128, odom=None, odom_valid=False)
    assert abs(out['target_deg']) < 20.0, 'FTG v2 bi lech vao tuong gia: target=%s' % out['target_deg']
    assert out['odom_source'] == 'scan_match'

    # 3. Test Manhattan 4-fold wall-angle lock tren hanh lang vuong goc
    sm = LidarScanMatcher2D()
    sm.update(recon_r, recon_m, 0.0, 0.25, 0.128)
    sm.update(recon_r, recon_m, 0.0, 0.25, 0.128)
    assert sm.travel_dist_m > 0.01 and abs(sm.yaw) < 0.08

    # 4. Test chieu Tuong Ao khoa nhanh cut len mang tia 180
    nav_vw = LidarGapNavigator()
    nav_vw.est_pose = (0.0, 0.0, 0.0)
    nav_vw.virtual_walls = [(0.50, -0.40, 0.50, 0.40)]
    open_r = np.full(180, 3.0, dtype=np.float32)
    proj = nav_vw._project_virtual_walls(open_r)
    assert float(proj[90]) < 0.55 and float(proj[135]) > 2.5, 'Tuong Ao khong chan dung tia phia truoc!'

    # 5. Test nap & suy luan ONNX da train Buoc 3 (sense_lidar_cnn1d_tiny.onnx) bang cv2.dnn
    onnx_p = os.path.join(ROOT, 'models', 'sense_lidar_cnn1d_tiny.onnx')
    if os.path.isfile(onnx_p):
        nav_nn = LidarGapNavigator()
        assert nav_nn.load_onnx_policy(onnx_p) is True
        o_nn = nav_nn.step(r, v, dt=0.128, sim_t=0.128, odom=None, odom_valid=False)
        assert o_nn['mode'] == 'ONNX_POLICY', 'Sai che do ONNX: %s' % o_nn['mode']
        assert -1.0 <= o_nn['steer'] <= 1.0 and o_nn['throttle'] > 0.0
    print('[OK] test_sparse_recon_and_manhattan_odom (Poisson + Grazing + ScanMatch + VirtualWall + ONNX)')


def main():
    test_minpool_and_udp()
    test_pure_pyserial_rplidar_parser()
    test_express_scan_capsule84_and_fallback()
    test_lidar_gap_navigator()
    test_sparse_recon_and_manhattan_odom()
    test_cli_calib_collect_inspect()
    test_unified_two_tab_ui()
    test_auto_scan_cadence_with_slow_radar_and_scan_loss()
    test_keyboard_wasd_ramp_and_web_server()
    print('\n=== TAT CA 9/9 TEST BAI 2 SENSE & GIAO DIEN 2 TAB + EXPRESS 0x82 + WASD PASS 100%! ===')
    return 0


if __name__ == '__main__':
    sys.exit(main())
