#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiem tra chat luong cac session LiDAR da thu (`data/sense_lidar/`).

    python3 tools/inspect_lidar_dataset.py --save-previews

Python 3.6 compatible.
"""

from __future__ import print_function

import argparse
import io
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from smart_city.lidar_io import (  # noqa: E402
    EVENT_TAGS,
    compute_sector_stats,
    load_lidar_session,
    render_radar_bgr,
)


def find_sessions(data_root):
    if not os.path.isdir(data_root):
        return []
    return [
        os.path.join(data_root, name)
        for name in sorted(os.listdir(data_root))
        if os.path.isdir(os.path.join(data_root, name))
        and os.path.isfile(os.path.join(data_root, name, 'scans.npz'))
    ]


def audit_session(session_dir):
    meta, data = load_lidar_session(session_dir)
    r180 = data['ranges_180']
    v180 = data['valid_180']
    ts_m = data['timestamps_mono']
    cmd = data['cmd']
    odom = data['odom']
    odom_v = data['odom_valid']
    etags = data['event_tag']

    n = int(r180.shape[0])
    dur = float(ts_m[-1] - ts_m[0]) if n >= 2 else 0.0
    hz = float((n - 1) / dur) if dur > 1e-3 else 0.0
    valid_ratio = float(np.mean(v180 > 0)) if n > 0 else 0.0
    steer = cmd[:, 2] if n > 0 else np.zeros((0,), dtype=np.float32)
    thr = cmd[:, 3] if n > 0 else np.zeros((0,), dtype=np.float32)
    stationary_ratio = float(np.mean(np.abs(thr) < 0.03)) if n > 0 else 1.0
    left_r = float(np.mean(steer < -0.25)) if n > 0 else 0.0
    right_r = float(np.mean(steer > 0.25)) if n > 0 else 0.0

    min_fronts = [compute_sector_stats(r180[i], v180[i])['min_front_m'] for i in range(n)]
    min_f_abs = float(np.min(min_fronts)) if min_fronts else 0.0

    odom_dist = 0.0
    if n >= 2 and float(np.mean(odom_v > 0)) > 0.5:
        step_d = np.hypot(np.diff(odom[:, 0]), np.diff(odom[:, 1]))
        odom_dist = float(np.sum(step_d[step_d < 0.5]))

    warnings = []
    if n < 20:
        warnings.append('qua_it_mau(<20)')
    if hz < 4.5 and n >= 10:
        warnings.append('hz_thap(%.1f)' % hz)
    if valid_ratio < 0.80 and n > 0:
        warnings.append('dropout_cao(valid=%.0f%%)' % (valid_ratio * 100.0))
    if stationary_ratio > 0.45 and meta.get('scenario', '') != 'calib':
        warnings.append('dung_yen_nhieu(%.0f%%)' % (stationary_ratio * 100.0))

    return {
        'session': os.path.basename(session_dir),
        'n_samples': n,
        'duration_s': round(dur, 1),
        'hz': round(hz, 2),
        'valid_pct': round(valid_ratio * 100.0, 1),
        'stationary_pct': round(stationary_ratio * 100.0, 1),
        'turn_left_pct': round(left_r * 100.0, 1),
        'turn_right_pct': round(right_r * 100.0, 1),
        'min_front_abs_m': round(min_f_abs, 3),
        'odom_dist_m': round(odom_dist, 2),
        'has_rosbag': os.path.isfile(os.path.join(session_dir, 'session.bag')),
        'event_tags': dict((name, int(np.sum(etags == code))) for code, name in EVENT_TAGS.items() if int(np.sum(etags == code)) > 0),
        'warnings': warnings,
    }


def save_session_preview(session_dir):
    import cv2

    _meta, data = load_lidar_session(session_dir)
    r360, v360, cmd = data['ranges_360'], data['valid_360'], data['cmd']
    n = int(r360.shape[0])
    if n == 0:
        return None
    mid = n // 2
    img = render_radar_bgr(
        r360[mid], v360[mid], size=320, max_range_m=2.5,
        steer_cmd=float(cmd[mid, 2]), throttle_cmd=float(cmd[mid, 3]),
        status_lines=[os.path.basename(session_dir)[:32], 'Sample %d/%d' % (mid, n)],
    )
    out_p = os.path.join(session_dir, 'preview.png')
    cv2.imwrite(out_p, img)
    return out_p


def main(argv=None):
    ap = argparse.ArgumentParser(description='Audit dataset LiDAR trong data/sense_lidar/')
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'sense_lidar'))
    ap.add_argument('--save-previews', action='store_true')
    args = ap.parse_args(argv)

    sessions = find_sessions(args.data)
    if not sessions:
        print('Chua co session LiDAR nao trong: %s' % args.data)
        return 0
    rows = []
    print('%-34s %6s %6s %5s %6s %5s %5s %6s %5s  %s' % (
        'SESSION', 'N', 'DUR(s)', 'HZ', 'VAL%', 'STN%', 'L/R%', 'MIN_F', 'BAG', 'WARNINGS'))
    print('-' * 102)
    for sd in sessions:
        info = audit_session(sd)
        rows.append(info)
        print('%-34s %6d %6.1f %5.1f %5.1f%% %4.0f%% %2.0f/%2.0f %5.2fm %5s  %s' % (
            info['session'][:34], info['n_samples'], info['duration_s'], info['hz'],
            info['valid_pct'], info['stationary_pct'], info['turn_left_pct'], info['turn_right_pct'],
            info['min_front_abs_m'], 'YES' if info['has_rosbag'] else 'no',
            ', '.join(info['warnings']) if info['warnings'] else 'OK',
        ))
        if args.save_previews:
            save_session_preview(sd)
    rep = os.path.join(args.data, 'dataset_audit.json')
    with io.open(rep, 'w', encoding='utf-8') as fh:
        fh.write(json.dumps({'sessions': rows}, ensure_ascii=False, indent=2) + '\n')
    print('Da luu bao cao: %s' % rep)
    return 0


if __name__ == '__main__':
    sys.exit(main())
