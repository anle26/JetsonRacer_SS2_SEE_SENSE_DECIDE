#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Cong cu CLI thu du lieu LiDAR 2D (+ tuy chon rosbag & map_saver) trong repo deploy Jetson.

    python3 tools/collect_lidar_data.py --source udp --vehicle-id jetracer_01 --scenario clean --rosbag --seconds 90
    python3 tools/collect_lidar_data.py --save-map saban_sense_base

Python 3.6 compatible.
"""

from __future__ import print_function

import argparse
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from smart_city.lidar_io import (  # noqa: E402
    EVENT_TAG_BY_NAME,
    LidarSessionWriter,
    build_lidar_source,
    compute_sector_stats,
    load_sense_config,
    render_ascii_radar,
    resample_frame,
)


def _resolve_dir(p):
    return p if os.path.isabs(p) else os.path.join(ROOT, p)


def save_slam_map(map_name, maps_dir):
    if not os.path.isdir(maps_dir):
        os.makedirs(maps_dir)
    out_p = os.path.join(maps_dir, map_name)
    try:
        rc = subprocess.call(['rosrun', 'map_server', 'map_saver', '-f', out_p])
    except OSError as exc:
        print('[FAIL] Khong goi duoc rosrun: %s' % exc)
        return 2
    if rc == 0 and os.path.isfile(out_p + '.pgm'):
        print('[ OK ] Da luu map SLAM -> %s.pgm & .yaml' % out_p)
        return 0
    print('[FAIL] map_saver loi (rc=%d).' % rc)
    return 1


def main(argv=None):
    ap = argparse.ArgumentParser(description='Thu thap du lieu LiDAR 2D cho Bai 2 - SENSE')
    ap.add_argument('--config', default=None)
    ap.add_argument('--source', choices=['udp', 'rospy', 'serial', 'synthetic'], default=None)
    ap.add_argument('--port', type=int, default=None)
    ap.add_argument('--out', default=None)
    ap.add_argument('--vehicle-id', default='jetracer_01')
    ap.add_argument('--scenario', default='clean')
    ap.add_argument('--event-tag', choices=sorted(EVENT_TAG_BY_NAME.keys()), default='clean')
    ap.add_argument('--layout', default='saban_sense_v1')
    ap.add_argument('--notes', default='')
    ap.add_argument('--seconds', type=float, default=120.0)
    ap.add_argument('--rosbag', action='store_true')
    ap.add_argument('--bag-topics', nargs='+', default=['/scan', '/odom', '/odom_ekf', '/tf', '/cmd_vel'])
    ap.add_argument('--show-radar', action='store_true')
    ap.add_argument('--save-map', default=None)
    args = ap.parse_args(argv)

    cfg = load_sense_config(args.config)
    ccfg = cfg.get('collection', {})
    lcfg = cfg.get('lidar', {})

    if args.save_map:
        return save_slam_map(args.save_map, _resolve_dir(ccfg.get('maps_dir', 'data/sense_maps')))

    out_root = _resolve_dir(args.out or ccfg.get('out_dir', 'data/sense_lidar'))
    src_kind = args.source or lcfg.get('source', 'udp')
    extra_kw = {'port': args.port} if args.port is not None else {}

    source = build_lidar_source(src_kind, cfg=cfg, **extra_kw)
    source.start()
    writer = LidarSessionWriter(
        out_root=out_root, scenario=args.scenario, vehicle_id=args.vehicle_id, lidar_cfg=lcfg,
        metadata={
            'source_backend': src_kind, 'track_layout': args.layout, 'notes': args.notes,
            'sensor_profile': cfg.get('sensor_profile', {}),
            'vehicle_geometry': cfg.get('vehicle_geometry', {}),
        },
    )

    bag_proc = None
    bag_file = ''
    if args.rosbag:
        bag_file = os.path.join(writer.session_dir, 'session.bag')
        try:
            bag_proc = subprocess.Popen(
                ['rosbag', 'record', '-O', bag_file] + list(args.bag_topics),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            print('[ROSBAG] Ghi song song -> %s' % bag_file)
        except OSError:
            bag_proc = None

    print('[SENSE] Dang thu %s (%s) -> %s (Ctrl+C de dung)' % (args.scenario, src_kind, writer.session_dir))
    max_lin = max(0.05, float(ccfg.get('max_linear_vel_mps', 0.45)))
    max_ang = max(0.20, float(ccfg.get('max_angular_vel_radps', 2.2)))
    angle_off = float(lcfg.get('angle_offset_deg', 0.0))
    inv_ang = bool(lcfg.get('invert_angle', False))
    rmin = float(lcfg.get('min_range_m', 0.12))
    rmax = float(lcfg.get('max_range_m', 4.0))

    last_seq = None
    t_start = time.monotonic()
    last_print = t_start
    n_win = 0
    try:
        while True:
            now = time.monotonic()
            if args.seconds > 0 and (now - t_start) >= float(args.seconds):
                break
            fr, seq = source.read(wait_s=0.15, last_seq=last_seq)
            if fr is None or seq == last_seq:
                continue
            last_seq = seq
            thr_n = max(-1.0, min(1.0, float(fr.cmd_vel[0]) / max_lin))
            str_n = max(-1.0, min(1.0, -float(fr.cmd_vel[1]) / max_ang))
            writer.write(fr, str_n, thr_n, str_n, thr_n, args.event_tag)
            n_win += 1
            now2 = time.monotonic()
            if now2 - last_print >= 2.0:
                hz = n_win / max(0.1, now2 - last_print)
                r180, v180 = resample_frame(fr, 180, rmin, rmax, angle_off, inv_ang)
                st = compute_sector_stats(r180, v180, max_range_m=rmax)
                print('[t=%5.1fs] n=%4d | %.1fHz | F=%.2fm L=%.2fm R=%.2fm | odom=%s' % (
                    now2 - t_start, writer.n_written, hz, st['min_front_m'], st['min_left_m'], st['min_right_m'],
                    'OK' if fr.odom_valid else 'NO',
                ))
                if args.show_radar:
                    print(render_ascii_radar(r180, v180, width=41, height=17, max_range_m=2.0))
                sys.stdout.flush()
                last_print = now2
                n_win = 0
    except KeyboardInterrupt:
        print('\n[STOP] Dang luu session...')
    finally:
        if bag_proc is not None and bag_proc.poll() is None:
            try:
                bag_proc.send_signal(signal.SIGINT)
                bag_proc.wait(timeout=4.0)
            except Exception:
                pass
        source.stop()
        extra = {'rosbag_file': os.path.basename(bag_file)} if (bag_file and os.path.isfile(bag_file)) else {}
        sdir = writer.close(extra_metadata=extra)
    print('[ OK ] Da luu %d mau -> %s' % (writer.n_written, sdir))
    return 0


if __name__ == '__main__':
    sys.exit(main())
