#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kiem tra & hieu chuan LiDAR 2D (tim `angle_offset_deg`, do nhieu cho gia lap 2D).

Chay tren Jetson Nano (hoac test `--source synthetic` tren PC):
    python3 tools/check_lidar_calib.py --source udp --diff-calibrate --known-dist 0.50 --thin-test --vehicle-id jetracer_01 --save-config
    python3 tools/check_lidar_calib.py --source udp --calibrate-front --known-dist 0.50 --thin-test --vehicle-id jetracer_01 --save-config

Luu ket qua vao `configs/sense_tuned.json` (khong bi ghi de khi `git pull`)!
Python 3.6 compatible.
"""

from __future__ import print_function

import argparse
import math
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from smart_city.lidar_io import (  # noqa: E402
    build_lidar_source,
    canonical_angles_deg,
    compute_sector_stats,
    load_sense_config,
    render_ascii_radar,
    resample_frame,
    save_sense_config,
)


def _wrap_deg(deg):
    return ((float(deg) + 180.0) % 360.0) - 180.0


def collect_samples(source, seconds=4.0, min_samples=12, wait_timeout=3.5):
    frames = []
    last_seq = None
    t0 = time.monotonic()
    first_deadline = t0 + max(1.0, float(wait_timeout))
    while True:
        fr, seq = source.read(wait_s=0.15, last_seq=last_seq)
        now = time.monotonic()
        if fr is not None and seq != last_seq:
            frames.append(fr)
            last_seq = seq
            if len(frames) == 1:
                t0 = now
        elif not frames and now >= first_deadline:
            break
        if frames and (now - t0) >= float(seconds) and len(frames) >= int(min_samples):
            break
        if frames and (now - t0) >= float(seconds) + 3.0:
            break
    return frames


def analyze_sensor_profile(frames, min_range_m=0.12, max_range_m=4.0,
                           angle_offset_deg=0.0, invert_angle=False):
    n = len(frames)
    ts_m = np.array([f.ts_mono for f in frames], dtype=np.float64)
    dts = np.diff(ts_m) if n >= 2 else np.array([0.1], dtype=np.float64)
    dts = dts[dts > 1e-4]
    avg_hz = float(1.0 / np.mean(dts)) if dts.size > 0 else 0.0
    p95_dt_ms = float(np.percentile(dts, 95) * 1000.0) if dts.size > 0 else 0.0

    raw_counts = np.array([f.ranges.size for f in frames], dtype=np.int32)
    raw_valid_ratios = []
    r360_list, v360_list, r180_list, v180_list = [], [], [], []
    for fr in frames:
        m = fr.raw_valid_mask(min_range_m=min_range_m, max_range_m=max_range_m)
        raw_valid_ratios.append(float(np.mean(m)) if fr.ranges.size > 0 else 0.0)
        r3, v3 = resample_frame(
            fr, n_beams=360, min_range_m=min_range_m, max_range_m=max_range_m,
            angle_offset_deg=angle_offset_deg, invert_angle=invert_angle,
        )
        r1, v1 = resample_frame(
            fr, n_beams=180, min_range_m=min_range_m, max_range_m=max_range_m,
            angle_offset_deg=angle_offset_deg, invert_angle=invert_angle,
        )
        r360_list.append(r3)
        v360_list.append(v3)
        r180_list.append(r1)
        v180_list.append(v1)

    r360 = np.stack(r360_list, axis=0)
    v360 = np.stack(v360_list, axis=0)
    r180 = np.stack(r180_list, axis=0)
    v180 = np.stack(v180_list, axis=0)

    stable_stds = []
    for b in range(360):
        vb = v360[:, b] > 0
        if int(vb.sum()) >= max(5, int(0.8 * n)):
            sd = float(np.std(r360[vb, b]))
            if sd < 0.15:
                stable_stds.append(sd)

    med_r360 = np.full(360, float(max_range_m), dtype=np.float32)
    med_v360 = np.zeros(360, dtype=np.uint8)
    for b in range(360):
        vb = v360[:, b] > 0
        if int(vb.sum()) >= max(2, int(0.3 * n)):
            med_r360[b] = float(np.median(r360[vb, b]))
            med_v360[b] = 1

    med_r180 = np.full(180, float(max_range_m), dtype=np.float32)
    med_v180 = np.zeros(180, dtype=np.uint8)
    for b in range(180):
        vb = v180[:, b] > 0
        if int(vb.sum()) >= max(2, int(0.3 * n)):
            med_r180[b] = float(np.median(r180[vb, b]))
            med_v180[b] = 1

    return {
        'n_scans': n,
        'measured_hz': round(avg_hz, 2),
        'p95_dt_ms': round(p95_dt_ms, 1),
        'raw_beam_min': int(raw_counts.min()),
        'raw_beam_max': int(raw_counts.max()),
        'raw_beam_median': int(np.median(raw_counts)),
        'raw_angle_min_deg': round(math.degrees(frames[-1].angle_min), 2),
        'raw_angle_max_deg': round(math.degrees(frames[-1].angle_max), 2),
        'raw_angle_inc_deg': round(math.degrees(frames[-1].angle_increment), 4),
        'dropout_rate': round(float(1.0 - np.mean(raw_valid_ratios)), 4),
        'range_noise_std_m': round(float(np.median(stable_stds)) if stable_stds else 0.015, 4),
        'odom_ok_rate': round(float(np.mean([1.0 if f.odom_valid else 0.0 for f in frames])), 3),
        'med_r360': med_r360, 'med_v360': med_v360,
        'med_r180': med_r180, 'med_v180': med_v180,
    }


def _summarize_cluster(cluster_idx, med_r360):
    ang = canonical_angles_deg(360)
    rads = np.deg2rad(ang[cluster_idx])
    mean_ang = math.degrees(math.atan2(float(np.mean(np.sin(rads))), float(np.mean(np.cos(rads)))))
    mean_dist = float(np.median(med_r360[cluster_idx]))
    span_deg = float(len(cluster_idx))
    width_m = 2.0 * mean_dist * math.sin(math.radians(span_deg * 0.5))
    return {
        'angle_deg': round(_wrap_deg(mean_ang), 2),
        'dist_m': round(mean_dist, 4),
        'min_dist_m': round(float(np.min(med_r360[cluster_idx])), 4),
        'n_rays_360': len(cluster_idx),
        'approx_width_m': round(width_m, 3),
    }


def detect_closest_cluster(med_r360, med_v360, search_max_m=1.20, known_dist_m=None):
    ok = (med_v360 > 0) & (med_r360 <= float(search_max_m))
    if not np.any(ok):
        return None
    if known_dist_m is not None:
        win = ok & (np.abs(med_r360 - float(known_dist_m)) <= 0.12)
        if np.any(win):
            ok = win
    idx_min = int(np.argmin(np.where(ok, med_r360, 99.0)))
    r_min = float(med_r360[idx_min])
    cluster_idx = [idx_min]
    for step in (-1, 1):
        cur = idx_min
        for _ in range(30):
            nxt = (cur + step) % 360
            if med_v360[nxt] > 0 and abs(float(med_r360[nxt]) - r_min) <= 0.06:
                cluster_idx.append(nxt)
                cur = nxt
            else:
                break
    return _summarize_cluster(sorted(set(cluster_idx)), med_r360)


def detect_added_object_cluster(bg_r360, bg_v360, fg_r360, fg_v360,
                                min_drop_m=0.10, search_max_m=1.50):
    bg_eff = np.where(bg_v360 > 0, bg_r360, 4.0)
    added = (fg_v360 > 0) & (fg_r360 <= float(search_max_m)) & ((bg_eff - fg_r360) >= float(min_drop_m))
    if not np.any(added):
        return None
    idxs = np.flatnonzero(added)
    idx_set = set(int(i) for i in idxs)
    visited = set()
    best_comp = []
    for start in idxs:
        s = int(start)
        if s in visited:
            continue
        comp = [s]
        visited.add(s)
        for step in (-1, 1):
            cur = s
            for _ in range(60):
                nxt = (cur + step) % 360
                if nxt in idx_set and nxt not in visited:
                    visited.add(nxt)
                    comp.append(nxt)
                    cur = nxt
                else:
                    break
        if len(comp) > len(best_comp):
            best_comp = comp
    return _summarize_cluster(sorted(best_comp), fg_r360) if best_comp else None


def main(argv=None):
    ap = argparse.ArgumentParser(description='Kiem tra & hieu chuan LiDAR 2D cho Bai 2 - SENSE')
    ap.add_argument('--config', default=None)
    ap.add_argument('--save-to', default=None, help='File luu calib (mac dinh configs/sense_tuned.json)')
    ap.add_argument('--source', choices=['udp', 'rospy', 'serial', 'synthetic'], default=None)
    ap.add_argument('--port', type=int, default=None)
    ap.add_argument('--seconds', type=float, default=4.0)
    ap.add_argument('--vehicle-id', default='jetracer_01')
    ap.add_argument('--calibrate-front', action='store_true')
    ap.add_argument('--diff-calibrate', action='store_true')
    ap.add_argument('--known-dist', type=float, default=None)
    ap.add_argument('--search-max', type=float, default=1.20)
    ap.add_argument('--thin-test', action='store_true')
    ap.add_argument('--save-config', action='store_true')
    ap.add_argument('--no-radar', action='store_true')
    ap.add_argument('--sim-offset-deg', type=float, default=0.0)
    args = ap.parse_args(argv)

    cfg = load_sense_config(args.config)
    lcfg = cfg.get('lidar', {})
    src_kind = args.source or lcfg.get('source', 'udp')

    extra_kw = {}
    if args.port is not None:
        extra_kw['port'] = args.port
    if src_kind == 'synthetic':
        extra_kw['sim_angle_offset_deg'] = args.sim_offset_deg
        if args.calibrate_front:
            extra_kw['front_box_dist_m'] = args.known_dist if args.known_dist is not None else 0.50

    print('=' * 68)
    print('KIEM TRA & HIEU CHUAN LIDAR 2D — BAI 2 SENSE (%s)' % src_kind.upper())
    print('=' * 68)
    source = build_lidar_source(src_kind, cfg=cfg, **extra_kw)
    source.start()
    bg_frames = []
    try:
        if args.diff_calibrate:
            print('>>> BUOC A (TRU NEN): Giu truoc mui xe TRONG, dang quet nen 2.5s...')
            bg_frames = collect_samples(source, seconds=2.5, min_samples=8, wait_timeout=4.0)
            if bg_frames:
                try:
                    raw_input('>>> BUOC B: Dat hop/ban tay chinh giua TRUOC MUI XE roi nhan ENTER...')
                except NameError:
                    input('>>> BUOC B: Dat hop/ban tay chinh giua TRUOC MUI XE roi nhan ENTER...')
        print('Dang thu du lieu LiDAR trong %.1f giay...' % args.seconds)
        frames = collect_samples(source, seconds=args.seconds, min_samples=10, wait_timeout=4.0)
    finally:
        source.stop()

    if not frames:
        print('[FAIL] Khong nhan duoc ban quet LiDAR! Hay chay `bash scripts/start_lidar_bridge.sh` truoc.')
        return 2

    cur_off = float(lcfg.get('angle_offset_deg', 0.0))
    inv_ang = bool(lcfg.get('invert_angle', False))
    rmin = float(lcfg.get('min_range_m', 0.12))
    rmax = float(lcfg.get('max_range_m', 4.0))
    do_calib = bool(args.calibrate_front or args.diff_calibrate)

    prof = analyze_sensor_profile(
        frames, min_range_m=rmin, max_range_m=rmax,
        angle_offset_deg=(0.0 if do_calib else cur_off), invert_angle=inv_ang,
    )
    print('[1] THONG SO CAM BIEN: %d scans | %.2f Hz | beams=%d | dropout=%.2f%% | sigma_r=%.1f mm | odom=%.0f%%' % (
        prof['n_scans'], prof['measured_hz'], prof['raw_beam_median'],
        prof['dropout_rate'] * 100.0, prof['range_noise_std_m'] * 1000.0, prof['odom_ok_rate'] * 100.0,
    ))

    new_offset = cur_off
    range_bias = float(cfg.get('sensor_profile', {}).get('range_bias_m', 0.0))
    if do_calib:
        if args.diff_calibrate and bg_frames:
            bg_prof = analyze_sensor_profile(bg_frames, min_range_m=rmin, max_range_m=rmax, angle_offset_deg=0.0, invert_angle=inv_ang)
            cl = detect_added_object_cluster(bg_prof['med_r360'], bg_prof['med_v360'], prof['med_r360'], prof['med_v360'], search_max_m=args.search_max)
        else:
            cl = detect_closest_cluster(prof['med_r360'], prof['med_v360'], search_max_m=args.search_max, known_dist_m=args.known_dist)
        if cl is not None:
            new_offset = round(_wrap_deg(-cl['angle_deg']), 2)
            print('[2] CALIB: vat chuan goc=%+.2f deg dist=%.3f m (%d tia) -> angle_offset_deg = %+.2f deg' % (
                cl['angle_deg'], cl['dist_m'], cl['n_rays_360'], new_offset))
            if args.known_dist is not None:
                range_bias = round(cl['dist_m'] - float(args.known_dist), 4)
                print('    Sai so so voi thuoc %.3f m: %+.1f mm' % (float(args.known_dist), range_bias * 1000.0))
            prof = analyze_sensor_profile(frames, min_range_m=rmin, max_range_m=rmax, angle_offset_deg=new_offset, invert_angle=inv_ang)

    st = compute_sector_stats(prof['med_r180'], prof['med_v180'], max_range_m=rmax)
    print('[3] 4 PHIA (offset=%+.2f deg): F=%.3fm | L=%.3fm | R=%.3fm | B=%.3fm' % (
        new_offset if do_calib else cur_off, st['min_front_m'], st['min_left_m'], st['min_right_m'], st['min_back_m']))

    if args.thin_test:
        f360 = compute_sector_stats(prof['med_r360'], prof['med_v360'], max_range_m=rmax)
        print('[4] THIN-TEST: min360=%.3fm vs min180=%.3fm (lech=%.1fmm)' % (
            f360['min_front_m'], st['min_front_m'], abs(f360['min_front_m'] - st['min_front_m']) * 1000.0))

    if not args.no_radar:
        print(render_ascii_radar(prof['med_r180'], prof['med_v180'], width=49, height=21, max_range_m=2.0))

    if args.save_config:
        out_cfg = {
            'lidar': {'angle_offset_deg': float(new_offset)},
            'sensor_profile': {
                'calibrated': True,
                'vehicle_id': str(args.vehicle_id),
                'measured_hz': prof['measured_hz'],
                'raw_beam_count': prof['raw_beam_median'],
                'range_noise_std_m': prof['range_noise_std_m'],
                'dropout_rate': prof['dropout_rate'],
                'range_bias_m': range_bias,
                'calibrated_at': time.strftime('%Y-%m-%d %H:%M:%S'),
            },
        }
        saved = save_sense_config(out_cfg, args.save_to)
        print('[ OK ] Da luu hieu chuan cuc bo vao: %s' % saved)
    return 0


if __name__ == '__main__':
    sys.exit(main())
