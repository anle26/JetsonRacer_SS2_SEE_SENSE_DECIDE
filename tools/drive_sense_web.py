#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Chay trang Web dieu khien xe bang BAN PHIM (WASD / Mui ten) + Radar LiDAR + Thu Data.

Cach dung tren Jetson Nano (khong can mo Jupyter, khong can tay cam, khong dinh nguoi vao LiDAR!):
    python3 tools/drive_sense_web.py --port 8770

Sau do mo trinh duyet tren laptop tai dia chi in ra (vd http://192.168.137.XXX:8770).
Test nhanh tren PC Windows (khong can xe):
    python tools/drive_sense_web.py --source synthetic --driver dryrun --port 8770

Python 3.6 compatible.
"""

from __future__ import print_function

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src'))

from smart_city.sense_web_drive import SenseKeyboardWebServer, StandaloneKeyboardSenseApp  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description='Dieu khien xe JetRacer bang ban phim WASD & thu data LiDAR')
    ap.add_argument('--source', choices=['serial', 'udp', 'rospy', 'synthetic'], default='serial')
    ap.add_argument('--driver', choices=['nvidia', 'dryrun', 'ros'], default='nvidia')
    ap.add_argument('--vehicle-id', default='jetracer_01')
    ap.add_argument('--port', type=int, default=8770)
    ap.add_argument('--config', default=None)
    args = ap.parse_args(argv)

    app = StandaloneKeyboardSenseApp(
        lidar_source=args.source, driver_kind=args.driver,
        vehicle_id=args.vehicle_id, config_path=args.config,
    )
    app.start()
    srv = SenseKeyboardWebServer(app, host='0.0.0.0', port=args.port).start()
    print('=' * 68)
    print('SENSE KEYBOARD (WASD) COLLECTOR DA SAN SANG!')
    print('  Mo trinh duyet tai : %s' % srv.url)
    print('  (Hoac localhost)   : http://127.0.0.1:%d' % srv.port)
    print('  Phim lai           : W/A/S/D (hoac Mui ten), Shift=cham, SPACE=DUNG, R=Ghi, 1-5=Tag')
    print('  Nhan Ctrl+C trong Terminal nay de tat an toan.')
    print('=' * 68)
    sys.stdout.flush()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print('\n[STOP] Dang dung xe va luu du lieu...')
    finally:
        srv.stop()
        app.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
