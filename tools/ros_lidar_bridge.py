#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Cau noi ROS Melodic <-> Python 3.6 qua UDP localhost cho Bai 2 - SENSE.

Tuong thich CA Python 2.7 (ROS Melodic mac dinh) LAN Python 3.6, KHONG can numpy:
    source /opt/ros/melodic/setup.bash
    source ~/catkin_ws/devel/setup.bash
    python tools/ros_lidar_bridge.py
"""

from __future__ import print_function

import argparse
import math
import socket
import struct
import sys
import threading
import time

UDP_MAGIC = b'JRSL'
UDP_VERSION = 1
UDP_HEADER_FMT = '<4sHHIdfffff5fB3x2fI'
CMD_MAGIC = b'JRCM'
CMD_FMT = '<4sdff'
CMD_SIZE = struct.calcsize(CMD_FMT)


def _quat_to_yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _pack_scan(seq, ts_unix, msg, odom, odom_valid, cmd_vel):
    ranges = list(msg.ranges)
    if len(ranges) > 4096:
        ranges = ranges[:4096]
    n = len(ranges)
    hdr = struct.pack(
        UDP_HEADER_FMT,
        UDP_MAGIC, UDP_VERSION, 0,
        int(seq) & 0xFFFFFFFF, float(ts_unix),
        float(msg.angle_min), float(msg.angle_max), float(msg.angle_increment),
        float(msg.range_min), float(msg.range_max),
        float(odom[0]), float(odom[1]), float(odom[2]),
        float(odom[3]), float(odom[4]),
        1 if odom_valid else 0,
        float(cmd_vel[0]), float(cmd_vel[1]),
        n,
    )
    return hdr + struct.pack('<%df' % n, *ranges)


class RosLidarUdpBridge(object):
    def __init__(self, target_host='127.0.0.1', target_port=5005,
                 cmd_port=5006, scan_topic='/scan',
                 odom_topic='/odom_ekf', odom_fallback='/odom',
                 cmd_vel_topic='/cmd_vel', enable_cmd_vel=True,
                 watchdog_s=0.5):
        self.target = (str(target_host), int(target_port))
        self.cmd_port = int(cmd_port)
        self.scan_topic = scan_topic
        self.odom_topic = odom_topic
        self.odom_fallback = odom_fallback
        self.cmd_vel_topic = cmd_vel_topic
        self.enable_cmd_vel = bool(enable_cmd_vel)
        self.watchdog_s = float(watchdog_s)

        self._lock = threading.Lock()
        self._odom = [0.0, 0.0, 0.0, 0.0, 0.0]
        self._odom_valid = False
        self._odom_primary_seen = False
        self._cmd_vel = [0.0, 0.0]
        self._seq = 0
        self._last_cmd_rx = 0.0
        self._cmd_active = False
        self._stopped = False

        self._tx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._rx_sock = None
        self._pub_cmd = None
        self._last_print = time.time()
        self._print_scans = 0

    def _on_odom_primary(self, msg):
        p = msg.pose.pose.position
        yaw = _quat_to_yaw(msg.pose.pose.orientation)
        tw = msg.twist.twist
        with self._lock:
            self._odom = [p.x, p.y, yaw, tw.linear.x, tw.angular.z]
            self._odom_valid = True
            self._odom_primary_seen = True

    def _on_odom_fallback(self, msg):
        if self._odom_primary_seen:
            return
        p = msg.pose.pose.position
        yaw = _quat_to_yaw(msg.pose.pose.orientation)
        tw = msg.twist.twist
        with self._lock:
            self._odom = [p.x, p.y, yaw, tw.linear.x, tw.angular.z]
            self._odom_valid = True

    def _on_cmd_vel(self, msg):
        with self._lock:
            self._cmd_vel = [msg.linear.x, msg.angular.z]

    def _on_scan(self, msg):
        ts_u = msg.header.stamp.to_sec()
        if ts_u <= 0.0:
            ts_u = time.time()
        with self._lock:
            self._seq += 1
            seq = self._seq
            odom = list(self._odom)
            odom_ok = self._odom_valid
            cmd = list(self._cmd_vel)

        try:
            self._tx_sock.sendto(_pack_scan(seq, ts_u, msg, odom, odom_ok, cmd), self.target)
        except Exception:
            pass

        self._print_scans += 1
        now = time.time()
        if now - self._last_print >= 2.0:
            hz = self._print_scans / max(0.1, now - self._last_print)
            print('[BRIDGE] %s -> %s:%d | %.1f Hz | beams=%d | odom=%s | cmd=(%.2f, %.2f)' % (
                self.scan_topic, self.target[0], self.target[1],
                hz, len(msg.ranges), 'OK' if odom_ok else 'NO', cmd[0], cmd[1],
            ))
            sys.stdout.flush()
            self._last_print = now
            self._print_scans = 0

    def _cmd_loop(self):
        from geometry_msgs.msg import Twist

        self._rx_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._rx_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._rx_sock.bind(('127.0.0.1', self.cmd_port))
        self._rx_sock.settimeout(0.1)
        print('[BRIDGE] San sang nhan /cmd_vel tu Python 3.6 tai UDP 127.0.0.1:%d (watchdog=%.2fs)' % (
            self.cmd_port, self.watchdog_s))
        sys.stdout.flush()
        while not self._stopped:
            try:
                data, _addr = self._rx_sock.recvfrom(256)
                if len(data) >= CMD_SIZE:
                    magic, _ts, lin_x, ang_z = struct.unpack(CMD_FMT, data[:CMD_SIZE])
                    if magic == CMD_MAGIC and self._pub_cmd is not None:
                        tw = Twist()
                        tw.linear.x = float(lin_x)
                        tw.angular.z = float(ang_z)
                        self._pub_cmd.publish(tw)
                        self._last_cmd_rx = time.time()
                        self._cmd_active = True
            except socket.timeout:
                if self._cmd_active and (time.time() - self._last_cmd_rx) > self.watchdog_s:
                    if self._pub_cmd is not None:
                        self._pub_cmd.publish(Twist())
                    self._cmd_active = False
            except Exception:
                if self._stopped:
                    break

    def run(self):
        import rospy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import LaserScan

        rospy.init_node('sense_lidar_udp_bridge', anonymous=True)
        rospy.Subscriber(self.scan_topic, LaserScan, self._on_scan, queue_size=2)
        rospy.Subscriber(self.odom_topic, Odometry, self._on_odom_primary, queue_size=5)
        if self.odom_fallback and self.odom_fallback != self.odom_topic:
            rospy.Subscriber(self.odom_fallback, Odometry, self._on_odom_fallback, queue_size=5)
        rospy.Subscriber(self.cmd_vel_topic, Twist, self._on_cmd_vel, queue_size=5)

        if self.enable_cmd_vel:
            self._pub_cmd = rospy.Publisher(self.cmd_vel_topic, Twist, queue_size=1)
            t = threading.Thread(target=self._cmd_loop)
            t.daemon = True
            t.start()

        print('[BRIDGE] Dang chay ROS -> UDP bridge (%s -> %s:%d)... Nhan Ctrl+C de dung.' % (
            self.scan_topic, self.target[0], self.target[1]))
        sys.stdout.flush()
        try:
            rospy.spin()
        finally:
            self._stopped = True
            if self._pub_cmd is not None:
                try:
                    self._pub_cmd.publish(Twist())
                except Exception:
                    pass
            try:
                self._tx_sock.close()
            except Exception:
                pass
            if self._rx_sock is not None:
                try:
                    self._rx_sock.close()
                except Exception:
                    pass


def main(argv=None):
    ap = argparse.ArgumentParser(description='Cau noi ROS Melodic (/scan, /odom, /cmd_vel) <-> UDP Python 3.6')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=5005)
    ap.add_argument('--cmd-port', type=int, default=5006)
    ap.add_argument('--scan-topic', default='/scan')
    ap.add_argument('--odom-topic', default='/odom_ekf')
    ap.add_argument('--odom-fallback', default='/odom')
    ap.add_argument('--cmd-vel-topic', default='/cmd_vel')
    ap.add_argument('--no-cmd-vel', action='store_true')
    args = ap.parse_args(argv)

    RosLidarUdpBridge(
        target_host=args.host, target_port=args.port, cmd_port=args.cmd_port,
        scan_topic=args.scan_topic, odom_topic=args.odom_topic,
        odom_fallback=args.odom_fallback, cmd_vel_topic=args.cmd_vel_topic,
        enable_cmd_vel=not args.no_cmd_vel,
    ).run()
    return 0


if __name__ == '__main__':
    sys.exit(main())
