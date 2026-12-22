#!/usr/bin/env bash
# Khoi chay cau noi ROS Melodic (/scan, /odom, /cmd_vel) <-> UDP Python 3.6 tren Jetson Nano.
#   bash scripts/start_lidar_bridge.sh --kill-gscam
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"

set +u
source /opt/ros/melodic/setup.bash
if [ -f "$HOME/catkin_ws/devel/setup.bash" ]; then
    source "$HOME/catkin_ws/devel/setup.bash"
fi
set -u

KILL_GSCAM=0
EXTRA_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--kill-gscam" ]; then
        KILL_GSCAM=1
    else
        EXTRA_ARGS+=("$arg")
    fi
done

if [ "$KILL_GSCAM" -eq 1 ]; then
    echo "[INFO] Tat /gscam (Bai 2 SENSE chi dung LiDAR)..."
    rosnode kill /gscam 2>/dev/null || true
fi

rostopic list | grep -E "^/(scan|odom|odom_ekf|map|cmd_vel)$" || echo "[WARN] Chua thay /scan — hay chay roslaunch jetracer slam.launch truoc!"
exec python "$REPO_DIR/tools/ros_lidar_bridge.py" "${EXTRA_ARGS[@]}"
