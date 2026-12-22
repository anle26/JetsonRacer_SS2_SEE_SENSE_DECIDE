#!/usr/bin/env bash
# Luu map SLAM `/map` ra `data/sense_maps/<ten_map>.pgm` & `.yaml`
#   bash scripts/save_slam_map.sh saban_sense_base
set -euo pipefail

MAP_NAME="${1:-saban_sense_base}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(dirname "$SCRIPT_DIR")"
MAPS_DIR="$REPO_DIR/data/sense_maps"

mkdir -p "$MAPS_DIR"

set +u
source /opt/ros/melodic/setup.bash
if [ -f "$HOME/catkin_ws/devel/setup.bash" ]; then
    source "$HOME/catkin_ws/devel/setup.bash"
fi
set -u

rosrun map_server map_saver -f "$MAPS_DIR/$MAP_NAME"
ls -lh "$MAPS_DIR/${MAP_NAME}".*
