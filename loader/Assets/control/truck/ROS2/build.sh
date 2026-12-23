#!/usr/bin/env bash
set -e
source "$(dirname -- "$0")/setup_env.sh"
colcon --log-base "$TRUCK_CONTROL_ROOT/ROS2/.build_logs" build \
  --base-paths "$TRUCK_CONTROL_ROOT/ROS2/src" \
  --build-base "$TRUCK_CONTROL_ROOT/ROS2/.build" \
  --install-base "$TRUCK_CONTROL_ROOT/ROS2/.install" --symlink-install \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
