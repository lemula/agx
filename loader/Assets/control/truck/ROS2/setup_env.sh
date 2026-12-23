#!/usr/bin/env bash
# Source this file from bash. Keep generated build products outside Unity's asset import.
TRUCK_CONTROL_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/jazzy/setup.bash
TRUCK_ROS_PREFIX="$TRUCK_CONTROL_ROOT/ROS2/.deps/opt/ros/jazzy"
export AMENT_PREFIX_PATH="$TRUCK_ROS_PREFIX:${AMENT_PREFIX_PATH:-}"
export LD_LIBRARY_PATH="$TRUCK_ROS_PREFIX/lib:$TRUCK_ROS_PREFIX/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$TRUCK_ROS_PREFIX/lib/python3.12/site-packages:${PYTHONPATH:-}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-44}"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$TRUCK_CONTROL_ROOT/ROS2/.logs}"
if [[ -f "$TRUCK_CONTROL_ROOT/ROS2/.install/setup.bash" ]]; then
  source "$TRUCK_CONTROL_ROOT/ROS2/.install/setup.bash"
fi
export PYTHONDONTWRITEBYTECODE=1
export TRUCK_CONTROL_ROOT
