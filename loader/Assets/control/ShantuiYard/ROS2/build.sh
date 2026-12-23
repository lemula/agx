#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
source /opt/ros/jazzy/setup.bash
export PYTHONDONTWRITEBYTECODE=1
export MAKEFLAGS=-j4
colcon --log-base .build_logs build --base-paths src --build-base .build --install-base .install \
  --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3 "$@"
