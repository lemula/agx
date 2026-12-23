#!/usr/bin/env bash
set -e
TRUCK_ROS_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
mkdir -p "$TRUCK_ROS_DIR/.downloads" "$TRUCK_ROS_DIR/.deps"
cd "$TRUCK_ROS_DIR/.downloads"
apt-get download nlohmann-json3-dev ros-jazzy-behaviortree-cpp ros-jazzy-bond \
  ros-jazzy-bondcpp ros-jazzy-nav2-behavior-tree ros-jazzy-nav2-common \
  ros-jazzy-nav2-core ros-jazzy-nav2-costmap-2d ros-jazzy-nav2-planner \
  ros-jazzy-nav2-smac-planner ros-jazzy-nav2-util ros-jazzy-nav2-voxel-grid \
  ros-jazzy-ompl ros-jazzy-py-trees ros-jazzy-smclib
for package in ./*.deb; do
  dpkg-deb -x "$package" "$TRUCK_ROS_DIR/.deps"
done
