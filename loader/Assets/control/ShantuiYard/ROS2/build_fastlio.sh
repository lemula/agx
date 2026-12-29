#!/usr/bin/env bash
# Build an external ROS 2 FAST_LIO checkout, without changing or vendoring it.
# Usage: bash build_fastlio.sh /path/to/FAST_LIO
set -eo pipefail
source /opt/ros/jazzy/setup.bash
yard="$(cd "$(dirname "$0")" && pwd)"
src="${1:-${FAST_LIO_SOURCE:-$HOME/workspace/truck_ws/src/FAST_LIO}}"
if [[ ! -r "$src/src/laserMapping.cpp" || ! -r "$src/include/ikd-Tree/ikd_Tree.cpp" ]]; then
    echo "Supply a ROS 2 FAST_LIO checkout with ikd-Tree initialized" >&2
    exit 2
fi
work="$(mktemp -d /tmp/shantui-fastlio.XXXXXXXX)"
echo "Building FAST-LIO2 in $work"
mkdir "$work/fast_lio"
cp -RL "$src"/{CMakeLists.txt,package.xml,src,include,msg,config,launch,rviz} "$work/fast_lio/"
cd "$work"
if ! grep -q 'rclcpp' fast_lio/CMakeLists.txt || ! grep -q 'kf.update_iterated_dyn_share_modified' fast_lio/src/laserMapping.cpp; then
    echo "Expected the ROS 2 implementation of FAST-LIO2" >&2
    exit 2
fi
# Isolate debug logs in each process's cwd. Protect ROS callback buffers when
# running a multi-threaded fork and allow replay to queue startup IMU samples.
sed -i '/-DROOT_DIR=/s/${CMAKE_CURRENT_SOURCE_DIR}\//.\//g' fast_lio/CMakeLists.txt
sed -i -e '/^bool sync_packages(MeasureGroup \&meas)/{n; a\    std::lock_guard<std::mutex> replay_guard(mtx_buffer);
}' -e 's/imu_topic, 10, imu_cbk/imu_topic, 100, imu_cbk/' \
   -e 's/1000\.0 \/ 100\.0/1000.0 \/ 1000.0/' fast_lio/src/laserMapping.cpp
export MAKEFLAGS=-j3
colcon build --base-paths fast_lio --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
mkdir -p "$yard/.install"
cp -R install/fast_lio "$yard/.install/"
echo "Installed $yard/.install/fast_lio/lib/fast_lio/fastlio_mapping"
