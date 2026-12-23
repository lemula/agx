#!/usr/bin/env bash
# Local DDS transport is required for the ROS interface test.
set -e
cd "$(dirname "$0")"
bash build.sh
source env.sh
export ROS_DOMAIN_ID="${YARD_SIM_DOMAIN:-84}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
colcon --log-base .build_logs test --build-base .build --install-base .install --base-paths src
colcon --log-base .build_logs test-result --test-result-base .build --verbose
