#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [[ ! -f .install/shantui_yard/share/shantui_yard/package.xml ]]; then
  bash build.sh >&2
fi
source env.sh
export ROS_DOMAIN_ID="${YARD_SIM_DOMAIN:-84}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
exec /usr/bin/python3 -m shantui_yard.bridge
