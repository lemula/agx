#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
if [[ "$1" != dispatch && -f .env ]]; then
  # Local model paths and ROS settings stay outside version control.
  set -a
  source .env
  set +a
fi
if [[ ! -f .install/shantui_yard/share/shantui_yard/package.xml ||
      ! -f .install/shantui_localization/share/shantui_localization/config/hall.csv ]]; then
  bash build.sh >&2
fi
source env.sh
export ROS_DOMAIN_ID="${YARD_SIM_DOMAIN:-84}" ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
if [[ "$1" == dispatch ]]; then
  exec /usr/bin/python3 -m shantui_yard.indoor_bridge --dispatch --plan-stdin
fi
if [[ "$1" == indoor ]]; then
  exec "${SHANTUI_PYTHON:-/usr/bin/python3}" -m shantui_yard.indoor_bridge
fi
exec "${SHANTUI_PYTHON:-/usr/bin/python3}" -m shantui_yard.bridge
