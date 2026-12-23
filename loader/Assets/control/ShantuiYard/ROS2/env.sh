# Source from bash. Use the ROS Python ABI and add the existing LPV dependencies.
YARD_WS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source /opt/ros/jazzy/setup.bash
source "$YARD_WS/.install/local_setup.bash"
export ROS_LOG_DIR="${ROS_LOG_DIR:-$YARD_WS/.logs}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
lpv="${LPV_PYTHON:-$YARD_WS/../../../../Library/LpvPython/bin/python}"
if [[ -x "$lpv" ]]; then
  site_dir="$("$lpv" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
  export PYTHONPATH="$PYTHONPATH:/usr/lib/python3/dist-packages:$site_dir"
fi
