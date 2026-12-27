"""Own one local ROS launch for the lifetime of the Unity editor's stdin pipe."""
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import time


def stop_group(process):
    # ros2 launch forwards shutdown to its nodes. Avoid interrupting them twice.
    if process.poll() is None:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            pass
    # Only the session created below belongs to this Play session.
    for sig, timeout in ((signal.SIGTERM, 1), (signal.SIGKILL, 1)):
        try:
            os.killpg(process.pid, sig)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                process.poll()
                os.killpg(process.pid, 0)
                time.sleep(.05)
        except ProcessLookupError:
            break
    process.wait()


def main():
    output = Path(os.environ['TRUCK_DEMO_OUTPUT'])
    os.environ['ROS_LOG_DIR'] = str(output / 'logs')
    os.environ['ROS_AUTOMATIC_DISCOVERY_RANGE'] = 'LOCALHOST'
    with (output / 'launch.log').open('w') as log:
        launch = subprocess.Popen([
            '/bin/bash', '-c', 'source ./setup_env.sh && exec ros2 launch "$@"',
            'truck-demo', 'truck_navigation', 'truck.launch.py',
            'fixture:=true', 'auto_equipment:=true', 'cycles:=0', 'autostart:=true',
            'port:=' + str(int(sys.argv[1])), 'output_dir:=' + str(output)
        ], start_new_session=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        try:
            while launch.poll() is None:
                if select.select([sys.stdin], [], [], .25)[0]:
                    return 0
            return launch.returncode
        finally:
            stop_group(launch)


if __name__ == '__main__':
    sys.exit(main())
