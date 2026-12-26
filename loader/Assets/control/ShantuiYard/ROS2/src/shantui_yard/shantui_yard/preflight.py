"""Read-only site checks shared by the operator preview and the ROS 2 bridge."""
import json
import math
import os
import sys

from shantui_agent import validate_plan
from shantui_agent.contract import decode
from shantui_planning import plan
from shantui_planning.transit import PARK, transit
from shantui_scoop import Coordination


def preflight(raw, start):
    steps = validate_plan(decode(raw))['steps']
    prior = tuple(map(float, start.split(',')))
    if len(prior) != 3 or not all(map(math.isfinite, prior)) or abs(prior[2]) > math.pi+.00001:
        raise ValueError('Invalid initial pose')
    first = steps[0]
    # These paths are for checking and preview only. The mission replans
    # at standstill using the observed pose after acquisition and weighing.
    entry = transit(prior, (first['lane_x'], first['scan_y'], first['scan_yaw']))
    home = transit((Coordination.weigh_x, steps[-1]['dock_y'], 0.), PARK)
    for i, step in enumerate(steps):
        plan(True, -4.32, step['lane_x'], dock_y=step['dock_y'])
        if i+1 < len(steps):
            nxt = steps[i+1]
            plan(False, nxt['scan_y'], nxt['lane_x'], dock_y=step['dock_y'])
    return steps, prior, entry, home


def overview(legs):
    # Retain cusp endpoints, including the final sub-sample interval.
    points = []
    for leg in legs:
        for xy in (*leg.states[:-1:22, :2], leg.states[-1, :2]):
            points.extend(round(float(v), 3) for v in xy)
    return dict(xz=points, metres=round(sum(leg.s[-1] for leg in legs), 2))


def main():
    try:
        _, _, entry, home = preflight(sys.stdin.read(16385), os.environ['YARD_START_POSE'])
        print(json.dumps(dict(entry=overview(entry), home=overview(home), park=PARK), allow_nan=False))
    except (ValueError, KeyError, TypeError) as exc:
        sys.exit(str(exc))


if __name__ == '__main__':
    main()
