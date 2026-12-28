"""Read-only site checks shared by the operator preview and the ROS 2 bridge."""
import json
import math
import os
import sys

from shantui_agent import validate_plan
from shantui_agent.decision import validated_flexible
from shantui_agent.contract import decode, MAX_PLAN_BYTES
from shantui_planning import plan
from shantui_planning.transit import PARK, transit
from shantui_scoop import Coordination


def preflight(raw, start):
    approved = validate_plan(decode(raw))
    steps = approved['steps']
    prior = tuple(map(float, start.split(',')))
    if len(prior) != 3 or not all(map(math.isfinite, prior)) or abs(prior[2]) > math.pi+.00001:
        raise ValueError('Invalid initial pose')
    first = steps[0]
    # These paths are for checking and preview only. The mission replans
    # at standstill using the observed pose after acquisition and weighing.
    entry = transit(prior, (first['lane_x'], first['scan_y'], first['scan_yaw']))
    home = transit((Coordination.weigh_x, steps[-1]['dock_y'], 0.), PARK)
    # Repeated survey poses share the same geometric preflight.
    routes = {(True, -4.32, s['lane_x'], s['dock_y']) for s in steps}
    routes.update((False, nxt['scan_y'], nxt['lane_x'], step['dock_y'])
                  for step, nxt in zip(steps, steps[1:]))
    if validated_flexible(approved['instruction']):
        # Every pending survey may follow either receiver. Validate finite map
        # combinations once. The actual lidar-adjusted lane is replanned on site.
        for dock in {s['dock_y'] for s in steps}:
            if dock != steps[-1]['dock_y']:
                transit((Coordination.weigh_x, dock, 0.), PARK)
            routes.update((False, s['scan_y'], s['lane_x'], dock) for s in steps[1:])
    for outbound, y, lane, dock in sorted(routes):
        plan(outbound, y, lane, dock_y=dock)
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
        _, _, entry, home = preflight(sys.stdin.read(MAX_PLAN_BYTES+1), os.environ['YARD_START_POSE'])
        print(json.dumps(dict(entry=overview(entry), home=overview(home), park=PARK), allow_nan=False))
    except (ValueError, KeyError, TypeError) as exc:
        sys.exit(str(exc))


if __name__ == '__main__':
    main()
