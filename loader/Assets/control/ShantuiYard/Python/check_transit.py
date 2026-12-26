"""Deterministic empty-route coverage check on a kinematic plant, separate from AGX.

Run with /usr/bin/python3 after sourcing ROS2/env.sh.
"""
import argparse
import json
from math import cos, hypot, pi, remainder, sin, tau
import random

from shantui_agent.contract import BAYS, POINTS
from shantui_lpv import Tracker
from shantui_planning.transit import transit


def inside(start):
    """Independent straight-chassis corner test, including 30 cm around the aisle."""
    x, z, yaw = start
    return all(-20.15 <= x + f*cos(yaw) - side*sin(yaw) <= 12.48 and
               -25.30 <= z + f*sin(yaw) + side*cos(yaw) <= -.30
               for f in (-2.10, 5.24) for side in (-1.48, 1.48))


def follow(start, route):
    x, z, yaw = start
    hinge = speed = 0.
    tracker = Tracker()
    for leg in route:
        tracker.start(leg)
        for _ in range(5500):
            u, rate, stopped = tracker.step((x, z, remainder(yaw, tau), hinge), speed)
            if stopped:
                break
            speed += max(-.036, min(.036, u-speed))
            x += .01*speed*cos(yaw)
            z += .01*speed*sin(yaw)
            yaw += .01*(speed*sin(hinge)-1.17*rate)/(1.17+1.48*cos(hinge))
            hinge += .01*rate
        else:
            raise RuntimeError('Transfer never reached a standstill')
    return x, z, yaw


def sample(seed=1173):
    rng = random.Random(seed)
    goals = []
    for source in BAYS:
        step = next(s for s in POINTS if s['source'] == source)
        goals.append((step['lane_x'], step['scan_y'], step['scan_yaw']))
    failures = []
    eligible = planned = tracked = 0
    worst = 0.
    draws = 200
    for _ in range(draws):
        start = rng.uniform(-18, 10), rng.uniform(-23, -2), rng.uniform(-pi, pi)
        if not inside(start):
            continue
        eligible += 1
        for goal in goals:
            try:
                legs = transit(start, goal)
                planned += 1
                if eligible <= 12:
                    x, z, yaw = follow(start, legs)
                    error = hypot(x-goal[0], z-goal[1])
                    worst = max(worst, error)
                    if error > .14 or abs(remainder(yaw-goal[2], tau)) > .06:
                        raise RuntimeError('Arrival outside pose tolerance')
                    tracked += 1
            except (ValueError, RuntimeError) as exc:
                failures.append(dict(start=start, goal=goal, reason=str(exc)))
    return dict(seed=seed, draws=draws, eligible=eligible, pairs=eligible*len(goals),
                planned=planned, tracked=tracked, worst_position_m=worst, failures=failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, nargs='+', default=[1173])
    results = [sample(seed) for seed in parser.parse_args().seeds]
    print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
    raise SystemExit(int(any(r['failures'] for r in results)))
