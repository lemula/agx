"""Adapt a rolling straight-lane preview to the existing LPV-MPC controller."""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "LPV_MPC" / "Python"))
from model import DT, N, Vehicle
from tracking import LinearMPC


def solve(controller, request):
    speeds = np.asarray(request["preview"], dtype=float)
    actual = np.array([0, request["offset"], request["yaw"], request["gamma"]])
    if speeds.shape != (N,) or not np.isfinite(speeds).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid motion request")
    # The planner projects progress onto the lane each cycle, s=0 at that projection.
    x = np.zeros((N+1, 4))
    x[1:, 0] = DT * np.cumsum(speeds)
    u = np.column_stack([speeds, np.zeros(N)])
    v, rate = controller.solve(actual, (x, u, speeds[0] >= 0), 0)
    return dict(v=float(v), rate=float(rate))


if __name__ == "__main__":
    model = LinearMPC(Vehicle(1.17, 1.48, 2., 2., .08, gamma=.025, minimum_gamma=-.025))
    solve(model, dict(preview=[.5]*N, offset=0., yaw=0., gamma=0.))
    print("ready", flush=True)
    for line in sys.stdin:
        print(json.dumps(solve(model, json.loads(line)), allow_nan=False), flush=True)
