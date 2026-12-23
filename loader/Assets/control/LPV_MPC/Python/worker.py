"""Private stdio worker for the Unity Editor. One request per 0.2 simulation seconds."""
import sys
import json
import numpy as np
from tracking import LinearMPC, NonlinearMPC, read_route

car, segments = read_route(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else 'LPV'
if mode not in ('LPV','LTI','NL'):
    raise ValueError('Unknown MPC mode')
controller = NonlinearMPC(car) if mode == 'NL' else LinearMPC(car, mode == 'LTI')
controller.solve(segments[0][0][0], segments[0], 0)
print('ready', flush=True)
for line in sys.stdin:
    req = json.loads(line)
    i, k = req['segment'], req['k']
    pose = np.array(req['pose'], dtype=float)
    if not np.isfinite(pose).all() or pose.shape != (4,) or k < 0 or not 0 <= i < 4:
        raise ValueError('Invalid state or index')
    segment = segments[i]
    x, u, front = segment
    cmd = controller.solve(pose,segment,k)
    ref = x[min(k,len(u))]
    goal = x[-1]
    distance = np.linalg.norm(x[:,:2]-pose[:2],axis=1).min()
    print(json.dumps(dict(v=cmd[0], rate=cmd[1], reference=ref.tolist(), count=len(u),
                          distance=distance, goal=goal.tolist()),allow_nan=False),flush=True)
