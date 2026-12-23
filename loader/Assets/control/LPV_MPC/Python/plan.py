"""Offline constrained nonlinear planning, one reverse + forward pair per leg."""
import json
from dataclasses import asdict
from pathlib import Path
import casadi as ca
import numpy as np
from model import DT, Vehicle, dynamics, advance

ROOT = Path(__file__).resolve().parents[1]
# Coordinates are rear-axle centres. The first setup approximates Fig. 5.
# The two small-scale cases use the actual AGX geometry and speed limits.
CASES = {
    "shantui": dict(car=Vehicle(1.17,1.48,2.,2.,.30,minimum_gamma=-.4),
                    start=[6.4,0,0,0], goal=[-1.,6.4,np.pi/2,0],
                    turn=[-5.3,-1.3,.65,0], steps=(50,50),
                    obstacles=[(12.8,-4.,21.,4.),(-3.9,10.15,4.,12.9)], margin=3.55),
    # Unity X,Z in metres. DL300 axle and WaistHinge centres from the prefab.
    "official": dict(car=Vehicle(1.5215,1.6028,2.,2.,.30,minimum_gamma=-.4),
                     start=[6.4,0,0,0], goal=[-1.,6.4,np.pi/2,0],
                     turn=[-6.3,-1.4,.65,0], steps=(50,50),
                     obstacles=[(12.8,-4.,21.,4.),(-3.9,11.1,4.,13.9)], margin=4.6),
    "paper": dict(car=Vehicle(1.6, 1.6, 2., 2., .30, minimum_gamma=-.4), start=[6.4,0,0,0],
                  goal=[-1.,6.4,np.pi/2,0], turn=[-6.3,-1.4,.65,0], steps=(50,50),
                  obstacles=[(7.,-3.,12.,3.),(-5.,7.,3.,11.)], margin=.45),
    "recovered": dict(car=Vehicle(minimum_gamma=-.4), start=[0,0,0,0], goal=[1.65,1.65,1.25,0],
                      turn=[-1.85,-.4,.5,0], steps=(130,95),
                      obstacles=[(-8,-3.5,7.2,-2.54),(-8,3.85,7.2,5),
                                 (-8,-3.5,-6.55,5),(7.18,-3.5,8,5)], margin=.60),
    "yard": dict(car=Vehicle(), start=[1.4,1.55,0,0], goal=[1.10,-1.05,0,0],
                 turn=[-2.6,.35,-.5,0], steps=(145,115),
                 obstacles=[(2.875,-1.915,4.705,-.185),(2.45,.55,4.1,2.55)],
                 margin=.64)
}


def leg(case, back):
    car = case['car']
    start, goal = np.array(case['start']), np.array(case['goal'])
    if back:
        if case is CASES["yard"]:
            start[0] = 1.04
        start, goal = goal, start
    nr, nf = case['steps']
    n = nr + nf
    opt = ca.Opti()
    x, u = opt.variable(4, n+1), opt.variable(2, n)
    opt.subject_to(x[:,0] == start)
    opt.subject_to(x[:,-1] == goal)
    opt.subject_to(opt.bounded(car.minimum_gamma, x[3,:], car.gamma))
    opt.subject_to(opt.bounded(-car.rate, u[1,:], car.rate))
    opt.subject_to(opt.bounded(-car.reverse, u[0,:nr], 0))
    opt.subject_to(opt.bounded(0, u[0,nr:], car.forward))
    for k in (0, nr, n-1):
        opt.subject_to(u[:,k] == 0)
    # Vectorised direct multiple shooting with forward Euler (equation 3).
    state, control = ca.SX.sym('state',4), ca.SX.sym('control',2)
    f = ca.Function('f',[state,control],[ca.vertcat(*dynamics(state,control,car,ca))])
    opt.subject_to(x[:,1:] == x[:,:-1] + DT*f.map(n)(x[:,:-1],u))
    du = u[:,1:] - u[:,:-1]
    opt.minimize(ca.sumsqr(u) + 8*ca.sumsqr(du[0,:]) + 24*ca.sumsqr(du[1,:]))
    if car.lf < 1:
        opt.subject_to(opt.bounded(-.25*DT, du[0,:], .25*DT))
    for left, low, right, high in case['obstacles']:
        dx = ca.fmax(0, ca.fmax(left-x[0,:],x[0,:]-right))
        dy = ca.fmax(0, ca.fmax(low-x[1,:],x[1,:]-high))
        opt.subject_to(dx**2 + dy**2 >= case['margin']**2)
    if case is CASES['yard']:
        # Leave steering authority for feedback on deformable soil.
        opt.subject_to(opt.bounded(-.27, x[3,:], .33))
        # Exit the material straight. Keep the last approach aligned with the rim.
        opt.subject_to(u[1,:30] == 0)
        opt.subject_to(u[1,-16:] == 0)
        opt.subject_to(x[0,-17] <= goal[0]-.46)
    if case is CASES["recovered"]:
        opt.subject_to(x[0,nr] <= -1.45)
    # Only a warm start. The optimizer is free to move the reversal point.
    middle = np.array(case['turn'])
    seed = np.vstack([np.linspace(start,middle,nr,endpoint=False),np.linspace(middle,goal,nf+1)])
    opt.set_initial(x,seed.T)
    opt.set_initial(u[0,:nr],-min(car.reverse,.9*np.linalg.norm(start[:2]-middle[:2])/(nr*DT)))
    opt.set_initial(u[0,nr:],min(car.forward,np.linalg.norm(goal[:2]-middle[:2])/(nf*DT)))
    opt.solver('ipopt', {'print_time':False}, {'print_level':0,'sb':'yes','tol':1e-8,'max_iter':600})
    sol = opt.solve()
    states, actions = sol.value(x).T, sol.value(u).T
    residual = max(np.max(np.abs(advance(a,b,car)-c)) for a,b,c in zip(states,actions,states[1:]))
    if residual > 1e-6:
        raise ValueError('planner dynamics residual')
    print('return' if back else 'outbound', 'turn', states[nr].round(3), 'residual',residual)
    return [dict(front=front, x=states[a:b+1].round(10).tolist(), u=actions[a:b].round(10).tolist())
            for a,b,front in ((0,nr,False),(nr,n,True))]


def generate(name):
    case = CASES[name]
    segments = leg(case, False) + leg(case, True)
    route = dict(dt=DT, car=asdict(case['car']), segments=segments)
    (ROOT/'Routes'/f'{name}.json').write_text(json.dumps(route, separators=(',',':'))+'\n')


if __name__ == '__main__':
    import sys
    for name in sys.argv[1:] or CASES:
        print(name, flush=True)
        generate(name)
