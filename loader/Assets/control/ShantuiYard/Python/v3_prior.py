"""Fit the chassis response parameters of the same travel actor in a reduced model.

This is auxiliary differentiable trajectory optimization, separate from PPO.
The 4-vector of neural modulations is zero here. This approximation does NOT
generate training observations, deployment commands or success counts.
"""
import argparse
import json
from pathlib import Path

import torch

from v3_travel_model import predict, DT
from v3_rl import latent, load_policy, export, fingerprint, write_json


def courses(batch, seed):
    g = torch.Generator().manual_seed(seed)

    def rnd():
        return torch.rand(batch, generator=g)

    def signed():
        return torch.sign(rnd()-.5)

    gear = signed()
    kind = rnd()
    short, loaded = kind < .3, kind > .6
    cap = torch.where(short, .65, .82+.3*rnd())
    cap = torch.where(loaded, 1.32, cap)
    amp = torch.where(short, 0., (.13+.13*rnd())*signed())
    amp = torch.where(loaded, -gear*(.31+.04*rnd()), amp)
    ramp = torch.where(loaded, 2.1, 2.32+.35*rnd())
    lower = torch.where(gear < 0, 1.+2.*rnd(), 0.)
    upper = torch.where(gear < 0, 0., 1.1+2.*rnd())
    plateau = 1.1+3.6*rnd()
    length = torch.where(short, .68+2.*rnd(), 2*ramp+.55*rnd())
    length = torch.where(loaded, lower+2.*ramp+plateau+upper, length)
    lead = torch.where(loaded, lower, 0.)
    tail = torch.where(loaded, upper, 0.)
    e0 = (rnd()-.5)*torch.where(loaded, .04, .006)
    h0 = (rnd()-.5)*torch.where(loaded, .015, .002)
    return (gear, loaded.float(), cap, length, amp, ramp, lead, tail, e0, h0,
            .78+.55*rnd(), .8+.55*rnd())


def rollout(plant, log_gain, trial, steps=300, *, disturbances=None, log_turn=None, drive=False,
            profile=None, margin_cost=None):
    gear, loaded, cap, length, amp, ramp, lead, tail, e, h, slip, yaw = trial
    s = v = v0 = w0 = vp = wp = g = torch.zeros_like(e)
    scores = torch.zeros((len(s), 4))
    x = torch.zeros((len(s), 160))
    x[:, 69] = gear
    x[:, 70] = cap/1.5
    x[:, 126] = 1.
    if disturbances is not None:
        trigger, series = disturbances
        cursor = torch.zeros_like(s, dtype=torch.long)
        rows = torch.arange(len(s))
    costs = []
    path = []

    def hinge(pos):
        if profile is not None:
            return profile(pos)
        t = torch.minimum(pos-lead, length-tail-pos)/ramp
        return amp*t.clamp(0., 1.)

    target = hinge(s)
    for _ in range(steps):
        # Only the skip features are populated. No teacher control stream.
        x = x.clone()
        x[:, 4] = target/.415
        x[:, 12] = hinge(s+.2)/.415
        x[:, 15] = (length-s >= .2).float()
        x[:, 64] = e/.4
        x[:, 65] = -torch.sin(h)
        x[:, 67] = (target-g)/.415
        x[:, 68] = (length-s).relu()/30.
        x[:, 78] = g/.415
        x[:, 122] = vp/2.
        x[:, 123] = wp/.30
        requested = latent(x, scores, log_gain, torch, log_turn=log_turn).tanh()
        vc = (requested[:, 0]*gear*2.).relu().minimum(cap)*gear
        wc = (requested[:, 1]*.3).clamp(-.28, .28)
        v1, u, omega, vy, rot = predict(plant, v, v0, w0, vp, wp, .4*vp+.6*vc,
                                        .4*wp+.6*wc, loaded, g, torch)
        if disturbances is not None:
            # Measured plant residuals injected once. The actor sees neither
            # their arrival time nor any future values in the experiment.
            started = (length-s <= trigger) | (cursor > 0)
            active = started & (cursor < series.size(1))
            dv, du, dw, dy, dr = (series[rows, cursor.clamp(max=series.size(1)-1)] *
                                  active[:, None]).unbind(1)
            v1, u, omega, vy, rot = v1+dv, u+du, omega+dw, vy+dy, rot+dr
            cursor = cursor+active.long()
        vy = vy*slip
        if drive:
            # Approximate actuator travel only for the auxiliary simulation.
            # Keep a soft cost on the *unlimited* command below.
            proposed = g+DT*omega
            omega = (proposed.clamp(-.4, .4)-g)/DT
        gm = g+.5*DT*omega
        yaw_rate = (u*gm.sin()-1.17*omega)/(1.17+1.48*gm.cos())+rot*yaw
        progress = gear*(u*h.cos()-vy*h.sin())*DT
        next_target = hinge(s+progress)
        refmid = .5*(target+next_target)
        dref = (gear*progress*refmid.sin()-1.17*(next_target-target))/(1.17+1.48*refmid.cos())
        hn = h+yaw_rate*DT-dref
        mid = .5*(h+hn)
        e = e+DT*(u*mid.sin()+vy*mid.cos())
        g = g+DT*omega
        s = s+progress
        h, target, v = hn, next_target, v1
        v0, w0, vp, wp = vp, wp, vc, wc
        left = length-s
        tariff = DT/(length/cap+1.5)
        moving = torch.sigmoid((left-.020)/.003)
        tracking = (e/.045).square()+.2*(h/.024).square()+.10*((g-target)/.04).square()
        soft = .05*((wc-w0)/.07).square()+.02*((vc-v0)/.09).square()
        excess = ((abs(wc)-.262).relu()/.014).square()+((abs(g)-.39).relu()/.01).square()
        if disturbances is not None:
            excess += 2.*((abs(g)-.38).relu()/.012).square()
        if drive:
            excess += 3.*((abs(proposed)-.385).relu()/.007).square()
            excess += 2.*((abs(.30*requested[:, 1])-.265).relu()/.014).square()
        if margin_cost is not None:
            # Additional offline objective. It does not change actions or
            # limits, and does not enter the original calibration.
            excess += margin_cost(v, g, loaded, gear, requested[:, 1]*.30)
        stopping = ((.006-left).relu()/.007).square()
        costs.append((moving*(tracking+.85)+soft+excess+stopping)*tariff)
        channels = (e, h, g, length-s, v, vc, wc)
        if profile is not None:
            # Retain the pre-clamp proposal for the separate reverse study.
            channels += (.30*requested[:, 1],)
        path.append(torch.stack(channels, -1).detach())
    loss = (torch.stack(costs, 0).sum(0)+.4*(e/.04).square()+.35*(h/.022).square()
            +.1*(g/.01).square()+((length-s-.013)/.02).square())
    if disturbances is not None:
        forward = (gear > 0)*loaded
        predicted = e+1.70*h.sin()
        loss = loss+forward*(.3*(predicted/.045).square()+
                             .8*((abs(predicted)-.055).relu()/.02).square()+
                             .8*((abs(e)-.08).relu()/.02).square())
    return loss.mean(), torch.stack(path)


def optimize(parent, nominal, filename, out, seed=918, iterations=65):
    torch.set_num_threads(1)
    digest = fingerprint(nominal)
    model = load_policy(parent, digest)
    data = json.loads(filename.read_text())
    plant = {k: torch.tensor(v) for k, v in data['weights'].items()}
    theta = model.log_gain.detach().clone().requires_grad_(True)
    init = theta.detach().clone()
    optimizer = torch.optim.Adam([theta], lr=.017)
    history = []
    for i in range(iterations):
        optimizer.zero_grad()
        loss, _ = rollout(plant, theta, courses(96, seed+i))
        loss = loss+.04*(theta-init).square().sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([theta], 10., error_if_nonfinite=True)
        optimizer.step()
        with torch.no_grad():
            theta.copy_(init+(theta-init).clamp(-.75, .75))
        history.append(float(loss.detach()))
    metrics = {}
    with torch.no_grad():
        for key, p in [('before', init), ('after', theta)]:
            cost, path = rollout(plant, p, courses(256, 4096))
            metrics[key] = dict(loss=float(cost), lateral_rms_m=float(path[..., 0].square().mean().sqrt()),
                                max_hinge_rad=float(path[..., 2].abs().max()))
        model.log_gain.copy_(theta)
    out.mkdir(parents=True, exist_ok=False)
    export(model, out/'actor.npz', digest)
    write_json(out/'optimization.json', dict(seed=seed, loss=history, init=init.exp().tolist(),
                                             final=theta.exp().tolist(), parent=fingerprint(parent),
                                             identified_model=fingerprint(filename), simulated=metrics,
                                             actor_sha256=fingerprint(out/'actor.npz')))
    print(json.dumps(metrics))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'nominal', 'model', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--iterations', default=65, type=int)
    args = parser.parse_args()
    optimize(args.parent, args.nominal, args.model, args.out, iterations=args.iterations)
