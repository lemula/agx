"""Train a single recurrent V3 travel policy. Torch is offline only."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from v3_bc import Policy, PARTS, SCHEMA_HASH, load_torch
from v3_dataset import fingerprint, check, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_yard'))
from shantui_yard.v3_rl_actor import TravelActor, FORMAT, EQUILIBRIUM, RESERVE, TURN, INITIAL, STD, latent
sys.path.pop(0)


class TravelPolicy(Policy):
    def __init__(self):
        super().__init__()
        self.log_gain = nn.Parameter(torch.from_numpy(np.log(INITIAL)))
        self.log_std = nn.Parameter(torch.from_numpy(np.log(STD)))
        self.register_parameter('equilibrium_mm', None)
        self.register_parameter('log_turn', None)
        self.conditional_speed = False

    def forward(self, x, hidden=None):
        vec = torch.cat([enc(part) for enc, part in zip(self.enc, torch.split(x, PARTS, -1))], -1)
        h, hidden = self.gru(vec, hidden)
        lag = ((x[..., 122:126]-x[..., 127:131])*self.delta).clamp(-1., 1.)
        lag = lag*x[..., 126:127]*x[..., 131:132]
        scores = self.head(torch.cat((h, x[..., 64:76], lag), -1))
        return latent(x, scores, self.log_gain, torch, self.equilibrium_mm, self.log_turn), hidden

    def logp(self, z, mu, observation=None):
        if self.conditional_speed:
            # The factor depends on the *current* policy mean. Recomputing it
            # is essential for the ratio, its gradient and the entropy proxy.
            from shantui_yard.v3_spread_actor import scale
            check(observation is not None, 'Missing conditional policy input')
            factor = scale(observation, mu, torch)
            sigma = self.log_std.exp()
            noise = (z-mu)/sigma
            squared = (noise[..., 0]/factor).square()+noise[..., 1:].square().sum(-1)
            return -.5*squared-self.log_std.sum()-factor.log()-2.*np.log(2.*np.pi)
        return (-.5*((z-mu)*torch.exp(-self.log_std))**2
                -self.log_std-.5*np.log(2.*np.pi)).sum(dim=-1)

    def entropy_proxy(self, observation, mu, active):
        h = (self.log_std+.5*np.log(2.*np.pi*np.e)).sum()
        if self.conditional_speed:
            from shantui_yard.v3_spread_actor import scale
            h = h+scale(observation, mu, torch)[active].log().mean()
        return h


def load_policy(path, digest):
    actor = TravelActor(path, digest)
    model = TravelPolicy()
    if actor.equilibrium_mm is not None:
        model.equilibrium_mm = nn.Parameter(torch.zeros(2))
    if actor.log_turn is not None:
        model.log_turn = nn.Parameter(torch.zeros_like(torch.from_numpy(TURN)))
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in actor.params.items()})
    return model.eval()


def export(model, path, digest):
    check(all(torch.isfinite(v).all() for v in model.state_dict().values()), 'Nonfinite checkpoint')
    with path.open('xb') as f:
        kind = FORMAT if model.equilibrium_mm is None else EQUILIBRIUM
        if model.log_turn is not None:
            check(model.equilibrium_mm is not None, 'Incomplete reserve policy')
            kind = RESERVE
        np.savez_compressed(f, format=kind, schema=SCHEMA_HASH, nominal_sha256=digest,
                            **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})
    TravelActor(path, digest)


@torch.no_grad()
def initialize(source, dst):
    digest = fingerprint(source/'nominal.json')
    warm = source/'short/refit/actor.npz'
    parent = load_torch(warm, digest)
    model = TravelPolicy()
    # Retain the complete supervised encoder and head, but start the
    # modulation near the identity. This model is a control, not a PPO result.
    model.load_state_dict(dict(model.state_dict(), **parent.state_dict()))
    model.head[4].weight.mul_(.02)
    model.head[4].bias.mul_(.02)
    dst.mkdir(parents=True, exist_ok=False)
    export(model, dst/'actor.npz', digest)
    runtime = TravelActor(dst/'actor.npz', digest)
    with np.load(source/'p01a.policy.npz', allow_pickle=False) as f:
        x = f['observation'][:1200]
    y = model(torch.tensor(x[None]))[0].tanh().numpy()[0]
    parity = float(np.max(abs(np.stack([runtime.step(o) for o in x])-y)))
    check(parity < 3.e-5, 'Recurrent parity')
    write_json(dst/'initial.json', dict(source_sha256=fingerprint(warm), nominal_sha256=digest,
                                        parity=parity, actor_sha256=fingerprint(dst/'actor.npz')))
    print(dst, parity, flush=True)


class DualValue(nn.Module):
    """Training only. No encoder or recurrent state shared with the actor."""
    def __init__(self):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(161, 64), nn.SiLU(), nn.LayerNorm(64))
        self.rnn = nn.GRU(64, 64, batch_first=True)
        self.out = nn.Sequential(nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 2))

    def forward(self, x, budget):
        h, _ = self.rnn(self.input(torch.cat((x, budget.unsqueeze(-1)), -1)))
        return self.out(h)


OBJECTIVES = ('adaptive', 'single', 'fixed', 'guard')


def guard_inputs(e, length):
    """Training labels known before each new decision, never policy inputs.

    Skip the first two intentions of a leg and a pending direction lock.
    Use the previous receipt and the current path only. At a terminal
    decision the estimate concerns a hypothetical full five-frame ramp.
    """
    result = np.zeros((length, 3), dtype=np.float32)
    first = {}
    for k, j in zip(e.ticks, e.indices):
        if k % 5 or k < first.setdefault(j, k)+10 or e.rows[k-1]['travel']['lock']:
            continue
        path = e.rows[k]['path_pre']
        sign = 1. if path['forward'] else -1.
        cap = path['speed_limit']
        last = sign*e.sent[k-1, 0]
        check(-1.e-6 <= last <= cap+1.e-6, 'Speed response outside the modeled range')
        result[k//5] = sign, last, cap
    return result


def guard_cost(batch, mu, log_std):
    """Conditional expected fraction of upper speed changes over budget.

    This differentiates the proposed mean at sampled states. It is a local
    auxiliary loss, not a gradient through the simulator or next states.
    Changing the exploration variance has no direct auxiliary gradient.
    """
    from v3_travel_slew import expected
    inputs = batch['guard_inputs']
    valid = batch['active'] & (inputs[..., 0].abs() == 1.)
    check(valid.any(), 'No eligible guard decisions')
    sign, last, cap = inputs[valid].unbind(-1)
    mean = sign*2.*mu[..., 0][valid].tanh()
    return expected(last, mean, cap, log_std[0].detach().exp()).mean()/5.


def value_model(objective):
    """Keep the shared critic trunk and the minibatch RNG identical at initialization."""
    check(objective in OBJECTIVES, 'Unknown value objective')
    model = DualValue()
    if objective == 'single':
        # Exactly one prediction and target for the scalarized reward.
        # Copy the first row without advancing the CPU minibatch generator.
        with torch.random.fork_rng(devices=[]), torch.no_grad():
            head = nn.Linear(64, 1)
            head.weight.copy_(model.out[-1].weight[:1])
            head.bias.copy_(model.out[-1].bias[:1])
        model.out[-1] = head
    return model


def value_rewards(reward, rho, objective):
    check(objective in OBJECTIVES and reward.shape[-1] == 2, 'Invalid value targets')
    if objective == 'single':
        return (reward[..., 0]-rho*reward[..., 1]).unsqueeze(-1)
    return reward


def signals(e, *, strict=False, electric=False):
    """Two *travel* rewards, not delivered material. No hindsight labels as inputs.

    x = terminal success minus integrated error / time budget. A loss of
    authority, guard fault or timeout spends the whole budget. The episode
    ends when control is handed back. Setup and unloading are not optimized.
    """
    from v3_travel_run import COURSES
    spec, t = e.spec, e.ticks
    check(spec['course'] != 'circuit', 'Training requires a single continuous control window')
    course = COURSES[spec['course']]
    if e.loaded:
        budget = 70.
    elif len(course.legs) == 1 and not course.legs[0][1]:
        budget = 9.5
    else:
        budget = sum(15.+int(105*abs(s))*.01 for s, _ in course.legs)
    start, end = int(t[0]//5), int(t[-1]//5)+1
    checks = e.shadow['observation'][:end]
    x = checks[start:]
    steps = len(x)
    groups = t//5-start
    times = np.bincount(groups, minlength=steps)*.01
    check(0 < times.sum() <= budget+.01, 'Wrong training horizon')
    reward = np.zeros((end, 2), dtype=np.float32)
    # No pressure to maintain the low carry position while lifting into the
    # terminal set. The arrival itself still requires independent gate checks.
    transfer = (x[:, 119] > .5) & (x[:, 69] > 0)
    if strict:
        transfer &= x[:, 68]*30. < 5.
    posture = ((.45*x[:, 82]-.07)/.0015)**2 + ((.15*x[:, 83]-
               np.where(x[:, 119] > .5, .112, .095))/.0015)**2
    tracking = (.35*(.4*x[:, 64]/.04)**2 + .10*(x[:, 65]/.02)**2 +
                .10*(.415*x[:, 67]/.025)**2)
    correction = np.zeros(steps)
    np.maximum.at(correction, groups, e.delta.max(1))
    effort = np.sum(((e.sent[t]-e.sent[t-1])/[.018, .014, .00084, .00115])**2, axis=1)
    effort = np.bincount(groups, weights=effort, minlength=steps)*.2
    cost = (np.minimum(4., tracking) + .15*np.where(transfer, 0., np.minimum(posture, 8.)) +
            .3*np.minimum(correction/.10, 1.) + .02*effort)
    peak = np.zeros(steps)
    np.maximum.at(peak, groups, [abs(e.rows[k]['obs']['gamma']) for k in t])
    if strict:
        # Soft cost on used steering headroom. The independent physical
        # angle limits and the four output ranges are unchanged.
        cost += .8*np.maximum(0., (peak-.38)/.02)**2
    guard_pct = None
    if electric:
        from v3_drive_audit import intervention
        check(strict and e.drive is not None, 'Missing actuator audit for the reserve curriculum')
        changed = intervention(e.drive)[t]
        guard_pct = float(100.*changed.mean())
        motor = e.drive['motor_limit'][t].any(1)
        # These audit bits are reward labels only. No new policy input.
        cost += np.bincount(groups, weights=2.*changed+.2*motor, minlength=steps)*.2
    reward[start:, 0] = -cost*times/budget
    reward[start:, 1] = times/budget
    success = bool(e.indices[-1] == 1 and e.rows[t[-1]]['travel'].get('arrived')
                   and e.rows[t[-1]]['cmd']['stage'] == 'Raise' if e.loaded else e.finished)
    carry = np.array([[e.rows[k]['obs']['lift'], e.rows[k]['obs']['curl']] for k in t])
    target = np.array([.07, .112 if e.loaded else .095])
    carry_error = float(abs(carry[~transfer[groups]]-target).max())
    stops = [k for k, r in enumerate(e.rows) if r['travel'].get('arrived')]
    stable = all(k >= 25 and np.all(abs(e.physical_speed[k-25:k+1]) < [.025, .035]) for k in stops)
    # Preserve the original reward for reproducible pre-calibration runs.
    # In the revised curriculum reject drift on the long inbound leg and
    # failed velocity checks. Simulation truth is a terminal label only.
    if strict:
        success = bool(success and carry_error <= .002 and stable and stops)
    if success:
        reward[-1, 0] += 1.
    else:
        reward[-1, 1] += max(0., 1.-times.sum()/budget)
    check(abs(reward[:, 1].sum()-(times.sum()/budget if success else 1.)) < 2.e-5,
          'Repeated or missing time credit')
    check(abs(reward[:, 0].sum()-(float(success)-np.dot(cost, times)/budget)) < 2.e-5,
          'Repeated or missing travel credit')
    left = np.minimum(1., np.maximum(0., 1.-(np.arange(end)-start)*.05/budget))
    return dict(observation=checks, z=e.shadow['z'][:end], old=e.shadow['logp'][:end],
                mu=e.shadow['mu'][:end], reward=reward, active=np.arange(end) >= start,
                budget=left.astype(np.float32)), dict(success=success, duration_s=round(times.sum(), 3),
                decisions=steps, x=float(reward[:, 0].sum()), y=float(reward[:, 1].sum()),
                terminal=e.terminal, terminal_reason=e.rows[-1]['cmd']['reason'],
                finished=e.finished,
                drive_guard_pct=guard_pct,
                carry_peak_mm=1000.*carry_error, truth_stable=stable,
                peak_hinge_rad=float(peak.max()),
                corrected_pct=float(100.*(e.delta.max(1) > .01).mean()),
                lateral_rmse_m=float(np.sqrt((x[:, 64]**2).mean())*.4))


def stack(episodes):
    from torch.nn.utils.rnn import pad_sequence
    return {k: pad_sequence([torch.as_tensor(e[k], dtype=torch.bool if k == 'active' else torch.float32)
                             for e in episodes], batch_first=True) for k in episodes[0]}


@torch.no_grad()
def gae(reward, value, active, lam=.995):
    """Gamma=1. No bootstrap from terminal state or padded suffix."""
    adv = torch.zeros_like(value)
    following = torch.zeros_like(value[:, 0])
    trace = torch.zeros_like(following)
    for i in reversed(range(value.size(1))):
        mask = active[:, i, None]
        trace = mask*(reward[:, i]+following-value[:, i]+lam*trace)
        adv[:, i] = trace
        following = mask*value[:, i]
    return adv


def minibatches(batch, size=4):
    for idx in torch.randperm(len(batch['active'])).split(size):
        length = int(batch['active'][idx].any(0).nonzero()[-1])+1
        yield {key: value[idx, :length] for key, value in batch.items()}


def loss_value(critic, batch):
    value = critic(batch['observation'], batch['budget'])
    return (value-batch['target'])[batch['active']].square().mean(0)


def critic_step(critic, optim, batch):
    error = loss_value(critic, batch)
    optim.zero_grad(set_to_none=True)
    error.sum().backward()
    nn.utils.clip_grad_norm_(critic.parameters(), .5, error_if_nonfinite=True)
    optim.step()
    return error.detach()


@torch.no_grad()
def validate_collection(actor, batch):
    m = batch['active']
    mu = actor(batch['observation'])[0]
    error = float(abs(mu-batch['mu'])[m].max())
    delta = float(abs(actor.logp(batch['z'], mu, batch['observation'])-batch['old'])[m].max())
    check(error < 3.e-5 and delta < .01, 'Stale policy or wrong recurrent replay')
    return dict(max_mean_error=error, max_logp_error=delta)


def update(folder, parent, nominal, out, *, seed, epochs=3, lr=1.e-4, gain_lr=.0015,
           entropy=.002, lam=.995, clip=.2, initial_rho=2.5, objective='adaptive'):
    """One on-policy update from a single immutable AGX batch."""
    from v3_curriculum import GUARD_WEIGHT
    from v3_travel_data import load
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    protocol = json.loads((folder/'protocol.json').read_text())
    check(protocol['role'] == 'train' and len(protocol['trials']) >= 16, 'Complete training batch required')
    samples = [s['sample'] for s in protocol['trials'].values()]
    check(None not in samples and len(set(samples)) == len(samples), 'Repeated or deterministic sampling')
    check(all(s['mode'] == 'policy' for s in protocol['trials'].values()), 'Policy samples only')
    actor_path = parent/'actor.npz'
    digest = fingerprint(nominal)
    actor = load_policy(actor_path, digest).train()
    from v3_travel_backend import SPREAD
    runtime = protocol.get('runtime')
    check(runtime is None or (runtime == SPREAD and objective == 'adaptive'),
          'Unsupported PPO sampling runtime')
    actor.conditional_speed = runtime == SPREAD
    critic = value_model(objective)
    gains = [v for k, v in actor.named_parameters() if k in ('log_gain', 'log_turn')]
    ordinary = [v for k, v in actor.named_parameters() if k not in ('log_gain', 'log_turn')]
    opt = torch.optim.Adam([dict(params=ordinary, lr=lr), dict(params=gains, lr=gain_lr)],
                           eps=1.e-5)
    value_opt = torch.optim.Adam(critic.parameters(), lr=.001)
    resume = parent/'trainer.pt'
    rho = initial_rho
    if resume.exists():
        state = torch.load(resume, map_location='cpu', weights_only=True)
        check(state.get('sampling') == runtime, 'Cannot change sampling inside a run')
        check(state.get('objective', 'adaptive') == objective, 'Cannot change objective inside a run')
        if objective == 'guard':
            check(state.get('guard_weight') == GUARD_WEIGHT, 'Changed auxiliary weight')
        check(state['actor'] == fingerprint(actor_path), 'Actor/optimizer lineage mismatch')
        opt.load_state_dict(state['opt'])
        for group, rate in zip(opt.param_groups, (lr, gain_lr)):
            group['lr'] = rate
        critic.load_state_dict(state['critic'])
        value_opt.load_state_dict(state['critic_opt'])
        rho = state['rho']
        check(objective != 'fixed' or rho == initial_rho, 'Changed fixed time price')
    results, episodes = {}, []
    for name in protocol['trials']:
        e = load(folder, name, actor_path, nominal)
        seq, results[name] = signals(e, strict=actor.equilibrium_mm is not None,
                                     electric=actor.log_turn is not None)
        if objective == 'guard':
            check(actor.log_turn is not None, 'Speed study requires the calibrated policy')
            seq['guard_inputs'] = guard_inputs(e, len(seq['active']))
        episodes.append(seq)
    batch = stack(episodes)
    parity = validate_collection(actor, batch)
    m = batch['active']
    rewards = value_rewards(batch['reward'], rho, objective)
    batch['target'] = torch.flip(torch.flip(rewards, [1]).cumsum(1), [1])
    # Fit a baseline for the first batch before forming the two advantage
    # streams. No gradients flow between the critic and the deployment graph.
    for _ in range(6 if not resume.exists() else 2):
        for part in minibatches(batch):
            critic_step(critic, value_opt, part)
    with torch.no_grad():
        value = critic(batch['observation'], batch['budget'])
        advantage = gae(rewards, value, m, lam)
        combined = (advantage[..., 0] if objective == 'single' else
                    advantage[..., 0]-rho*advantage[..., 1])
        batch['adv'] = (combined-combined[m].mean())/(combined[m].std()+1.e-7)
    trace = []
    for _ in range(epochs):
        norms = []
        for part in minibatches(batch):
            active = part['active']
            mu = actor(part['observation'])[0]
            logp = actor.logp(part['z'], mu, part['observation'])
            ratio = (logp-part['old'])[active].exp()
            a = part['adv'][active]
            surrogate = torch.minimum(ratio*a, ratio.clamp(1.-clip, 1.+clip)*a)
            # Diagonal pre-squash Gaussian entropy proxy, summed over the
            # four channels. Never model an adapter-clipped sample.
            h = actor.entropy_proxy(part['observation'], mu, active)
            loss = -surrogate.mean()-entropy*h
            if objective == 'guard':
                loss = loss+GUARD_WEIGHT*guard_cost(part, mu, actor.log_std)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norms.append(float(nn.utils.clip_grad_norm_(actor.parameters(), .5, error_if_nonfinite=True)))
            opt.step()
            critic_step(critic, value_opt, part)
        with torch.no_grad():
            new = actor(batch['observation'])[0]
            diff = (actor.logp(batch['z'], new, batch['observation'])-batch['old'])[m]
            trace.append(dict(kl=float((diff.exp()-1.-diff).mean()),
                              clipped=float((abs(diff.exp()-1.) > clip).float().mean()),
                              grad=float(np.mean(norms)), entropy_proxy=float(h),
                              value_mse=loss_value(critic, batch).tolist(),
                              saturation=float((new[m].tanh().abs() > .98).float().mean())))
            if objective == 'guard':
                trace[-1]['expected_speed_fraction'] = float(guard_cost(batch, new, actor.log_std))
    totals = batch['reward'].sum((0, 1)).tolist()
    next_rho = rho if objective == 'fixed' else .8*rho+.2*totals[0]/totals[1]
    kind = {} if objective == 'adaptive' else dict(objective=objective)
    if runtime:
        kind['sampling'] = runtime
    if objective == 'guard':
        kind['guard_weight'] = GUARD_WEIGHT
    out.mkdir(parents=True, exist_ok=False)
    export(actor, out/'actor.npz', digest)
    saved = fingerprint(out/'actor.npz')
    torch.save(dict(opt=opt.state_dict(), critic=critic.state_dict(), critic_opt=value_opt.state_dict(),
                    actor=saved, rho=next_rho, **kind), out/'trainer.pt')
    metrics = dict(protocol_sha256=fingerprint(folder/'protocol.json'), source_sha256=fingerprint(actor_path),
                   model_sha256=saved, seed=seed, epochs=epochs, lr=lr, gain_lr=gain_lr, entropy=entropy,
                   gamma=1., lam=lam, clip=clip, trace=trace, parity=parity, rho=rho, next_rho=next_rho,
                   strict=actor.equilibrium_mm is not None,
                   electric=actor.log_turn is not None,
                   turn=actor.log_turn.exp().tolist() if actor.log_turn is not None else None,
                   train_steps=int(m.sum()), ratio=totals[0]/totals[1], gain=actor.log_gain.exp().tolist(),
                   std=actor.log_std.exp().tolist(), trials=results, **kind)
    write_json(out/'update.json', metrics)
    print(out.name, metrics['train_steps'], 'success', sum(r['success'] for r in results.values()),
          'ratio', round(metrics['ratio'], 5), 'KL', round(trace[-1]['kl'], 6),
          'clip', round(trace[-1]['clipped'], 4), flush=True)
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest='action', required=True)
    init = subparsers.add_parser('initialize')
    init.add_argument('phase2', type=Path)
    init.add_argument('out', type=Path)
    train = subparsers.add_parser('update')
    for key in ('batch', 'parent', 'nominal', 'out'):
        train.add_argument(key, type=Path)
    train.add_argument('--seed', required=True, type=int)
    train.add_argument('--lr', default=1.e-4, type=float)
    train.add_argument('--gain-lr', default=.0015, type=float)
    train.add_argument('--objective', choices=OBJECTIVES, default='adaptive')
    args = parser.parse_args()
    if args.action == 'initialize':
        initialize(args.phase2, args.out)
    else:
        update(args.batch, args.parent, args.nominal, args.out,
               seed=args.seed, lr=args.lr, gain_lr=args.gain_lr, objective=args.objective)
