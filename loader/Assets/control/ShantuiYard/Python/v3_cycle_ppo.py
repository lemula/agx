"""Whole-trajectory recurrent PPO for ONE frozen 160 -> 4 cycle controller.

No optimizer or learned critic is needed by the isolated ROS simulator.
Read an entire freshly recorded batch from disk, prove the provenance of its
actions, and consume it exactly once for the named training trajectory.
"""
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from v3_cycle_batch import assess
from v3_cycle_courses import CURRICULUM, SEEDS, draws
from v3_cycle_objective import LIMIT, METHODS, STAGES, advantages, next_price, reward
from v3_cycle_replay import load
from v3_cycle_run import digest, write
from v3_cycle_torch import Value, density, export, load_actor
from v3_dataset import check

HYPER = dict(batch=16, minibatch=4, epochs=3, lr=1.e-4, critic_lr=3.e-4, clip=.2, entropy=.002,
             gamma=1., gae=.995, max_norm=.5, bptt='full', kl_warning=.02)
FIELDS = ('observation', 'rise', 'z', 'mu', 'log_std', 'mask', 'logp', 'goals')


def batch(episodes):
    """Right padding never enters the GRU state of a valid prefix."""
    group = {key: pad_sequence([e[key] for e in episodes], batch_first=True)
             for key in episodes[0]}
    x = group['observation']
    lengths = torch.tensor([len(e['observation']) for e in episodes])
    steps = torch.arange(x.shape[1])
    group['valid'] = steps[None, :] < lengths[:, None]
    group['active'] = group['valid'] & (group['mask'].sum(-1) > 0.)
    group['budget'] = (1.-steps.float()*5/LIMIT).expand(x.shape[:2])
    return group


def group_indices(n, rng=None):
    ids = np.arange(n) if rng is None else rng.permutation(n)
    width = HYPER['minibatch']
    for i in range(0, n, width):
        yield ids[i:i+width]


@torch.no_grad()
def prepare(reports, arrays, policy, critic, stage, shaping, price):
    """Compare to the actual behavior policy, then freeze the entire advantage batch."""
    episodes, rewards, base = [], [], []
    for name, record in reports.items():
        a = arrays[name]
        outcome, r = reward(record, a['observation'], stage, shaping)
        base.append(outcome.sum(axis=0))
        rewards.append(r)
        episodes.append({key: torch.from_numpy(a[key]).float() for key in FIELDS})
    parity = np.zeros(4)
    for ids in group_indices(len(episodes)):
        b = batch([episodes[i] for i in ids])
        x, valid = b['observation'], b['valid']
        mu, logsd, mask, target = policy(x, b['rise'])
        check(torch.equal(mask[valid], b['mask'][valid]), 'Action availability changed')
        lp = density(b['z'], mu, logsd, mask)
        errors = (mu-b['mu'], logsd-b['log_std'], lp-b['logp'], target-b['goals'][..., 1])
        parity = np.maximum(parity, [float(e[valid].abs().max()) for e in errors])
        v = critic(x, b['budget']).numpy()
        for j, i in enumerate(ids):
            values = v[j, :len(rewards[i])]
            adv, labels = advantages(rewards[i], values, price, HYPER['gae'])
            episodes[i].update(adv=torch.from_numpy(adv).float(), labels=torch.from_numpy(labels).float())
    check(np.all(parity <= [3.e-5, 2.e-5, .01, 2.e-6]), 'Off-policy trajectory '+str(parity))
    use = torch.cat([e['adv'][e['mask'].sum(-1)>0.] for e in episodes])
    mean, std = use.mean(), use.std(unbiased=False)
    check(torch.isfinite(std) and std > 1.e-8, 'No policy learning signal')
    for e in episodes:
        e['adv'] = (e['adv']-mean)/std
    counts = np.sum(base, axis=0)
    train_total = np.sum([r.sum(axis=0) for r in rewards], axis=0)
    info = dict(parity=dict(zip(('mu', 'logsd', 'logp', 'goal'), parity.tolist())),
                advantage_mean=float(mean), advantage_std=float(std),
                true_totals=counts.tolist(), training_totals=train_total.tolist(),
                active_decisions=int(use.numel()), decisions=sum(len(e['adv']) for e in episodes),
                rejected_boundary_proposals=sum(len(arrays[k]['z'])-r['decisions']
                                                for k, r in reports.items()),
                ticks=sum(t['ticks'] for t in reports.values()),
                course_pass=sum(t['course_pass'] for t in reports.values()),
                passed=sum(t['passed'] for t in reports.values()),
                corrections=sum(t['drive']['combined_outside'] for t in reports.values()),
                saturation=sum(t['drive']['motor_limit_any'] for t in reports.values()))
    return episodes, info


def policy_terms(policy, b):
    mu, logsd, mask, goal = policy(b['observation'], b['rise'])
    use = b['active']
    ell = (density(b['z'], mu, logsd, mask)-b['logp'])[use]
    ratio = torch.exp(ell)
    width, adv = HYPER['clip'], b['adv'][use]
    clipped = torch.clamp(ratio, 1.-width, 1.+width)
    objective = torch.minimum(ratio*adv, clipped*adv).mean()
    entropy = ((logsd+.5*np.log(2.*np.pi*np.e))*mask).sum(-1)[use].mean()
    loss = -objective-HYPER['entropy']*entropy
    with torch.no_grad():
        # Exact KL of the two state-conditional, masked diagonal Gaussians.
        sq = ((b['mu']-mu)*torch.exp(-logsd)).square()
        diff = b['log_std']-logsd
        kl = (.5*torch.expm1(2.*diff)-diff+.5*sq)*mask
        touched = use & (b['observation'][..., 120] > 0.)
        target_mm = (goal-b['goals'][..., 1])[touched]*1000.
        report = dict(kl=kl.sum(-1)[use].mean().item(),
                      clip_fraction=float(((ratio-1.).abs()>width).float().mean()),
                      entropy_proxy=float(entropy.detach()), policy_loss=float(loss.detach()),
                      mean_delta=(mu-b['mu']).abs()[use].mean(0).tolist(),
                      target_delta_mm=float(target_mm.mean()) if target_mm.numel() else None,
                      active=int(use.sum()), contact=int(touched.sum()))
    return loss, report


def train_step(group, model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    check(torch.isfinite(loss), 'Non-finite '+group+' loss')
    loss.backward()
    grad = nn.utils.clip_grad_norm_(model.parameters(), HYPER['max_norm'], error_if_nonfinite=True)
    optimizer.step()
    return float(grad)


def improve(episodes, policy, critic, actor_opt, value_opt, rng):
    """Same treatment for every objective including a zero-learning-rate sham."""
    history = []
    for epoch in range(HYPER['epochs']):
        for ids in group_indices(len(episodes), rng):
            b = batch([episodes[i] for i in ids])
            loss, stats = policy_terms(policy, b)
            stats['actor_norm'] = train_step('actor', policy, actor_opt, loss)
            values = critic(b['observation'], b['budget'])
            err = (values-b['labels'])[b['valid']].square().mean(0)
            stats['value_mse'] = err.detach().tolist()
            stats['value_norm'] = train_step('value', critic, value_opt, err.mean())
            stats.update(epoch=epoch+1, order=ids.tolist())
            history.append(stats)
    post = []
    with torch.no_grad():
        for ids in group_indices(len(episodes)):
            b = batch([episodes[i] for i in ids])
            _, stats = policy_terms(policy, b)
            err = (critic(b['observation'], b['budget'])-b['labels'])[b['valid']]
            stats['value_mse'] = err.square().mean(0).tolist()
            post.append(stats)
    kl = float(np.average([r['kl'] for r in post], weights=[r['active'] for r in post]))
    clipped = float(np.average([r['clip_fraction'] for r in post], weights=[r['active'] for r in post]))
    return dict(steps=history, post=post, kl=kl, warning=kl > HYPER['kl_warning'], clip_fraction=clipped)


def update(book, batch_dir, dest, nominal, number, seed, method, previous=None, jobs=4):
    """Start an independent (method, seed) trace or append just the next update."""
    start = time.monotonic()
    check(seed in SEEDS and method in METHODS and 1 <= number <= len(CURRICULUM)
          and (previous is None) == (number == 1) and not dest.exists(), 'Invalid training request')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    draw_id = digest(book/'draws.json')
    plan = load(book/'draws.json')
    check(plan['nominal'] == digest(nominal) and plan['start'] == digest(book/'start.npz'),
          'Training data or initial policy changed')
    tag = str(number)
    stage, shaping = CURRICULUM[number-1]
    p = load(batch_dir/'protocol.json')
    check(p['scope'] == STAGES[stage] and [stage, shaping] == plan['steps'][number-1] and
          p['trials'] == plan['train'][str(seed)][tag] == draws(number, seed) and
          p['code'] == plan['code'], 'Unassigned rollout batch')
    actor = book/'start.npz' if previous is None else previous/'actor.npz'
    policy = load_actor(actor, plan['nominal'])
    critic = Value(single=method in ('single', 'scalar'),
                   matching_price=plan['price'] if method == 'scalar' else None)
    actor_opt = torch.optim.Adam([v for v in policy.parameters() if v.requires_grad],
                                 lr=0. if method == 'frozen' else HYPER['lr'])
    value_opt = torch.optim.Adam(critic.parameters(), lr=HYPER['critic_lr'])
    price = plan['price']
    parent = None
    if previous is not None:
        prev = load(previous/'update.json')
        state = previous/'optimizer.pt'
        parent = digest(previous/'update.json')
        check(prev['draws'] == draw_id and prev['method'] == method and prev['seed'] == seed and
              prev['number'] == number-1 and prev['hyper'] == HYPER and
              prev['actor'] == digest(actor) and prev['optimizer'] == digest(state),
              'Unrelated parent, optimizer or experiment')
        saved = torch.load(state, map_location='cpu', weights_only=True)
        actor_opt.load_state_dict(saved['actor_opt'])
        value_opt.load_state_dict(saved['value_opt'])
        critic.load_state_dict(saved['value'])
        price = prev['price_next']
    reports, data = assess(batch_dir, actor, nominal, jobs=jobs, samples=True)
    episodes, accounting = prepare(reports, data, policy, critic, stage, shaping, price)
    before = {k: v.detach().clone() for k, v in policy.state_dict().items()}
    rng = np.random.default_rng([4379, seed, number])
    fit = improve(episodes, policy, critic, actor_opt, value_opt, rng)
    movement = {k: float(torch.norm(v-before[k])) for k, v in policy.state_dict().items()}
    check((method == 'frozen') == (max(movement.values()) == 0.) and movement['slowdown'] == 0.,
          'Actor arm not isolated')
    rho = next_price(price, stage, method, accounting['true_totals'])
    dest.mkdir(parents=True, exist_ok=False)
    trained = dest/'actor.npz'
    if method == 'frozen':
        shutil.copyfile(actor, trained)
    else:
        export(policy, trained, plan['nominal'])
    with (dest/'optimizer.pt').open('xb') as f:
        torch.save(dict(actor_opt=actor_opt.state_dict(), value_opt=value_opt.state_dict(),
                        value=critic.state_dict()), f)
    record = dict(method=method, number=number, seed=seed, stage=stage, shaping=shaping, parent=parent,
                  actor=digest(trained), optimizer=digest(dest/'optimizer.pt'), hyper=HYPER,
                  behavior=digest(actor), draws=draw_id, rollout=digest(batch_dir/'protocol.json'),
                  evidence=digest(batch_dir/'evaluation.json'), accounting=accounting, price=price,
                  price_next=rho, stats=fit, changes=movement, elapsed_s=time.monotonic()-start,
                  software={f: digest(Path(__file__).with_name('v3_cycle_'+f+'.py')) for f in
                            ('ppo', 'torch', 'objective', 'courses', 'batch', 'replay', 'audit')})
    write(dest/'update.json', record)
    print(method, seed, number, stage, accounting['course_pass'], 'KL', fit['kl'],
          'clip', fit['clip_fraction'], 'actor', record['actor'][:10], flush=True)
    return record
