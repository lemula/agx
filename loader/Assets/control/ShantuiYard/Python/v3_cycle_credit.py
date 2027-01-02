"""Read-only localization of changes from each L5 PPO update on its own samples.

The diagnostic uses pre-control events solely for grouping. They never enter
the policy. Local KLs measure distribution change along old histories. A
terminal coefficient holds all values and earlier rewards fixed, before
batch normalization. Neither quantity is a stage-wise causal return.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np
import torch

from v3_cycle_archive import open_prefix
from v3_cycle_batch import TRAIN_FIELDS, training_steps
from v3_cycle_courses import SEEDS
from v3_cycle_ppo import HYPER, batch, group_indices, prepare
from v3_cycle_replay import file, load
from v3_cycle_reproduce import METHODS, repeat_step
from v3_cycle_run import digest, identity
from v3_cycle_torch import Value, density, load_actor
from v3_cycle_train import record_once
from v3_dataset import check

EVENTS = {
    'approach': ('Prepare', 'ToBay', 'Start', 'Lower', 'Scan', 'Approach'),
    'dig': ('Probe', 'Cut', 'Fill', 'Breakout'),
    'recover': ('Reverse', 'Weigh', 'Seal'),
    'haul': ('ExitBay', 'EnterDock'),
    'dock': ('Raise', 'Dock'),
    'tip': ('Tip', 'RollBack'),
    'clear': ('BackClear', 'LowerClear', 'Verify'),
    'park': ('ReturnPark', 'Parking'),
}
PHASE = {s:k for k, group in EVENTS.items() for s in group}
AXES = ('speed', 'rate', 'lift', 'curl')
BATCHES = (6, 7, 8)


def terminal_weights(n, gamma=1., lam=.995):
    """Derivative of pre-standardized GAE with respect to final scaled mass."""
    check(type(n) is int and n > 0 and 0. <= gamma <= 1. and 0. <= lam <= 1.,
          'Invalid horizon')
    return (float(gamma)*float(lam))**np.arange(n-1, -1, -1, dtype=float)


def extract(task):
    folder, name, report = task
    with open_prefix(folder, name) as prefix:
        with np.load(file(prefix, 'shadow.npz'), allow_pickle=False) as stream:
            n = training_steps(report, stream['tick'])
            data = {k:stream[k][:n].copy() for k in TRAIN_FIELDS}
        phases = []
        with file(prefix, 'obs.jsonl').open() as f:
            for i, line in enumerate(f):
                if i % 5 or i//5 >= n:
                    continue
                sample = json.loads(line)
                event = sample['stage_pre']
                check(sample['tick'] == i and event in PHASE, 'Missing or unknown event')
                phases.append(PHASE[event])
        check(len(phases) == n, 'Unmatched event sequence')
    return name, data, np.asarray(phases)


def components(mu, logsd, b):
    """Old-to-updated Gaussian KL per available axis, as in policy_terms."""
    mask = b['mask']
    sq = ((b['mu']-mu)*torch.exp(-logsd)).square()
    diff = b['log_std']-logsd
    kl = (.5*torch.expm1(2.*diff)-diff+.5*sq)*mask
    check(torch.isfinite(kl).all() and kl.min() >= -1.e-9, 'Invalid KL')
    return kl


def local(policy, b, recorded):
    mu, logsd, mask, _ = policy(b['observation'], b['rise'])
    check(torch.equal(b['mask'][b['valid']], mask[b['valid']]), 'Changed permissions')
    kl = components(mu, logsd, b)
    use = b['active']
    ratio = torch.exp(density(b['z'], mu, logsd, mask)-b['logp'])
    adv = b['adv']
    delta = ratio - 1.
    touched = delta.abs() > HYPER['clip']
    limited = touched & (adv*delta > 0.)
    check(int(use.sum()) == recorded['active'] and
          kl.sum(-1)[use].mean().item() == recorded['kl'] and
          touched[use].float().mean().item() == recorded['clip_fraction'],
          'Different recorded post-update statistics')
    return kl.numpy(), limited.numpy(), touched.numpy()


def prediction(model, b, price):
    """Compare the *pre-update* value prediction with the remaining realized return."""
    value, labels = model(b['observation'], b['budget']), b['labels']
    check(value.shape == labels.shape and labels.shape[-1] in (1, 2), 'Incompatible critic')

    def net(a):
        return a[..., 0]-price*a[..., 1] if a.shape[-1] == 2 else a[..., 0]

    return torch.stack((net(value), net(labels)), dim=-1).numpy()


def skill_score(rows):
    """One point per episode. Reference is other episodes in that same batch."""
    pairs = [r['first_contact'] for r in rows if r['first_contact'] is not None]
    if len(pairs) < 2:
        return None
    v, y = np.asarray([(x['prediction'], x['realized']) for x in pairs]).T
    check(np.isfinite(v).all() and np.isfinite(y).all(), 'Invalid value observations')
    other = (y.sum()-y)/(len(pairs)-1)
    return dict(n=len(pairs), squared_error=float(np.sum((v-y)**2)),
                reference_squared_error=float(np.sum((other-y)**2)),
                bias_sum=float((v-y).sum()), covariance=float((v-v.mean()) @ (y-y.mean())),
                pred_ss=float(np.sum((v-v.mean())**2)), target_ss=float(np.sum((y-y.mean())**2)))


def pool_skill(batches):
    chosen = [skill_score(b['episodes']) for b in batches]
    kept = [x for x in chosen if x is not None]
    if not kept:
        return None
    t = {k:sum(b[k] for b in kept) for k in kept[0]}
    n = t['n']
    baseline = t['reference_squared_error']
    denom = math.sqrt(t['pred_ss']*t['target_ss'])
    return dict(n=n, batches=len(kept), mean_error=t['bias_sum']/n,
                rmse=math.sqrt(t['squared_error']/n), reference_rmse=math.sqrt(baseline/n),
                relative_skill=1.-t['squared_error']/baseline if baseline else None,
                centered_correlation=t['covariance']/denom if denom else None)


def blocks(name, phases, e, kl, limited, touched, report, values):
    n = len(phases)
    active = (e['mask'].sum(-1).numpy() > 0)
    w = terminal_weights(n, HYPER['gamma'], HYPER['gae'])
    check(len(active) == n and n in (report['decisions'], report['decisions']+1),
          'Decision alignment')
    adv = e['adv'].numpy().astype(float)
    contact = e['observation'][:, 120].numpy() > 0.
    valid = np.arange(n) < report['decisions']
    groups = {k:phases == k for k in EVENTS}
    # The contact flag and failure boundary are overlays, not disjoint stages.
    groups.update(contact=contact, boundary=~valid, all=np.ones(n, dtype=bool))
    result = {}
    for key, mask in groups.items():
        use = active & mask
        item = dict(active=int(use.sum()), proposed=int(mask.sum()), executed=int((mask & valid).sum()),
                    kl_sum=float(kl[use].sum(dtype=float)), adv_square=float(adv[use] @ adv[use]),
                    beyond=int(touched[use].sum()), clipped=int(limited[use].sum()),
                    terminal_sum=float(w[use].sum()))
        for i, label in enumerate(AXES):
            item[label] = float(kl[use, i].sum(dtype=float))
        result[key] = item
    check(all(math.isclose(sum(result[k][m] for k in EVENTS), total,
                           rel_tol=1.e-10, abs_tol=1.e-10) for m, total in result['all'].items()),
          'Phase partition mismatch')
    indexes = np.flatnonzero(contact & active & valid)
    first = None
    if len(indexes):
        j = int(indexes[0])
        first = dict(tick=j*5, prediction=float(values[j, 0]), realized=float(values[j, 1]),
                     terminal_weight=float(w[j]))
    return dict(name=name, passed=report['passed'], medium=report['spec']['medium'], first_contact=first,
                ticks=report['ticks'], groups=result)


def summary(rows):
    check(rows, 'No trajectories')
    out = {}
    for group in (*EVENTS, 'contact', 'boundary', 'all'):
        terms = [r['groups'][group] for r in rows]
        out[group] = {k:sum(t[k] for t in terms) for k in terms[0]}
    for item in out.values():
        for field in ('active', 'kl_sum', 'adv_square'):
            total = out['all'][field]
            item[field+'_fraction'] = item[field]/total if total else None
        for field in ('kl_sum', 'terminal_sum', 'beyond', 'clipped'):
            item[field+'_mean'] = item[field]/item['active'] if item['active'] else None
    return out


@torch.no_grad()
def analyze(book, nominal, evidence, method, seed, number, pool):
    path = book/str(seed)/method
    audits = evidence/str(seed)/method
    # Never generate missing proofs from this diagnostic.
    for i in (number-1, number):
        proof = audits/f'{i:02}.json'
        check(proof.is_file(), 'First reproduce the original update')
        repeat_step(book, nominal, proof, method, seed, i, 1)
    prev, target = [path/f'save{i:02}' for i in (number-1, number)]
    spec = load(book/'draws.json')
    check(digest(nominal) == spec['nominal'] and identity() == spec['code'],
          'Different controller or nominal response')
    u = load(target/'update.json')
    step = load(target/'step.json')
    check(u['stage'] == 'L5' and u['shaping'] == 0. and u['hyper'] == HYPER,
          'Only unshaped L5 updates')
    folder = book/step['train']
    reports = load(folder/'evaluation.json')
    check(len(reports) == HYPER['batch'] and all(r['exit_ok'] for r in reports.values()),
          'Incomplete training batch')
    old = load_actor(prev/'actor.npz', spec['nominal'])
    new = load_actor(target/'actor.npz', spec['nominal'])
    critic = Value(single=method == 'scalar')
    critic.load_state_dict(torch.load(prev/'optimizer.pt', map_location='cpu', weights_only=True)['value'])
    tasks = [(folder, k, r) for k, r in reports.items()]
    group = list(pool.map(extract, tasks))
    data = {k:x for k, x, _ in group}
    episodes, acc = prepare(reports, data, old, critic, 'L5', 0., u['price'])
    info = dict(u['accounting'])
    info.setdefault('rejected_boundary_proposals', 0)
    check(info == acc, 'Advantage or rollout accounting changed')
    rows = []
    order = list(group_indices(len(episodes)))
    check(len(order) == len(u['stats']['post']), 'Missing post-update statistics')
    for ids, logged in zip(order, u['stats']['post']):
        b = batch([episodes[i] for i in ids])
        kl, limited, touched = local(new, b, logged)
        values = prediction(critic, b, u['price'])
        for j, i in enumerate(ids):
            key, _, phases = group[i]
            n = len(phases)
            rows.append(blocks(key, phases, episodes[i], kl[j, :n], limited[j, :n],
                               touched[j, :n], reports[key], values[j, :n]))
    s = summary(rows)['all']
    check(s['active'] == acc['active_decisions'] and s['proposed'] == acc['decisions'] and
          s['proposed']-s['executed'] == acc['rejected_boundary_proposals'] and
          math.isclose(s['adv_square']/s['active'], 1., rel_tol=2.e-6) and
          math.isclose(s['kl_sum_mean'], u['stats']['kl'], rel_tol=1.e-6, abs_tol=1.e-10),
          'Incorrect partition or normalization')
    return dict(method=method, seed=seed, batch=number, update=digest(target/'update.json'),
                replication=digest(audits/f'{number:02}.json'), episodes=rows)


def report(book, nominal, evidence, out, methods=METHODS, jobs=2):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    check(len(set(methods)) == len(methods) and jobs > 0, 'Invalid selection')
    results = {}
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for method in methods:
            batches = []
            for seed in SEEDS:
                for i in BATCHES:
                    batches.append(analyze(book, nominal, evidence, method, seed, i, pool))
                    print('Localized', method, seed, i, flush=True)
            rows = [r for b in batches for r in b['episodes']]
            check(len(rows) == len(SEEDS)*len(BATCHES)*HYPER['batch'], 'Missing allocation')
            ok = [r for r in rows if r['passed']]
            failed = [r for r in rows if not r['passed']]
            results[method] = dict(batches=batches, n=len(rows), passed=len(ok), total=summary(rows),
                                   first_contact=pool_skill(batches), success=summary(ok) if ok else None,
                                   failure=summary(failed) if failed else None)
    record_once(out, dict(analysis=digest(Path(__file__)), phase_events={k:list(v) for k, v in EVENTS.items()},
                          gamma=HYPER['gamma'], gae=HYPER['gae'], clip=HYPER['clip'],
                          overlays=['contact', 'boundary'], methods=results))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('book', 'nominal', 'replication', 'output'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--jobs', type=int, default=2)
    cli.add_argument('--methods', choices=METHODS, nargs='+', default=METHODS)
    a = cli.parse_args()
    report(a.book, a.nominal, a.replication, a.output, a.methods, a.jobs)
