"""One matched PPO update with no intermediate TD bootstrap (GAE lambda=1).

Train from exactly the same parent and sampled traces as update 08. Re-derive
the original .995 update too. Never change shared HYPER or branch an agent on
a new history using stale samples.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from v3_cycle_courses import SEEDS, draws, GATES
from v3_cycle_credit import extract, local
from v3_cycle_design import final_check, read_plan
from v3_cycle_objective import advantages, reward
from v3_cycle_ppo import HYPER, batch, group_indices, improve, prepare
from v3_cycle_replay import load
from v3_cycle_reproduce import repeat_step, same_state
from v3_cycle_run import digest, identity, write
from v3_cycle_torch import Value, export, load_actor
from v3_cycle_train import record_once
from v3_dataset import check


SOURCE = ('horizon', 'horizon_panel', 'credit', 'train', 'ppo', 'objective', 'torch', 'batch',
          'courses', 'design', 'testbench', 'contrast', 'reproduce', 'replay', 'audit', 'run',
          'factor', 'diagnostics')


def register(book, nominal, create=False):
    root = book.parent/'horizon'
    plan, specs = read_plan(book), load(book/'draws.json')
    check(identity() == specs['code'] and digest(nominal) == specs['nominal'] and
          HYPER['gae'] == .995 and HYPER['gamma'] == 1. and GATES[8] == .8 and
          plan['max_ticks'] == 15500, 'Changed study')
    names = sorted(plan['groups']['unseen'])
    check(len(names) == 24 and len(set(plan['cluster'][k] for k in names)) == 8,
          'Horizon test allocation')
    rng = np.random.default_rng(476624)
    order = [[int(s), str(k)] for k in rng.permutation(names) for s in rng.permutation(SEEDS)]
    proof = {}
    for seed in SEEDS:
        steps = final_check(book, 'adaptive', seed)
        audits = book.parent/'replication'/str(seed)/'adaptive'
        proof[str(seed)] = dict(steps=steps, replay=[digest(audits/f'{i:02}.json') for i in (7, 8)])
    config = dict(version=1, primary=digest(book/'evaluation-plan.json'), nominal=digest(nominal),
                  software={k:digest(Path(__file__).with_name('v3_cycle_'+k+'.py')) for k in SOURCE},
                  original=proof, dev=draws(8, SEEDS[0], True), order=order, gate=GATES[8],
                  change=dict(step=8, original_gae=.995, alternative_gae=1., gamma=1.),
                  rationale='Weak direct terminal coefficient in U at L5. Exploratory, no selection.',
                  policy='Same stage-7 actor, critic, moments, minibatch order, 16 draws and price. '
                         'Change GAE only in the last actor update. Do not change critic labels.',
                  rules='Assess every variant on the 8 original development tasks. Stop each seed '
                        'below 7 successes. No extension. Do not reclassify any failure.',
                  outcome='Alternative minus unmodified adaptive on all 24 held-out tasks per eligible '
                          'seed. Strict Qeff in t/h. Paired 10000 crossed draws, seed 4105. '
                          'With fewer than 3 seeds the contrast is conditional only.')
    if create:
        check(not (book.parent/'confirm').exists(), 'Register before any test exposure')
        root.mkdir(exist_ok=False)
        write(root/'plan.json', config)
    check(load(root/'plan.json') == config, 'Horizon protocol changed')
    return root, config


def normalized(episodes, adv):
    indexes = [e['mask'].sum(-1) > 0. for e in episodes]
    values = [torch.from_numpy(a).float() for a in adv]
    check(len(indexes) == len(values), 'Wrong advantage count')
    all_valid = torch.cat([a[m] for a, m in zip(values, indexes)])
    mean, std = all_valid.mean(), all_valid.std(unbiased=False)
    check(torch.isfinite(std) and std > 1.e-8, 'No advantage variation')
    return [(a-mean)/std for a in values], [float(mean), float(std)]


def counterfactual(y, value, price):
    """Independently verify the two-head MC identity before normalization."""
    regular, labels = advantages(y, value, price, HYPER['gae'])
    full, target = advantages(y, value, price, 1.)
    direct = (labels-value) @ np.array([1., -price])
    check(np.array_equal(target, labels) and np.allclose(full, direct, rtol=1.e-10, atol=1.e-10),
          'Full-return advantage or labels disagree')
    return regular, full, labels


@torch.no_grad()
def replace(episodes, critic, group, reports, price, account):
    old, new = [], []
    for ids in group_indices(len(episodes)):
        b = batch([episodes[i] for i in ids])
        values = critic(b['observation'], b['budget']).numpy()
        for j, i in enumerate(ids):
            key, arrays, _ = group[i]
            _, y = reward(reports[key], arrays['observation'], 'L5', 0.)
            a, z, labels = counterfactual(y, values[j, :len(y)], price)
            check(torch.equal(torch.from_numpy(labels).float(), episodes[i]['labels']),
                  'Different critic labels')
            old.append(a)
            new.append(z)
    standard, origin = normalized(episodes, old)
    check(origin == [account['advantage_mean'], account['advantage_std']] and
          all(torch.equal(a, e['adv']) for a, e in zip(standard, episodes)), 'GAE reconstruction')
    alternative, moments = normalized(episodes, new)
    return [dict(e, adv=a) for a, e in zip(alternative, episodes)], moments


def restored(prev, nominal):
    actor = load_actor(prev/'actor.npz', digest(nominal))
    critic = Value()
    opt = torch.optim.Adam([p for p in actor.parameters() if p.requires_grad], lr=HYPER['lr'])
    val = torch.optim.Adam(critic.parameters(), lr=HYPER['critic_lr'])
    saved = torch.load(prev/'optimizer.pt', map_location='cpu', weights_only=True)
    opt.load_state_dict(saved['actor_opt'])
    val.load_state_dict(saved['value_opt'])
    critic.load_state_dict(saved['value'])
    return actor, critic, opt, val


@torch.no_grad()
def distribution(actor, episodes, trace):
    """Post-update old-to-new KL over the trajectories used to fit this branch."""
    data = {k:dict(active=0, kl_sum=0., square=0.) for k in ('all', 'contact')}
    for ids, post in zip(group_indices(len(episodes)), trace['post']):
        b = batch([episodes[i] for i in ids])
        kl, _, _ = local(actor, b, post)
        valid = b['active'].numpy()
        for k, use in [('all', valid), ('contact', valid & (b['observation'].numpy()[..., 120] > 0.))]:
            data[k]['active'] += int(use.sum())
            data[k]['kl_sum'] += float(kl[use].sum(dtype=float))
            data[k]['square'] += float((b['adv'].numpy()[use].astype(float)**2).sum())
    return data


def fit_group(book, nominal, root, seed, pool, repeat=False):
    path = book/str(seed)/'adaptive'
    prev = path/'save07'
    latest = path/'save08'
    proofs = book.parent/'replication'/str(seed)/'adaptive'
    for i in (7, 8):
        check((proofs/f'{i:02}.json').is_file(), 'Exact original update required')
        repeat_step(book, nominal, proofs/f'{i:02}.json', 'adaptive', seed, i, 1)
    u = load(latest/'update.json')
    folder = book/load(latest/'step.json')['train']
    reports = load(folder/'evaluation.json')
    check(u['hyper'] == HYPER and u['stage'] == 'L5' and u['shaping'] == 0. and
          len(reports) == HYPER['batch'] and load(folder/'protocol.json')['trials'] == draws(8, seed),
          'Not the original final L5 batch')
    group = list(pool.map(extract, [(folder, k, r) for k, r in reports.items()]))
    old, critic, _, _ = restored(prev, nominal)
    episodes, accounting = prepare(reports, {k:v for k, v, _ in group}, old, critic, 'L5', 0., u['price'])
    expected = dict(u['accounting'])
    expected.setdefault('rejected_boundary_proposals', 0)
    check(accounting == expected, 'Different action or advantage recording')
    ablated, moments = replace(episodes, critic, group, reports, u['price'], accounting)
    saved = torch.load(latest/'optimizer.pt', map_location='cpu', weights_only=True)
    dest = root/str(seed)
    dest.mkdir(exist_ok=True)
    entry = dict(plan=digest(root/'plan.json'), seed=seed, parent=u['behavior'], original=u['actor'],
                 rollout=u['rollout'], evidence=u['evidence'], alternative_gae=1., price=u['price'],
                 original_mean_sd=[accounting['advantage_mean'], accounting['advantage_std']],
                 alternative_mean_sd=moments)
    with TemporaryDirectory(prefix='horizon-') as temp:
        for arm, samples in [('original', episodes), ('alternative', ablated)]:
            actor, value, a_opt, v_opt = restored(prev, nominal)
            result = improve(samples, actor, value, a_opt, v_opt, np.random.default_rng([4379, seed, 8]))
            check(same_state(saved['value'], value.state_dict()) and
                  same_state(saved['value_opt'], v_opt.state_dict()),
                  'Claimed advantage-only change also changed the value update')
            model = Path(temp)/(arm+'.npz')
            export(actor, model, digest(nominal))
            entry[arm+'_distribution'] = distribution(actor, samples, result)
            if arm == 'original':
                check(digest(model) == u['actor'] and same_state(saved['actor_opt'], a_opt.state_dict())
                      and same_state(result, u['stats']), 'Unmatched original PPO')
                continue
            check(digest(model) != u['actor'] and torch.equal(actor.slowdown, old.slowdown),
                  'Unchanged policy or changed preview')
            dst = dest/'actor.npz'
            state = dest/'actor_opt.pt'
            if not repeat and not dst.exists():
                with dst.open('xb') as out:
                    out.write(model.read_bytes())
            if not repeat and not state.exists():
                with state.open('xb') as out:
                    torch.save(a_opt.state_dict(), out)
            check(digest(model) == digest(dst) and
                  same_state(torch.load(state, map_location='cpu', weights_only=True), a_opt.state_dict()),
                  'Nonrepeatable alternate actor or moments')
            entry.update(actor=digest(dst), actor_opt=digest(state), stats=result,
                         exact_original=True, same_value_state=True)
    if repeat:
        check(load(dest/'update.json') == entry, 'Different matched update')
        record_once(dest/'replication.json', dict(update=digest(dest/'update.json'), exact=True))
    else:
        record_once(dest/'update.json', entry)
    print('Repeated' if repeat else 'Fitted', seed, entry['actor'][:16], 'KL', entry['stats']['kl'],
          'contact KL sum', entry['alternative_distribution']['contact']['kl_sum'], flush=True)


def fit(book, nominal, jobs, repeat):
    root, _ = register(book, nominal)
    check(not (book.parent/'confirm').exists() and jobs > 0,
          'Use a clean pre-test experiment for both versions of the PPO update')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for s in SEEDS:
            torch.manual_seed(s)
            fit_group(book, nominal, root, s, pool, repeat)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('book', type=Path)
    cli.add_argument('nominal', type=Path)
    cli.add_argument('--mode', choices=('prepare', 'fit', 'repeat'), required=True)
    cli.add_argument('--jobs', type=int, default=2)
    args = cli.parse_args()
    if args.mode == 'prepare':
        register(args.book, args.nominal, True)
    else:
        fit(args.book, args.nominal, args.jobs, args.mode == 'repeat')
