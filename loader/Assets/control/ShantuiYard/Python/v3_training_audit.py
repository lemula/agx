"""Recompute policy inputs, accepted commands and training credits from all PPO batches."""
import argparse
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_curriculum import training
from v3_rl import signals, load_policy, stack, validate_collection
from v3_travel_data import check, fingerprint, load, replay, metrics


def read(path):
    return json.loads(path.read_text())


def audit_batch(folder, i, nominal, offset, first_loaded, *, objective='adaptive'):
    batch = folder/f'train{i:02}'
    previous = folder/(f'ppo{i:02}' if i else 'initial')/'actor.npz'
    model = folder/f'ppo{i+1:02}'
    change = read(model/'update.json')
    check(objective in ('adaptive', 'single', 'fixed', 'guard') and
          change.get('objective', 'adaptive') == objective, 'Changed value objective')
    if objective == 'guard':
        from v3_curriculum import GUARD_WEIGHT
        check(change['guard_weight'] == GUARD_WEIGHT and
              all(0. <= t['expected_speed_fraction'] <= 1. for t in change['trace']),
              'Changed auxiliary speed objective')
    previous_price = read(previous.with_name('update.json'))['next_rho'] if i else 2.5
    check(previous_price == change['rho'], 'Broken time-price chain')
    check(all(len(record['value_mse']) == (1 if objective == 'single' else 2)
              for record in change['trace']), 'Unexpected number of value heads')
    protocol = read(batch/'protocol.json')
    electric = bool(change.get('electric'))
    cases = training(i, offset, loaded=i >= first_loaded, paired=electric)
    check(protocol['role'] == 'train' and protocol['trials'] == cases
          and set(change['trials']) == set(protocol['trials'])
          and change['seed'] == 72100+offset+i, 'Unexpected training assignment')
    check(change['model_sha256'] == fingerprint(model/'actor.npz')
          and change['source_sha256'] == fingerprint(previous) == protocol['actor_sha256']
          and change['protocol_sha256'] == fingerprint(batch/'protocol.json'),
          'Broken checkpoint lineage')
    active = []
    rows = {}
    strict = bool(change.get('strict'))
    for key, expected in change['trials'].items():
        e = load(batch, key, previous, nominal)
        error = replay(e, previous, nominal)
        stat = metrics(batch, key, e, error)
        sequence, result = signals(e, strict=strict, electric=electric)
        active.append(sequence)
        for name in ('success', 'duration_s', 'decisions', 'x', 'y', 'corrected_pct', 'lateral_rmse_m'):
            check(abs(result[name]-expected[name]) < 2.e-5,
                  f'{batch.name}/{key}: changed credit or action alignment ({name})')
        rows[key] = dict(result, final_criteria=stat['passed'], reason=stat['reason'],
                         active_steps=stat['steps'], replay_error=error, prefix_sha256=stat['prefix_sha256'],
                         carry_mm=stat['carry_peak_mm'], stop_ok=stat['stops_ok'],
                         speed_ok=stat['truth_stops_ok'], independent_rmse_m=stat['spatial_rmse'][0])
    actor = load_policy(previous, fingerprint(nominal)).eval()
    from v3_travel_backend import SPREAD
    check(protocol.get('runtime') == change.get('sampling') and protocol.get('runtime') in (None, SPREAD),
          'Wrong sampling protocol')
    actor.conditional_speed = protocol.get('runtime') == SPREAD
    parity = validate_collection(actor, stack(active))
    check(sum(r['decisions'] for r in rows.values()) == change['train_steps'], 'Wrong active step count')
    ratio = sum(r['x'] for r in rows.values())/sum(r['y'] for r in rows.values())
    new_price = 2.5 if objective == 'fixed' else .8*change['rho']+.2*ratio
    check(abs(ratio-change['ratio']) < 1.e-5 and
          abs(new_price-change['next_rho']) < 1.e-5, 'Incorrect time price')
    info = dict(sha256=change['model_sha256'], source=change['source_sha256'], steps=change['train_steps'],
                strict=strict, electric=electric, replay=parity, ratio=ratio,
                rho=change['rho'], next_rho=change['next_rho'],
                trace=change['trace'], examples=len(rows), success=sum(r['success'] for r in rows.values()),
                finished=sum(r['finished'] for r in rows.values()),
                passed=sum(r['final_criteria'] for r in rows.values()),
                corrected_pct=float(np.average([r['corrected_pct'] for r in rows.values()],
                                               weights=[r['active_steps'] for r in rows.values()])),
                trials=rows)
    print('batch', i, 'decisions', info['steps'], 'reward success', info['success'],
          'complete', info['finished'], 'final criteria', info['passed'], flush=True)
    return info


def audit(root, nominal, rounds, out, reserve=0):
    import torch
    torch.set_num_threads(1)
    previous = None
    batches = {}
    for stage, n, seed, lower, calibration in [
            ('', 5, 0, 4, 'initial.json'), ('transfer', 3, 4000, 0, 'optimization.json'),
            ('adaptive', rounds, 8000, 0, 'equilibrium.json'),
            ('reserve', reserve, 12000, 0, 'disturbance.json')]:
        if not n:
            continue
        folder = root/stage
        meta = read(folder/'initial'/calibration)
        check(meta['actor_sha256'] == fingerprint(folder/'initial/actor.npz')
              and meta.get('parent') == previous, 'Unverified group transition')
        for index in range(n):
            key = f'{stage or "warm"}/{index+1:02}'
            record = audit_batch(folder, index, nominal, seed, lower)
            batches[key] = record
            previous = record['sha256']
    total = {k: sum(r[k] for r in batches.values()) for k in
             ('examples', 'steps', 'success', 'finished', 'passed')}
    total.update(updates=len(batches), max_kl=max(r['trace'][-1]['kl'] for r in batches.values()),
                 active_ticks=sum(t['active_steps'] for r in batches.values() for t in r['trials'].values()),
                 max_error=max(t['replay_error'] for r in batches.values() for t in r['trials'].values()))
    write(out, dict(total=total, batches=batches))
    print(total, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'nominal', 'output'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--rounds', type=int, default=6)
    parser.add_argument('--reserve', type=int, default=0)
    args = parser.parse_args()
    audit(args.root, args.nominal, args.rounds, args.output, args.reserve)
