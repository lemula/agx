"""Recompute registered PPO and zero-learning-rate updates from closed evidence.

The simulator is never started. Repeat the entire rollout audit and one update
from its recorded parent, retaining only a check report. The parent optimizer
and the actor it produced are both verified, so equal parent/child pairs can
be chained. Do not accept tolerance-based or rank-based substitutions.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from v3_cycle_batch import assess
from v3_cycle_courses import CURRICULUM, GATES, SEEDS, draws
from v3_cycle_design import TRAINED, read_plan
from v3_cycle_ppo import update
from v3_cycle_replay import load
from v3_cycle_run import digest, identity
from v3_cycle_train import check_update, record_once
from v3_dataset import check

METHODS = (*TRAINED, 'frozen')


def same_state(left, right):
    """Torch archive bytes can depend on serialization, including storage IDs."""
    if type(left) is not type(right):
        return False
    if isinstance(left, torch.Tensor):
        return left.dtype == right.dtype and left.shape == right.shape and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(same_state(v, right[k]) for k, v in left.items())
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(same_state(a, b) for a, b in zip(left, right))
    return left == right


def comparable(record):
    """Pre-quarantine pilot-compatible records have no boundary count (zero)."""
    out = {k:v for k, v in record.items() if k not in ('elapsed_s', 'software', 'optimizer')}
    out['accounting'] = dict(record['accounting'])
    out['accounting'].setdefault('rejected_boundary_proposals', 0)
    return out


def proof(folder):
    # Only reuse a computation if its input hashes, including every archive,
    # still agree. Never infer completion from an actor file alone.
    p = folder/'protocol.json'
    check((folder/'evaluation.json').is_file(), 'No closed evaluation')
    manifests = {}
    for name in load(p)['trials']:
        index = folder/(name+'.index.json')
        check(digest(folder/(name+'.tar.xz')) == load(index)['sha256'], 'Changed recordings')
        manifests[name] = digest(index)
    return dict(protocol=digest(p), evaluation=digest(folder/'evaluation.json'), archives=manifests)


def repeat_step(book, nominal, out, method, seed, number, jobs):
    track = book/str(seed)/method
    prev = track/f'save{number-1:02}' if number > 1 else None
    source = prev/'actor.npz' if prev else book/'start.npz'
    target = track/f'save{number:02}'
    step = load(target/'step.json')
    check((step['seed'], step['method'], step['number'], step['update']) ==
          (seed, method, number, digest(target/'update.json')), 'Changed training step')
    train = book/step['train']
    recorded = check_update(book, target, train, source, method, seed, number, prev)
    files = dict(train=proof(train))
    checkpoint = target/'actor.npz'
    check((digest(source) == digest(checkpoint)) == (method == 'frozen'), 'Wrong no-op arm')
    if number in GATES:
        val = book/step['dev']
        files['dev'] = proof(val)
        check(load(val/'protocol.json')['trials'] == draws(number, seed, True) and
              step['evaluation'] == files['dev']['evaluation'], 'Development assignment')
        rows = load(val/'evaluation.json')
        passed = sum(r['course_pass'] for r in rows.values())
        check(step['total'] == len(rows) == 8 and step['passed'] == passed and
              step['threshold'] == GATES[number] and step['advance'] == (passed/8 >= GATES[number]),
              'Incorrect gate result')
    stamp = dict(step=digest(target/'step.json'), files=files, actor=recorded['actor'],
                 optimizer=recorded['optimizer'], behavior=recorded['behavior'],
                 original_software=recorded['software'])
    if out.exists():
        closed = load(out)
        check(closed['inputs'] == stamp and closed['exact'] and
              all(digest(Path(__file__).with_name('v3_cycle_'+k+'.py')) == v
                  for k, v in closed['software'].items()), 'Reproduction inputs changed')
        return closed
    if number in GATES:
        assess(val, checkpoint, nominal, jobs)
    with TemporaryDirectory(prefix='cycle-replicate-') as tmp:
        repeat = Path(tmp)/'update'
        fresh = update(book, train, repeat, nominal, number, seed, method, prev, jobs)
        # Read normalized on-disk objects, so tuple/list and numpy/json
        # serialization differences cannot obscure a numerical discrepancy.
        check(comparable(recorded) == comparable(load(repeat/'update.json')), 'Different PPO update')
        check(digest(repeat/'actor.npz') == recorded['actor'], 'Different actor bytes')
        states = [torch.load(k/'optimizer.pt', map_location='cpu', weights_only=True)
                  for k in (repeat, target)]
        check(same_state(*states), 'Different Adam moments or critic')
        result = dict(inputs=stamp, exact=True, software=fresh['software'],
                      identical_optimizer_file=fresh['optimizer'] == recorded['optimizer'],
                      boundary_proposals=fresh['accounting']['rejected_boundary_proposals'])
    record_once(out, result)
    return result


def reproduce(book, nominal, out, method, seed, through, jobs=4):
    read_plan(book)
    allocation = load(book/'draws.json')
    check(identity() == allocation['code'] and digest(nominal) == allocation['nominal'] and
          seed in SEEDS and method in METHODS and 1 <= through <= len(CURRICULUM) and jobs > 0,
          'Unassigned replication')
    track = out/str(seed)/method
    track.mkdir(exist_ok=True, parents=True)
    for i in range(1, through+1):
        entry = repeat_step(book, nominal, track/f'{i:02}.json', method, seed, i, jobs)
        print('Exact', method, seed, i, entry['inputs']['actor'][:12], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('book', type=Path)
    parser.add_argument('nominal', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--through', type=int, default=len(CURRICULUM))
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=METHODS)
    parser.add_argument('--seeds', nargs='+', type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    for seed in args.seeds:
        for method in args.methods:
            reproduce(args.book, args.nominal, args.out, method, seed, args.through, args.jobs)


if __name__ == '__main__':
    main()
