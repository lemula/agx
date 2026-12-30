"""Audit one post-terminal editor abort before an update. No implicit retries.

Only for unfinished training batches, with all workers stopped. The original
trace and log stay local. The small proof may accompany a redacted archive.
"""
import argparse
import csv
import json
from pathlib import Path
import re
import shutil

import numpy as np

from check_dispatch import read_trace
from v3_collect import write
from v3_trace import check, read_pairs
from v3_travel_run import digest


def pending(folder, role):
    check(not (folder/'evaluation.json').exists(), 'Already evaluated')
    if role == 'train' and re.fullmatch(r'train[0-9]{2}', folder.name):
        result = folder.parent/f'ppo{int(folder.name[-2:])+1:02}'
    elif (role == 'fit' and folder.name == 'rollouts' and re.fullmatch(r'p[0-9]+', folder.parent.name)
          and re.fullmatch(r'g[0-9]{2}', folder.parent.parent.name)):
        result = folder.parent.parent/'ranking.json'
    else:
        raise ValueError('Not a training or parameter-search batch')
    check(not result.exists(), 'Update or ranking already exists')


def evidence(folder, key, protocol):
    spec = protocol['trials'][key]
    with (folder/f'{key}.obs.jsonl').open() as obs, (folder/f'{key}.exec.csv').open() as exe:
        _, actions, *_ = read_pairs(obs, csv.DictReader(exe), travel=True)
        exe.seek(0)
        for row in csv.DictReader(exe):
            last = row['stage']
    trace = read_trace(folder/f'{key}.csv')
    t = len(actions)
    final = trace[-1]['stage']
    check(trace[-1]['tick'] == t and last == final and final in ('Complete', 'EmptyComplete') and
          all(row['sensor_seed'] == spec['seed'] for row in trace), 'Unfinished or wrong episode')
    with np.load(folder/f'{key}.shadow.npz', allow_pickle=False) as data:
        check(str(data['actor_sha256']) == protocol['actor_sha256'] and
              str(data['nominal_sha256']) == protocol['nominal_sha256'] and
              int(data['sample']) == (spec['sample'] or -1) and
              np.array_equal(data['tick'], np.arange(0, t+1, 5)), 'Mismatched sampling record')
    markers = (f'Haul {t/100.:.2f}s #1 {final} ', 'Application is shutting down...',
               'Cleanup mono', 'corrupted double-linked list')
    text = (folder/f'{key}.log').read_text(errors='replace')
    for marker in markers:
        _, found, text = text.partition(marker)
        check(bool(found), 'No matching allocator failure during cleanup')
    return '\n'.join(markers)+'\n'


def quarantine(root, batch, key, *, exclude=None):
    root = root.resolve(strict=True)
    folder = (root/batch).resolve(strict=True)
    check(key.isalnum() and folder.is_relative_to(root) and folder != root and
          folder.relative_to(root).parts[0] != 'excluded', 'Invalid trial path')
    src = folder/'protocol.json'
    policy = json.loads(src.read_text())
    pending(folder, policy['role'])
    files = {folder/f'{key}.{s}' for s in ('csv', 'drive.csv', 'exec.csv', 'fixture.csv', 'plan.json',
                                          'run.json', 'obs.jsonl', 'shadow.npz', 'log')}
    check(files == set(folder.glob(key+'.*')) and all(
        p.is_file() and not p.is_symlink() and p.stat().st_size > 0 for p in files | {src}),
        'Missing, linked or extra files')
    meta = json.loads((folder/f'{key}.run.json').read_text())
    check(key in policy['trials'] and meta['name'] == key and meta['unity'] == -6 and
          meta['protocol_sha256'] == digest(src), 'Not a recorded allocator abort')
    excerpt = evidence(folder, key, policy)
    record = dict(directory=str(folder.relative_to(root)), case=key,
                  reason='Allocator failure after terminal, before update or ranking',
                  sha256={p.name: digest(p) for p in sorted(files) if p.suffix != '.log'})
    if exclude is not None:
        base = root/'excluded'
        check(exclude.isalnum() and not base.is_symlink(), 'Invalid exclusion path')
        dest = base/exclude
        dest.mkdir(parents=True)
        shutil.copyfile(src, dest/'protocol.json')
        text = dest/f'{key}.shutdown.txt'
        text.write_text(excerpt, encoding='utf-8')
        record['sha256'][text.name] = digest(text)
        write(dest/'proof.json', record)
        # A same-filesystem move preserves the raw log. Never unlink source
        # evidence. A partial move leaves both locations visible to an audit.
        for p in sorted(files):
            p.rename(dest/p.name)
        check(all(digest(dest/name) == h for name, h in record['sha256'].items()), 'Changed archive')
    return record


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('batch', type=Path)
    parser.add_argument('key')
    parser.add_argument('--exclude', metavar='UNUSED_ID', help='Move originals into a new local archive')
    args = parser.parse_args()
    print(json.dumps(quarantine(args.root, args.batch, args.key, exclude=args.exclude), indent=2))
