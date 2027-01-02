"""Quarantine a post-terminal editor crash without turning it into negative reward.

Only training may re-acquire a physically complete but process-invalid draw.
A normal exit, including a physical fault, is never eligible. The original
batch, its assignment and every receipt remain available for a strict audit.
"""
import os
import shutil

from v3_cycle_archive import archive, open_prefix
from v3_cycle_batch import assess
from v3_cycle_replay import load, file
from v3_cycle_run import digest, write
from v3_dataset import check


def teardown(report, log):
    if report['exit_ok'] or report['unity'] != -6:
        return False
    quit_at = log.rfind(b'EditorApplication.quitting:')
    cleanup = log.rfind(b'##utp:{"type":"MemoryLeaks"')
    return (0 < quit_at < cleanup and any(symptom in log[cleanup:] for symptom in (
        b'corrupted double-linked list', b'double free or corruption', b'corrupted size',
        b'malloc():', b'invalid pointer', b'ToFileDescriptor')))


def quarantine(batch, actor, nominal, jobs):
    protocol = load(batch/'protocol.json')
    check(protocol['role'] == 'train' and not protocol['teacher'], 'No retry of evaluation results')
    results, _ = assess(batch, actor, nominal, jobs, samples=False)
    rejected = [k for k, r in results.items() if not r['exit_ok']]
    check(rejected, 'No failed process')
    for k in rejected:
        with open_prefix(batch, k) as prefix:
            log = file(prefix, 'log').read_bytes()
            check(teardown(results[k], log), 'Not a proven post-terminal editor crash')
    proof = dict(protocol=digest(batch/'protocol.json'), assessment=digest(batch/'evaluation.json'),
                 quarantined=rejected,
                 originals={k:digest(batch/(k+'.index.json')) for k in results})
    write(batch/'quarantine.json', proof)


def follow(batch):
    """Hardlinks to verified immutable archives only. All bad draws keep their exact seeds."""
    while (batch/'quarantine.json').is_file():
        audit = load(batch/'quarantine.json')
        p = load(batch/'protocol.json')
        check(p['role'] == 'train' and not p['teacher'] and
              audit['protocol'] == digest(batch/'protocol.json') and
              audit['assessment'] == digest(batch/'evaluation.json') and
              audit['quarantined'] == [k for k,r in load(batch/'evaluation.json').items()
                                        if not r['exit_ok']], 'Altered quarantine record')
        fresh = batch/'reacquired'
        fresh.mkdir(exist_ok=True)
        for item in [batch/'protocol.json', *batch.glob('plan_*.json')]:
            dst = fresh/item.name
            if not dst.exists():
                shutil.copyfile(item, dst)
            check(digest(dst) == digest(item), 'Changed task')
        for k in p['trials']:
            if k in audit['quarantined']:
                continue
            index = batch/(k+'.index.json')
            check(digest(index) == audit['originals'][k], 'Changed index')
            for src in (archive(batch, k), index):
                dst = fresh/src.name
                if not dst.exists():
                    os.link(src, dst)
                check(os.path.samefile(src, dst), 'Unrelated training draw')
        batch = fresh
    return batch


def duplicate_check(selected):
    """Differences are reported, never used to choose the most favorable run."""
    while selected.name == 'reacquired':
        origin = selected.parent
        meta = load(origin/'quarantine.json')
        if not (origin/'comparison.json').exists():
            rows = {}
            for k in meta['quarantined']:
                before, after = (load(f/(k+'.index.json'))['members'] for f in (origin, selected))
                rows[k] = dict(before=before, after=after, identical={
                    name:before[name] == after[name] for name in before
                    if name.endswith(('.csv', '.obs.jsonl'))})
            write(origin/'comparison.json', rows)
        selected = origin
