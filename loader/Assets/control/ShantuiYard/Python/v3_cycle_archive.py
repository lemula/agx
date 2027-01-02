"""Lossless per-rollout archives for a long-running batch on a small local disk."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
import time

from v3_cycle_run import digest, execute, write

CHANNELS = ('csv', 'exec.csv', 'obs.jsonl', 'fixture.csv', 'medium.csv', 'drive.csv',
            'contact.csv', 'shadow.npz', 'plan.json', 'run.json', 'log')


def files(name, teacher=False):
    if not name.isascii() or not name.isalnum():
        raise ValueError('Invalid episode name')
    return {f'{name}.{ext}' for ext in CHANNELS if not (teacher and ext == 'drive.csv')}


def archive(folder, name):
    return folder/(name+'.tar.xz')


def pack(source, dest, name, teacher=False):
    """Seal only a fresh scratch recording. Do not delete or overwrite the source."""
    items = files(name, teacher)
    if {p.name for p in source.glob(name+'.*')} != items:
        raise ValueError('Missing or extra sensor streams')
    path = archive(dest, name)
    raw = {k: digest(source/k) for k in items}
    with tarfile.open(path, 'x:xz', preset=4) as tar:
        for k in sorted(items):
            if (source/k).is_symlink() or not (source/k).is_file():
                raise ValueError('Expected regular experiment output')
            tar.add(source/k, arcname=k, recursive=False)
    write(dest/(name+'.index.json'), dict(sha256=digest(path), members=raw))


@contextmanager
def open_prefix(folder, name):
    """Yield a verified private read-only input location, or a raw development prefix."""
    folder = Path(folder)
    protocol = json.loads((folder/'protocol.json').read_text())
    spec = protocol['trials'][name]
    items = files(name, protocol['teacher'])
    path = archive(folder, name)
    if not path.exists():
        if not (folder/(name+'.run.json')).is_file():
            raise ValueError('No completed raw or archived episode')
        yield folder/name
        return
    meta = json.loads((folder/(name+'.index.json')).read_text())
    if set(meta['members']) != items or digest(path) != meta['sha256']:
        raise ValueError('Corrupt experiment ledger')
    with TemporaryDirectory(prefix='v3-replay-') as tmp:
        out = Path(tmp)
        for k in ('protocol.json', 'plan_'+spec['program']+'.json'):
            shutil.copyfile(folder/k, out/k)
        with tarfile.open(path, 'r:xz') as tar:
            seen = set()
            for item in tar:
                key = item.name
                if (not item.isfile() or key not in items or key in seen or
                        not 0 < item.size < 192*1024*1024):
                    raise ValueError('Invalid evidence archive member')
                seen.add(key)
                with tar.extractfile(item) as src, (out/key).open('xb') as dst:
                    shutil.copyfileobj(src, dst)
                if digest(out/key) != meta['members'][key]:
                    raise ValueError('Recording digest mismatch')
            if seen != items:
                raise ValueError('Truncated episode')
        yield out/name


def preserve_launch_failure(work, out, name):
    """Retry only Mono's pre-rollout socket abort. Never replace a physical trial."""
    log, proc = work/(name+'.log'), work/(name+'.run.json')
    if (not proc.is_file() or not log.is_file() or
            set(work.glob(name+'.*')) != {log, proc} or
            json.loads(proc.read_text())['unity'] != -6 or
            b'ToFileDescriptor' not in log.read_bytes()):
        return False
    evidence = out/'.launch'/name
    evidence.mkdir(exist_ok=True, parents=True)
    for index in range(3):
        folder = evidence/str(index)
        if not folder.exists():
            work.rename(folder)
            return True
    return False


def publish_recording(work, out, name, protocol):
    """Verify closure before making the index visible. Resume without a new drive."""
    channels = files(name, protocol['teacher'])
    plans = {'protocol.json', 'plan_'+protocol['trials'][name]['program']+'.json'}
    paths = list(work.iterdir())
    if (work.is_symlink() or {p.name for p in paths} != channels | plans or
            any(p.is_symlink() or not p.is_file() for p in paths) or
            any(digest(work/k) != digest(out/k) for k in plans)):
        raise RuntimeError('Incomplete or changed acquisition. Original files retained.')
    run = json.loads((work/(name+'.run.json')).read_text())
    if run['name'] != name or run['protocol_sha256'] != digest(out/'protocol.json'):
        raise RuntimeError('Unrelated rollout')
    path, index = archive(out, name), out/(name+'.index.json')
    if index.exists() or path.is_symlink():
        raise RuntimeError('Trial already indexed or not a regular archive')
    with TemporaryDirectory(prefix='.seal-', dir=out) as tmp:
        folder = Path(tmp)
        for k in plans:
            shutil.copyfile(work/k, folder/k)
        if path.exists():
            # Interrupted after publishing the data but before the index.
            # Reconstruct an index from the original raw files and require
            # the existing archive to reproduce all of them exactly.
            os.link(path, archive(folder, name))
            write(folder/index.name, dict(sha256=digest(path), members={k:digest(work/k) for k in channels}))
        else:
            pack(work, folder, name, protocol['teacher'])
        with open_prefix(folder, name) as extracted:
            for k in channels:
                if digest(extracted.parent/k) != digest(work/k):
                    raise RuntimeError('Round-trip check failed')
        if not path.exists():
            os.link(archive(folder, name), path)
        if not os.path.samefile(archive(folder, name), path):
            raise RuntimeError('Conflicting archive')
        os.link(folder/index.name, index)
    # Restrict cleanup to known, newly created files from this run. If the
    # editor generated any other evidence keep it and report the divergence.
    for item in channels | plans:
        (work/item).unlink()
    work.rmdir()


def collect(out, actor, nominal, project, domain, name, protocol, editor):
    """Never lose an interrupted run. Keep the staging copy until verified end to end."""
    work = out/'.acquiring'/name
    files(name, protocol['teacher'])  # validate the prefix before any file operation
    if shutil.disk_usage(out).free < 7*1024**3:
        raise RuntimeError('Disk reserve reached')
    if work.exists():
        return publish_recording(work, out, name, protocol)
    if list(out.glob(name+'.*')):
        raise RuntimeError('Trial exists')
    while True:
        work.mkdir(exist_ok=False, parents=True)
        for k in ('protocol.json', 'plan_'+protocol['trials'][name]['program']+'.json'):
            shutil.copyfile(out/k, work/k)
        try:
            execute(work, actor, nominal, project, domain, name, protocol, editor)
            break
        except RuntimeError:
            if not preserve_launch_failure(work, out, name):
                raise
            time.sleep(1.5)
    publish_recording(work, out, name, protocol)
