"""Build or verify local data-only V3 archives. No log directories, Unity files or credentials."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(stream):
    return hashlib.file_digest(stream, 'sha256').hexdigest()


def paths(root, full):
    pilot = json.loads((root/'pilot.json').read_text())
    base = ['pilot.json', 'schema.json', 'nominal.json', 'fields_160.csv']
    for p in pilot['trials']:
        base.append(p+'.policy.npz')
    if (root/'bc/actor.npz').is_file():
        base.extend('bc/'+k for k in ('actor.npz', 'metrics.json', 'protocol.json', 'checks.json'))
    if full:
        trials = set(json.loads((root/'design.json').read_text()))
        base.extend(['calibration.json', 'design.json', 'findings.json', 'cycles.csv',
                     'contact_residuals.csv', 'paired_response.csv', 'depth_audit.csv',
                     'shadow_report.json'])
        for name in ('pilot.png', 'residuals.png', 'empty.png', 'provenance.json', 'repeatability.json',
                     'legacy/comparison.json', 'initial/shadow_report.json', 'initial/bc/metrics.json'):
            if (root/name).is_file():
                base.append(name)
        for group in ('', 'shadow', 'bc_shadow', 'verification', 'observer_only',
                      'native_only', 'repeat_same', 'both', 'repeat', 'legacy'):
            folder = root/group
            if not folder.is_dir():
                continue
            if group and group != 'legacy':
                base.append(group+'/design.json')
            if group != 'legacy':
                base.extend(str((folder/('plan_'+code+'.json')).relative_to(root))
                            for code in ('S', 'R', 'SR', 'RS'))
            for csv in sorted(folder.glob('*.exec.csv')):
                trial = csv.name.split('.')[0]
                require(trial.isalnum() and trial in trials, 'Unrecognized trial name')
                for ext in ('csv', 'exec.csv', 'fixture.csv', 'obs.jsonl', 'plan.json',
                            'report.json', 'run.json', 'quality.json', 'signals.npz',
                            'policy.npz', 'shadow.npz', 'contact.csv'):
                    p = folder/f'{trial}.{ext}'
                    if p.is_file():
                        base.append(str(p.relative_to(root)))
        if (root/'legacy/comparison.json').is_file():
            for name in ('sand', 'rock', 'mixed'):
                base.extend(f'legacy/{name}.{ext}' for ext in ('csv', 'plan.json', 'report.json'))
        if (root/'ballast/summary.json').is_file():
            base.extend(('ballast/summary.json', 'ballast/holds.csv'))
            for mass in (0, 200, 400, 600):
                base.append(f'ballast/{mass}/design.json')
                base.append(f'ballast/{mass}/plan_S.json')
                for trial in ('e11', 'e12', 'e13'):
                    base.extend(f'ballast/{mass}/{trial}.{ext}' for ext in
                                ('csv', 'ballast.csv', 'exec.csv', 'fixture.csv', 'obs.jsonl', 'plan.json', 'run.json'))
        if (root/'ablation/summary.json').is_file():
            base.extend(('ablation/protocol.json', 'ablation/summary.json', 'ablation/comparison.csv'))
            for seed in range(1429, 1434):
                for mode in ('all', 'drop'):
                    base.extend(f'ablation/{seed}_{mode}/{ext}' for ext in
                                ('protocol.json', 'metrics.json', 'actor.npz'))
        if (root/'short/summary.json').is_file():
            from v3_short_check import CASES, SECTIONS
            base.extend('short/'+k for k in (*SECTIONS, 'plan_S.json', 'ledger.csv', 'summary.json', 'freeze.json'))
            for trial in CASES:
                base.extend(f'short/{trial}.{ext}' for ext in
                            ('csv', 'exec.csv', 'fixture.csv', 'obs.jsonl', 'plan.json', 'run.json', 'shadow.npz'))
                if trial[0] in 'br':
                    base.append(f'short/labels/{trial}.npz')
            for key in ('refit', 'recovery'):
                base.extend(f'short/{key}/{ext}' for ext in ('protocol.json', 'metrics.json', 'actor.npz'))
    if (root/'README_CN.md').is_file():
        base.append('README_CN.md')
    return sorted(set(base))


def pack(root, dest, full):
    folder = Path(__file__).resolve().parent
    rev = subprocess.check_output(['git', '-C', str(folder), 'rev-parse', 'HEAD'], text=True).strip()
    files = {}
    with ZipFile(dest, 'x', compression=ZIP_DEFLATED, compresslevel=5) as z:
        for name in paths(root, full):
            p = root/name
            require(p.is_file() and p.resolve().is_relative_to(root.resolve()) and not p.is_symlink(),
                    'Unsafe or missing entry '+name)
            with p.open('rb') as f:
                files[name] = digest(f)
            z.write(p, name, compress_type=ZIP_STORED if name.endswith(('.npz', '.png')) else ZIP_DEFLATED)
        manifest = dict(format='shantui-v3-2', source_commit=rev,
                        contents='reproduction' if full else 'policy', sha256=files)
        z.writestr('manifest.json', json.dumps(manifest, indent=2, ensure_ascii=False)+'\n')
    verify(dest)


def verify(path):
    with ZipFile(path) as z:
        manifest = json.loads(z.read('manifest.json'))
        files = manifest['sha256']
        require(manifest['format'] == 'shantui-v3-2' and
                sorted(z.namelist()) == sorted([*files, 'manifest.json']), 'Unexpected archive members')
        for name, ref in files.items():
            require(not Path(name).is_absolute() and '..' not in Path(name).parts and '\\' not in name
                    and not name.endswith('.log'), 'Unexpected member path')
            with z.open(name) as stream:
                require(digest(stream) == ref, 'Hash mismatch in '+name)
        pilot = json.loads(z.read('pilot.json'))
        schema = json.loads(z.read('schema.json'))
        require(len(set(pilot['trials'])) == len(pilot['trials']) == 20 and
                files['nominal.json'] == pilot['nominal_sha256'] and len(schema['fields']) == 160,
                'Incomplete pilot')
        if 'bc/actor.npz' in files:
            protocol = json.loads(z.read('bc/protocol.json'))
            require(json.loads(z.read('bc/metrics.json'))['model_sha256'] == files['bc/actor.npz']
                    and protocol['nominal_sha256'] == files['nominal.json']
                    and all(files[k+'.policy.npz'] == v for k, v in protocol['sha256'].items()),
                    'Inconsistent frozen BC training data or weights')
        if 'ballast/summary.json' in files:
            require(json.loads(z.read('ballast/summary.json'))['nominal_sha256'] == files['nominal.json'],
                    'Unexpected ballast nominal response')
        if 'ablation/summary.json' in files:
            extra = json.loads(z.read('ablation/summary.json'))
            require(len(extra['models']) == 10 and all(files[f'ablation/{trial}/actor.npz'] == value
                    for trial, value in extra['models'].items()), 'Unexpected matched BC model')
            for trial, value in extra['evaluation_sha256'].items():
                prefix = '' if trial in pilot['trials'] else 'verification/'
                require(files[prefix+trial+'.policy.npz'] == value, 'Unexpected ablation evaluation input')
        if 'short/summary.json' in files:
            short = json.loads(z.read('short/summary.json'))
            require(short['nominal'] == files['nominal.json'] and short['matched_handover'] and
                    short['models'] == {k: files[k+'/actor.npz'] for k in ('bc', 'short/refit', 'short/recovery')}
                    and short['runs'] == sum(k.startswith('short/') and k.endswith('.exec.csv') for k in files),
                    'Unexpected isolated short-leg result')
            lock = json.loads(z.read('short/freeze.json'))
            require(all(files[k] == v for k, v in lock['files'].items()), 'Changed short-leg check')
            for key in ('refit', 'recovery'):
                plan = json.loads(z.read(f'short/{key}/protocol.json'))
                require(all(files[k] == v for k, v in plan['hashes'].items()), 'Changed short-leg training data')
        counts = np.zeros(3, dtype=np.int64)
        for trial in pilot['trials']:
            with np.load(io.BytesIO(z.read(trial+'.policy.npz')), allow_pickle=False) as d:
                require(set(d.files) == {'observation', 'next_observation', 'target', 'physical_target',
                                         'mask', 'tick', 'reset', 'ramp_rmse'}, 'Unexpected data field')
                x, nxt, t, mask, reset = [d[k] for k in ('observation', 'next_observation', 'target', 'mask', 'reset')]
                n = len(t)
                require(x.shape == nxt.shape == (n, 160) and t.shape == mask.shape == (n, 4)
                        and mask.dtype == reset.dtype == np.bool_ and reset.shape == (n,) and reset[0]
                        and x.dtype == t.dtype == nxt.dtype == np.float32
                        and np.array_equal(d['tick'], np.arange(n)*5)
                        and np.array_equal(x[1:], nxt[:-1]) and np.isfinite(nxt).all()
                        and np.isfinite(x).all() and np.max(abs(x)) <= 5. and np.max(abs(nxt)) <= 5.
                        and np.isfinite(t).all() and abs(t).max() <= 1.0001
                        and np.allclose(t*schema['action_scale'], d['physical_target'], atol=1.e-7, rtol=0)
                        and np.all((x[:, 69]*t[:, 0])[mask[:, 0]] >= 0.)
                        and np.isfinite(d['ramp_rmse']).all(), 'Failed policy validation for '+trial)
                counts += [int(reset.sum()), n, int(mask.all(1).sum())]
        require(counts.tolist() == [pilot[k] for k in ('loads', 'windows', 'usable')], 'Incorrect totals')
    with path.open('rb') as f:
        print(path.name, len(files), 'files', counts.tolist(), 'SHA256', digest(f))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('policy', 'full', 'verify'))
    parser.add_argument('path', type=Path, help='An archive to verify, or source directory for packing')
    parser.add_argument('--output', type=Path, help='New ZIP path')
    args = parser.parse_args()
    if args.action == 'verify':
        verify(args.path)
    else:
        if not args.output:
            parser.error('Specify a fresh output path')
        pack(args.path, args.output, args.action == 'full')
