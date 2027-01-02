"""Post-study readout experiment, separate from the locked PPO trial.

A low estimate after weighing can end a cycle. Fit an auxiliary regression
*offline* using only the earlier dry sand and gravel training rollouts. Fold
it into the existing penetration readout. No extra sensor, action or model
is deployed. All mass estimates are labels, never features at deployment.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_courses import draws, SEEDS
from v3_cycle_design import artifact, final_check, read_plan
from v3_cycle_replay import file, load
from v3_cycle_run import CycleActor, digest, identity
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_cycle_actor import ALPHA, D_INITIAL, goal_value

RIDGE = .03
OFFSET = .50
SLOPE = .005
PARAMS = ('goal_weight', 'goal_bias')
VARIANTS = ('original', 'level', 'response')


def paired_features(observation, models, before_force, breakout):
    """Use active contact up to the decision causing withdrawal, excluding later motion.

    The native force clock only aligns a separate pre-contact diagnostic.
    Neither that clock nor the supervisor's transition is an input to the actor.
    """
    x = observation
    check(x.ndim == 2 and x.shape[1] == 160 and np.isfinite(x).all() and
          np.isin(x[:, 120], [0., 1.]).all(), 'Bad policy observation')
    idx = np.flatnonzero(x[:, 120] * (np.arange(len(x))*5 <= breakout))
    pre = (before_force-1)//5
    check(len(idx) >= 21 and np.all(np.diff(idx) == 1) and
          0 <= pre < idx[0] and 0 <= breakout-idx[-1]*5 < 5 and
          np.all(x[:idx[-1]+1, 118:120] == 0.), 'Missing contact, reset or available weight')
    output, baseline = [], []
    for model in models:
        model.reset()
        hidden = []
        for j, item in enumerate(x[:idx[-1]+1]):
            model.scores(item)
            if j == pre:
                baseline.append(model.hidden.copy())
            if item[120]:
                hidden.append(model.hidden.copy())
        output.append(np.asarray(hidden))
    return np.stack(output), x[idx, 97]*1.25, np.stack(baseline)


def histories(task):
    folder, name, row, model_paths, nominal = task
    check(row['spec']['medium'] in ('rock', 'sand') and row['spec']['sample'] is not None
          and row['name'] == name and row['exit_ok'] and row['physical']['lpv_solves'] == 0,
          'Only known, on-policy training histories')
    with open_prefix(folder, name) as root:
        with np.load(file(root, 'shadow.npz'), allow_pickle=False) as z:
            check(str(z['actor_sha256']) == row['actor'] and int(z['sample']) == row['spec']['sample']
                  and np.array_equal(z['tick'], np.arange(0, len(z['tick'])*5, 5))
                  and z['reset'][0] and z['reset'].sum() == 1, 'Inconsistent behavior')
            observation = z['observation']
    parents = [CycleActor(path, nominal) for path in model_paths]
    return paired_features(observation, parents, row['native']['native_1n'], row['physical']['breakout']['tick'])


def ridge(x, labels, owner, keep, alpha=RIDGE):
    """Equal total weight for each cycle, intercept unpenalized. Training mask is by cycle."""
    n = len(labels)
    check(x.ndim == 2 and len(x) == len(owner) and owner.dtype.kind in 'iu' and
          np.array_equal(np.unique(owner), np.arange(n)) and labels.shape == (n,) and
          np.isfinite(x).all() and np.isfinite(labels).all() and 0. < alpha and
          keep.shape == (n,) and keep.dtype == bool and keep.sum() >= 2, 'Invalid regression design')
    counts = np.bincount(owner)
    mask = keep[owner]
    who = owner[mask]
    w = (1./counts[who])[:, None]
    features = x[mask].astype(float)
    origin = (w*features).sum(axis=0)/w.sum()
    center = labels[keep].mean()
    a = features-origin
    scale = np.sum(w*a*a)/w.sum()
    check(scale > 0., 'No variation in contact states')
    matrix = (a*w).T@a + alpha*scale*np.eye(x.shape[1])
    coeff = np.linalg.solve(matrix, (a*w).T@(labels[who]-center))
    intercept = center-origin@coeff
    check(np.isfinite(coeff).all() and np.isfinite(intercept), 'Unidentified mass readout')
    return coeff, float(intercept)


def endpoints(values, length, reset):
    """Exact geometric filtering over each independent uninterrupted contact span."""
    check(values.ndim == length.ndim == 1 and length.dtype.kind in 'iu' and
          len(length) and np.all(length > 0) and length.sum() == len(values) and
          np.isfinite(values).all() and np.isfinite(reset), 'Invalid contact series')
    end = np.cumsum(length)
    powers = np.repeat(end, length)-1-np.arange(len(values))
    total = np.add.reduceat(values*ALPHA*(1.-ALPHA)**powers, end-length)
    return total+reset*(1.-ALPHA)**length


def windows(values, length):
    """Filtered goals at 0.5 s, 1.0 s and over the final ten pre-withdrawal decisions."""
    check(values.ndim == length.ndim == 1 and length.dtype.kind in 'iu' and len(length)
          and length.sum() == len(values) and np.all(length >= 21) and
          np.isfinite(values).all(), 'Short or invalid contact span')
    first = np.cumsum(length)-length
    indices = first[:, None]+np.arange(length.max())
    padded = values[np.minimum(indices, len(values)-1)]
    history = np.empty_like(padded, dtype=float)
    previous = np.full(len(length), D_INITIAL)
    for j in range(padded.shape[1]):
        previous = (1.-ALPHA)*previous+ALPHA*padded[:, j]
        history[:, j] = previous
    tail = history[np.arange(len(length))[:, None], length[:, None]-np.arange(1,11)].mean(1)
    return dict(half=history[:,10], second=history[:,20], tail=tail)


def shift_match(base, goal, length):
    """Match the last half-second before withdrawal on the same recorded training histories."""
    check(base.shape == goal.shape and 0. < goal.min() <= goal.max() < 1.25, 'Invalid response target')
    target = windows(goal, length)['tail'].mean()

    def difference(offset):
        return windows(goal_value(base+offset), length)['tail'].mean()-target

    lo, hi = -2., 2.
    check(difference(lo) <= 0. <= difference(hi), 'Unmatched level intervention')
    for _ in range(48):
        mid = (lo+hi)/2.
        if difference(mid) <= 0.:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2.


def regression_report(x, y, length, advance, batches, before, height):
    """Hold each of six exploration batches out of the readout fit.

    The PPO trunk is fixed and has already seen training data. This diagnoses
    predictability on known histories, not generalization of the policy.
    """
    check(length.shape == batches.shape == y.shape and set(batches) == set(range(3, 9))
          and len(advance) == len(x) == length.sum(), 'Wrong known folds')
    idx = np.repeat(np.arange(len(y)), length)
    prediction = np.full(len(x), np.nan)
    baseline = np.full(len(y), np.nan)
    geometry = np.full(len(y), np.nan)
    precontact = np.full(len(y), np.nan)
    for i in range(3, 9):
        use = batches != i
        w, b = ridge(x, y, idx, use)
        prediction[~use[idx]] = x[~use[idx]]@w+b
        baseline[~use] = y[use].mean()
        v, c = ridge(before, y, np.arange(len(y)), use)
        precontact[~use] = before[~use]@v+c
        # Diagnostic comparator only. No heap height is used at inference.
        dx = height[use]-height[use].mean()
        slope = dx@(y[use]-y[use].mean())/(dx@dx)
        geometry[~use] = y[use].mean()+slope*(height[~use]-height[use].mean())
    check(np.isfinite(prediction).all() and np.isfinite(baseline).all(), 'Missing held-fold estimate')
    # The first crossing is identifiable online, unlike a retrospective window average.
    cross = np.full(len(y), -1, dtype=int)
    for i in range(len(y)):
        match = np.flatnonzero((idx == i) & (advance >= .60))
        check(len(match) > 0, 'No 0.6 m comparison')
        cross[i] = match[0]
    rmse = lambda value: float(np.sqrt(np.mean((value-y)**2)))
    last = endpoints(prediction, length, 0.)
    last /= 1.-(1.-ALPHA)**length
    w, b = ridge(x, y, idx, np.ones(len(y), dtype=bool))
    return w, b, dict(rmse_first_060=rmse(prediction[cross]), rmse_last_filtered=rmse(last),
                      rmse_fold_mean=rmse(baseline), predicted_060=prediction[cross].tolist(),
                      predicted_last=last.tolist(), reference=baseline.tolist(),
                      pre_contact=precontact.tolist(), height_only=geometry.tolist(),
                      rmse_pre_contact=rmse(precontact), rmse_height_only=rmse(geometry))


def variant(parent, changes, root, name, nominal):
    values = dict(parent)
    for key, value in changes.items():
        check(key in PARAMS and value.dtype == np.float32 and value.shape == parent[key].shape
              and np.isfinite(value).all(), 'Unapproved parameter change')
        values[key] = value
    out = root/(name+'.npz')
    if not out.exists():
        with out.open('xb') as stream:
            np.savez_compressed(stream, **values)
    verify_variant(parent, out, nominal, changes)
    return digest(out)


def verify_variant(parent, out, nominal, changes):
    CycleActor(out, nominal)
    with np.load(out, allow_pickle=False) as z:
        check(set(z.files) == set(parent) and set(changes).issubset(PARAMS), 'Changed network structure')
        for k, orig in parent.items():
            expected = changes.get(k, orig)
            check(z[k].dtype == expected.dtype and z[k].shape == expected.shape and
                  z[k].tobytes() == expected.tobytes(), 'Unexpected tensor '+k)


def train_one(source, root, s, features, data, nominal, before, height):
    with np.load(source, allow_pickle=False) as z:
        parent = dict(z)
    length, y, batches, advance = data
    x = features.astype(float)
    w, b, cv = regression_report(x, y, length, advance, batches, before, height)
    gw, gb = parent['goal_weight'], parent['goal_bias']
    raw = x@gw+gb[0]
    # g' = g + offset + slope*(mean - (h @ w + b)). Same single recurrent network.
    revised = dict(goal_weight=(gw-SLOPE*w).astype(np.float32),
                   goal_bias=np.asarray([float(gb[0])+OFFSET+SLOPE*(y.mean()-b)], np.float32))
    response = x@revised['goal_weight']+revised['goal_bias'][0]
    check(abs(response-(raw+OFFSET+SLOPE*(y.mean()-x@w-b))).max() < 1.e-5, 'Folding error')
    level = shift_match(raw, goal_value(response), length)
    equal = dict(goal_bias=np.asarray([float(gb[0])+level], np.float32))
    constant = x@gw+equal['goal_bias'][0]
    models = dict(original=digest(source), level=variant(parent, equal, root, 'level'+str(s), nominal),
                  response=variant(parent, revised, root, 'response'+str(s), nominal))
    targets = {}
    parity = {}
    for mode, values in [('original', raw), ('level', constant), ('response', response)]:
        dst = source if mode == 'original' else root/(mode+str(s)+'.npz')
        with np.load(dst, allow_pickle=False) as z:
            zeta = np.einsum('ij,j->i', features, z['goal_weight'])+z['goal_bias'][0]
        deployed = goal_value(zeta.astype(float))
        parity[mode] = float(abs(deployed-goal_value(values)).max())
        check(parity[mode] < 2.e-7, 'Readout and deployed actor differ')
        targets[mode] = windows(deployed, length)
    check(abs(targets['level']['tail'].mean()-targets['response']['tail'].mean()) < 2.e-7 and
          len(set(models.values())) == 3, 'Unmatched target level or duplicate model')
    return dict(seed=s, actors=models, coefficients=w.tolist(), intercept=b, readout=cv,
                shift=float(level), weight_norm=float(np.linalg.norm(w)), max_error_m=parity,
                goals={name:{k:q.tolist() for k,q in v.items()} for name,v in targets.items()})


def examples(book, nominal):
    read_plan(book)
    check(load(book/'draws.json')['nominal'] == digest(nominal), 'Nominal mismatch')
    sources = [artifact(book, 'adaptive'+str(s)) for s in SEEDS]
    rows, tasks = [], []
    for s in SEEDS:
        final_check(book, 'adaptive', s)
        for i in range(3, 9):
            step = load(book/str(s)/'adaptive'/f'save{i:02}'/'step.json')
            folder = book/step['train']
            check(folder.resolve().is_relative_to(book.resolve()) and
                  step['train'].startswith(f'{s}/adaptive/train{i:02}'), 'Unknown course history')
            protocol = load(folder/'protocol.json')
            records = load(folder/'evaluation.json')
            expected = draws(i, s)
            check(protocol['role'] == 'train' and protocol['trials'] == expected and
                  set(records) == set(expected) and not protocol['teacher'], 'Draw mismatch')
            for k, spec in expected.items():
                r = records[k]
                kg = r['physical']['estimate_kg']
                check(r['actor'] == protocol['actor'] and r['spec'] == spec and kg is not None
                      and np.isfinite(kg) and kg > 0., 'Missing known weight label')
                rows.append(dict(seed=s, batch=i, key=k, kg=kg, actor=r['actor'], height=spec['height'],
                                 physical_mean=r['physical']['payload_kg'], passed=r['passed'],
                                 breakout=r['physical']['breakout']['tick'], contact=r['physical']['contact_tick'],
                                 force=r['native']['native_1n'], medium=spec['medium'],
                                 folder=str(folder.relative_to(book)), source=digest(folder/(k+'.index.json'))))
                tasks.append((folder, k, r, sources, digest(nominal)))
    check(len(rows) == 288, 'Incomplete training set')
    return rows, tasks, sources


def fit(book, nominal, root, workers):
    check(workers > 0, 'Positive worker count required')
    rows, tasks, sources = examples(book, nominal)
    with ProcessPoolExecutor(workers) as pool:
        inputs = list(pool.map(histories, tasks))
    counts = np.array([len(a) for h, a, pre in inputs])
    data = counts, np.array([r['kg'] for r in rows]), np.array([r['batch'] for r in rows]), np.hstack(
        [a for h, a, pre in inputs])
    networks = {}
    root.mkdir(parents=True, exist_ok=True)
    for i, s in enumerate(SEEDS):
        matrix = np.concatenate([h[i] for h, a, pre in inputs])
        before = np.stack([pre[i] for h, a, pre in inputs]).astype(float)
        networks[str(s)] = train_one(sources[i], root, s, matrix, data, digest(nominal),
                                     before, np.array([r['height'] for r in rows]))
        v = networks[str(s)]
        print('Readout',s,'level',v['shift'],'RMSE',
              [v['readout'][k] for k in ('rmse_first_060','rmse_last_filtered','rmse_fold_mean')])
    info = dict(analysis='Post hoc supervised readout, separate from unmodified PPO scores',
                parents=digest(book/'draws.json'), nominal=digest(nominal), code=identity(),
                software=digest(Path(__file__)), examples=rows, contacts=counts.tolist(), seeds=networks,
                offset=OFFSET, slope=SLOPE, ridge=RIDGE, response_label='lift force estimated kg')
    record_once(root/'fit.json', info)
    return info


def run(book, nominal, root, workers, replicate=False):
    root = root.resolve()
    # A new experiment directory, separate from the locked training and evaluation tree.
    check(not root.is_relative_to(book.resolve().parent) and
          not book.resolve().is_relative_to(root), 'Use an independent results directory')
    if not replicate:
        check(not root.exists() or (root/'fit.json').exists(), 'Use a fresh fit directory')
        return fit(book, nominal, root, workers)
    original = load(root/'fit.json')
    with TemporaryDirectory(prefix='v3-readout-') as temp:
        copy = fit(book, nominal, Path(temp), workers)
        check(original == copy, 'Readout reproduction mismatch')
        for mode in VARIANTS[1:]:
            for s in SEEDS:
                name = mode+str(s)+'.npz'
                check(digest(root/name) == digest(Path(temp)/name), 'Checkpoint differs')
    record_once(root/'replication.json', dict(fit=digest(root/'fit.json'), exact=True))
    return original


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ('book', 'nominal', 'root'):
        cli.add_argument(k, type=Path)
    cli.add_argument('--jobs', type=int, default=3)
    cli.add_argument('--replicate', action='store_true')
    opt = cli.parse_args()
    run(opt.book, opt.nominal, opt.root, opt.jobs, opt.replicate)
