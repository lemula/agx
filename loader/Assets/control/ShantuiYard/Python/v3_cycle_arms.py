"""Exact parameter lesions; no alternative actuation path or safety modification."""
import numpy as np

from v3_cycle_run import CycleActor, digest
from v3_dataset import check

NEURONS = ('head.4.weight', 'head.4.bias', 'goal_weight')
GAINS = ('log_gain', 'equilibrium_mm', 'log_turn', 'work_log')
STRUCTURE = ('slowdown', 'log_std', 'schema', 'nominal_sha256', 'format')


def transform(source, nominal, target, intervention='prior', initial=None):
    """Return the list of tensors changed under an explicitly declared intervention.

    prior: silence the four recurrent logits and set the penetration goal to its
    bias. Keep all analytic observation feedback. no_preview: remove the preview
    feature without changing the physical route cap. base_gains: hold the
    GRU and target head fixed but remove PPO updates to the feedback gains.
    base_network: retain only those gain updates; keep the initial network.
    """
    nominal_id = digest(nominal)
    CycleActor(source, nominal_id)
    with np.load(source, allow_pickle=False) as data:
        original = dict(data)
    modified = dict(original)
    if intervention == 'prior':
        for key in NEURONS:
            modified[key] = np.zeros_like(original[key])
    elif intervention == 'no_preview':
        modified['slowdown'] = np.zeros_like(original['slowdown'])
    elif intervention in ('base_gains', 'base_network'):
        CycleActor(initial, nominal_id)
        with np.load(initial, allow_pickle=False) as data:
            check(set(original) == set(data.files) and
                  all(np.array_equal(data[k], original[k]) for k in STRUCTURE), 'Different parent family')
            selected = (GAINS if intervention == 'base_gains' else
                        set(original)-set(STRUCTURE)-set(GAINS)-{'cycle_sigma'})
            for key in selected:
                modified[key] = data[key]
    else:
        raise ValueError('Unknown parameter intervention')
    changed = sorted(k for k in original if not np.array_equal(original[k], modified[k]))
    check(changed, 'Empty policy comparison')
    with target.open('xb') as stream:
        np.savez_compressed(stream, **modified)
    CycleActor(target, nominal_id)
    return dict(intervention=intervention, parent=digest(source), result=digest(target),
                changed=changed, initial=digest(initial) if initial else None)
