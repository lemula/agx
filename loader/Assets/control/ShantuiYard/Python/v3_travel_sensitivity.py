"""Observation-matched sensitivities. Does not claim counterfactual rollouts."""
import argparse
import json
from pathlib import Path

import numpy as np

from v3_collect import write
from v3_travel_data import load, TravelActor, fingerprint, ACTION_SCALE, DELTA, check
from shantui_yard.v3_rl_actor import latent


def sensitivity(e, checkpoint, nominal):
    base = TravelActor(checkpoint, fingerprint(nominal))
    clear = TravelActor(checkpoint, fingerprint(nominal))
    no_force = TravelActor(checkpoint, fingerprint(nominal))
    indices = set(e.ticks[::5]//5)
    check(e.spec['sample'] is None and e.spec['mode'] == 'policy', 'Deterministic policy required')
    changes = {key: [] for key in ('clear_memory', 'remove_residual', 'zero_modulation')}
    for i, x in enumerate(e.shadow['observation']):
        without = x.copy()
        without[138:150] = 0.
        clear.reset()
        nominal_action = base.step(x)
        values = {'clear_memory': clear.step(x), 'remove_residual': no_force.step(without),
                  'zero_modulation': np.tanh(latent(x, np.zeros(4), base.params['log_gain'],
                                                   equilibrium_mm=base.equilibrium_mm, log_turn=base.log_turn))}
        check(np.allclose(nominal_action, e.shadow['action'][i], atol=1.e-6), 'Policy mismatch')
        if i in indices:
            for k, action in values.items():
                changes[k].append((nominal_action-action)*ACTION_SCALE/(5*DELTA))
    return {k: np.asarray(data) for k, data in changes.items()}


def zero_modulation(checkpoint, nominal, out):
    """Frozen ablation for physical tests, preserving every feedback coefficient.

    This is a different checkpoint for comparison, never a runtime switch.
    """
    model = TravelActor(checkpoint, fingerprint(nominal))
    with np.load(checkpoint, allow_pickle=False) as data:
        params = dict(data)
    for key in ('head.4.weight', 'head.4.bias'):
        params[key] = np.zeros_like(params[key])
    out.mkdir(exist_ok=False, parents=True)
    actor = out/'actor.npz'
    np.savez_compressed(actor, **params)
    control = TravelActor(actor, fingerprint(nominal))
    for x in np.random.default_rng(332).uniform(-1., 1., (64, 160)).astype(np.float32):
        np.testing.assert_array_equal(control.scores(x), np.zeros(4))
    for key in set(model.params)-{'head.4.weight', 'head.4.bias'}:
        np.testing.assert_array_equal(control.params[key], model.params[key])
    write(out/'ablation.json', dict(source=fingerprint(checkpoint), actor_sha256=fingerprint(actor),
                                    changed=['head.4.weight', 'head.4.bias']))


def analyze(folder, checkpoint, nominal, output):
    protocol = json.loads((folder/'protocol.json').read_text())
    all_cases = {}
    for name in protocol['trials']:
        e = load(folder, name, checkpoint, nominal)
        key = 'loaded' if e.loaded else 'empty'
        for condition, delta in sensitivity(e, checkpoint, nominal).items():
            all_cases.setdefault(key, {}).setdefault(condition, []).append(delta)
    summary = {}
    for task, interventions in all_cases.items():
        summary[task] = {}
        for condition, blocks in interventions.items():
            changes = abs(np.vstack(blocks))
            summary[task][condition] = dict(steps=len(changes), mean=changes.mean(0).tolist(),
                                            p95=np.percentile(changes, 95, axis=0).tolist(),
                                            maximum=changes.max(0).tolist(),
                                            over_1pct=int((changes.max(1) > .01).sum()))
    write(output, dict(sha256=fingerprint(checkpoint), matched_observations=summary,
                       units='fraction of 50 ms slew budget, no physical counterfactual'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder', 'actor', 'nominal', 'out'):
        parser.add_argument(key, type=Path)
    parser.add_argument('--ablation', type=Path, help='Also export the zero modulation comparator')
    args = parser.parse_args()
    analyze(args.folder, args.actor, args.nominal, args.out)
    if args.ablation:
        zero_modulation(args.actor, args.nominal, args.ablation)
