"""Audit a frozen BC actor on teacher states and independent, read-only shadow runs."""
import argparse
from pathlib import Path

import numpy as np
import torch

from v3_bc import (Actor, ID, SPLITS, baselines, check, evaluate, fingerprint, load_torch,
                   names, read_buckets, score, write_json)
from v3_dataset import ACTION_SCALE, Nominal, SCALES, normalize, process
from v3_validate import paired_audit, read, shadow_check


def screen(x, action):
    """One-step offline proposal audit, without forecasting any vehicle state.

    This checks simple sign, rest, slew and absolute stroke limits only.
    It is not the simulator's full independent physical protection chain.
    """
    previous = x[:, 122:126]*[2., .3, .52, .15]
    missing = x[:, ID['exec_lag_1_valid']] < .5
    previous[missing] = 0.
    previous[missing, 2:] = x[missing, 82:84]*[.45, .15]
    lower, upper = np.array([-2., -.3, -.05, -.15]), np.array([2., .3, .52, .115])
    check(np.all((previous >= lower-1.e-6) & (previous <= upper+1.e-6)),
          'Previous target outside command range')
    previous = np.clip(previous, lower, upper)
    request = action*ACTION_SCALE
    limit = np.array([.09, .07, .0042, .00575])
    candidate = request.copy()
    candidate[:, 2:] += previous[:, 2:]
    gear = x[:, ID['gear']]
    invalid = (x[:, ID['path_valid']] < .5) | (candidate[:, 0]*gear < 0.)
    candidate[invalid, 0] = 0.
    bounded = previous+np.clip(candidate-previous, -limit, limit)
    bounded = np.clip(bounded, lower, upper)
    bounded[:, 2:] -= previous[:, 2:]
    # Compare with the original unprojected actor in the same action units.
    altered = abs(bounded-request) > 1.e-6
    return (bounded/ACTION_SCALE).astype(np.float32), altered


def diagnostic(x, y, m, pred):
    bounded, changed = screen(x, pred)
    speed = y[:, 0]*ACTION_SCALE[0]
    hold = m[:, 0] & (abs(speed) < .005)
    creep = hold & (abs(pred[:, 0]*ACTION_SCALE[0]) > .04)
    # Post-hoc sensitivity only. Reuse the ordinary LPV 25 mm stop zone
    # if the last action can reach zero within one 50 ms slew budget.
    # Report suppressed teacher nudges as well as any remaining creep.
    intended = end_stop(x)
    at_end = intended & m[:, 0]
    final = bounded.copy()
    final[intended, 0] = 0.
    return dict(gru_raw=score(x, y, m, pred), gru_screened=score(x, y, m, bounded),
                gru_terminal_sensitivity=score(x, y, m, final), end_stop_windows=int(at_end.sum()),
                suppressed_nudges=int((at_end & (abs(speed) >= .005) & (abs(speed) <= .06)).sum()),
                suppressed_motion=int((at_end & (abs(speed) > .06)).sum()),
                changed_by_channel=changed.sum(0).tolist(), changed_windows=int(changed.any(1).sum()),
                creep_with_path=int((creep & (x[:, ID['path_valid']] > .5)).sum()),
                creep_without_path=int((creep & (x[:, ID['path_valid']] < .5)).sum()),
                **{k: score(x, y, m, v) for k, v in baselines(x).items()})


def end_stop(x):
    remaining = ID['remaining_m']
    return ((x[:, ID['path_valid']] > .5) & (x[:, ID['stop_required']] > .5) &
            (x[:, remaining]*SCALES[remaining] < .025) & (x[:, ID['exec_lag_1_valid']] > .5) &
            (abs(x[:, ID['exec_lag_1_speed']]*ACTION_SCALE[0]) <= .09))


@torch.inference_mode()
def compare(folder, name, model, actor_path, digest):
    with np.load(folder/f'{name}.shadow.npz', allow_pickle=False) as data:
        obs, ticks = data['observation'], data['tick']
        reset, actual, times = data['reset'], data['bc'], data['inference_ms']
        check(str(data['bc_sha256']) == fingerprint(actor_path), 'Changed model during rollout')
        check(str(data['nominal_sha256']) == digest, 'Nominal model changed')
    expected = np.empty((len(ticks), 4), dtype=np.float32)
    check(actual.shape == expected.shape and reset.shape == ticks.shape and reset[0]
          and np.isfinite(actual).all() and np.all(np.abs(actual) <= 1.)
          and times.shape == ticks.shape and np.all(np.isfinite(times) & (times >= 0.)),
          'Invalid proposal, reset or timer')
    boundaries = np.r_[np.flatnonzero(reset), len(ticks)]
    for i, j in zip(boundaries, boundaries[1:]):
        expected[i:j] = model(torch.from_numpy(obs[i:j]).unsqueeze(0))[0].numpy()
    # Compare to both PyTorch and an independent replay of the serial NumPy backend.
    engine = Actor(actor_path, digest)
    repeat = np.empty_like(expected)
    for i, x in enumerate(obs):
        if reset[i]:
            engine.reset()
        repeat[i] = engine.step(x)
    err = abs(actual-expected)
    check(np.array_equal(actual, repeat), 'Inconsistent serial actor')
    check(err.max() < 2.e-5, 'PyTorch vs NumPy mismatch')
    with np.load(folder/f'{name}.policy.npz', allow_pickle=False) as p:
        n = len(p['tick'])
        check(np.array_equal(ticks[:n], p['tick']) and np.array_equal(reset[:n], p['reset'])
              and np.allclose(obs[:n], p['observation'], rtol=0, atol=1.e-6), 'Shadow phase misalignment')
        metrics = diagnostic(obs[:n], p['target'], p['mask'], actual[:n])
    return dict(name=name, vectors=len(ticks), windows=n, resets=int(reset.sum()), numpy_identical=True,
                torch_max_abs=float(err.max()), torch_rmse=float(np.sqrt(np.mean(err**2))),
                inference_ms_p50_p95_p99_max=np.percentile(times, [50, 95, 99, 100]).tolist(), **metrics)


def verify(root, model_dir, shadows, additional):
    model_path = model_dir/'actor.npz'
    protocol = read(model_dir/'protocol.json')
    digest = fingerprint(root/'nominal.json')
    check(protocol['nominal_sha256'] == digest and protocol['splits'] == {k: names(v) for k, v in SPLITS.items()},
          'Changed model or data split')
    metrics = read(model_dir/'metrics.json')
    check(fingerprint(model_path) == metrics['model_sha256'], 'Unexpected actor hash')
    for name, hash_value in protocol['sha256'].items():
        check(fingerprint(root/f'{name}.policy.npz') == hash_value, 'Changed training or evaluation data')
    model = load_torch(model_path, digest)
    nominal = Nominal.load(root/'nominal.json')
    result = dict(model_sha256=fingerprint(model_path), online=[], observation_checks=[], metrics={})
    for group, trials in protocol['splits'].items():
        buckets = read_buckets(root, trials)
        scores, pred = evaluate(model, buckets)
        check(np.allclose(scores['gru']['rmse'], metrics['metrics'][group]['gru']['rmse'],
                          rtol=1.e-5, atol=1.e-8), 'Saved model does not reproduce BC metrics')
        x, y, m = [torch.cat([getattr(b, k) for b in buckets]).numpy() for k in ('x', 'y', 'mask')]
        result['metrics'][group] = diagnostic(x, y, m, np.vstack(pred))
    for name in shadows:
        folder = root/'bc_shadow'
        result['observation_checks'].append(shadow_check(root, folder, name, native=False))
        process(folder, name, nominal, nominal_file=root/'nominal.json')
        result['online'].append(compare(folder, name, model, model_path, digest))
    if additional:
        # Previously uncollected engineering checks stay outside the 20-run learning set.
        folder = root/'verification'
        check(not set(additional).intersection(protocol['sha256']), 'Reused demonstration')
        runs = []
        for name in additional:
            runs.append(process(folder, name, nominal, nominal_file=root/'nominal.json'))
            with np.load(folder/f'{name}.signals.npz', allow_pickle=False) as s:
                offline = normalize(s['si'][::5])
            with np.load(folder/f'{name}.shadow.npz', allow_pickle=False) as a:
                check(np.array_equal(a['tick'], np.arange(len(offline))*5) and
                      np.array_equal(offline, a['observation']), 'Additional trial encoder mismatch')
            result['online'].append(compare(folder, name, model, model_path, digest))
        result['additional_pairs'] = paired_audit(folder, runs)
        buckets = read_buckets(folder, additional)
        scores, pred = evaluate(model, buckets)
        x, y, m = [torch.cat([getattr(b, k) for b in buckets]).numpy() for k in ('x', 'y', 'mask')]
        result['metrics']['additional'] = dict(diagnostic(x, y, m, np.vstack(pred)), windows=scores['windows'])
    write_json(model_dir/'checks.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--shadows', nargs='*', default=[])
    parser.add_argument('--additional', nargs='*', default=[])
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = verify(args.folder, args.model or args.folder/'bc', args.shadows, args.additional)
    print(result['metrics']['held_out']['gru_raw'])
    print('Verified read-only GRU vectors:', sum(r['vectors'] for r in result['online']))
