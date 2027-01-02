"""Matched material diagnostics with synthetic faulting traces, no simulator."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from test_v3_cycle_audit import records
from test_v3_cycle_material import FORCE, GRID, setup_grid, write
from v3_cycle_leakage import _mismatch_upper, analyze
from v3_cycle_reference import TEACHER
from v3_cycle_run import digest, plan, trial


def _csv(path, records):
    with path.open('w', newline='') as f:
        out = csv.DictWriter(f, fieldnames=records[0])
        out.writeheader()
        out.writerows(records)


def arm(path, seed, medium, *, teacher=False, onset=120, change=None, signal=False, settle=False,
        subthreshold=None, n=235, gain=None, disable='', late=False, probe=4, invalid=None):
    """Use a rejected terminal tick even when inventory measurements exist."""
    path.parent.mkdir(parents=True)
    def file(suffix):
        return Path(f'{path}.{suffix}')

    route = json.dumps(plan('S'))
    file('plan.json').write_text(route)
    spec = trial('S', medium, 1., seed, disable=disable)
    manifest = path.parent/'protocol.json'
    if teacher:
        file('run.json').write_text(json.dumps(spec))
    else:
        (path.parent/'plan_S.json').write_text(route)
        manifest.write_text(json.dumps(dict(teacher=False, actor='b'*64, scope='full', code={},
                                            nominal='a'*64, trials={path.name: spec}, max_ticks=15500,
                                            rate_hz=20)))
        file('run.json').write_text(json.dumps(dict(name=path.name, protocol_sha256=digest(manifest))))
    grid = setup_grid(path, site='S02', medium=medium)
    if settle:
        grid[30][6] += .005
        write(path, 'medium.csv', GRID, grid)
    rows, exe, sparse = records(n)
    truth, forces = [], []
    phase = 'Prepare'
    for k, (r, q) in enumerate(zip(rows, exe)):
        r['stage_pre'] = phase
        if k == n:
            phase = 'Fault'
        elif k == 2:
            phase = 'Scan'
        elif k == probe:
            phase = 'Probe'
        elif onset is not None and k == onset+9:
            phase = 'Cut'
        elif gain is not None and k == 220:
            phase = 'Tip'
        elif gain is not None and k == 230:
            phase = 'Verify'
        r['cmd']['stage'] = q['stage'] = phase
        r['supervisor'] = dict(teacher=TEACHER if teacher else 'isolated-cycle-v1')
        if teacher:
            del r['travel']
        if k == change:
            q['speed_cmd'] = r['cmd']['speed'] = 1.e-8
        carried = gain if gain is not None and k > 220 else 0.
        r['obs']['hopper_kg'] = carried
        truth.append(dict(sparse[0], tick=k, stage=phase, cmd=r['cmd']['speed'], scan_tick=k,
                          cloud_tick=k, image_tick=k, sensor_seed=seed, start_x=-10., start_y=-12.8,
                          start_yaw=0., scale_kg=carried, h03_kg=carried, h03_inside=carried,
                          carried_kg=0., bucket_kg=0.))
        active = onset is not None and k >= onset and k != invalid
        f = (2. if medium == 'sand' else 3.) if active else 0.
        forces.append([k, 0, 0, 0, 0, .2 if k == subthreshold else 0, 0, 0, 0, int(active), f])
    file('obs.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in rows))
    _csv(file('csv'), truth)
    _csv(file('exec.csv'), exe)
    write(path, 'contact.csv', FORCE, forces)
    tick = np.arange(0, n+1, 5)
    x = np.zeros((len(tick), 160), dtype=np.float32)
    x[:, 7] = np.sin(tick)
    if onset is not None:
        x[(tick > onset+9) & (tick < onset+53), 120] = 1.
        x[tick >= onset, 11] = float(medium == 'rock')  # post-contact canary
    if signal:
        x[1:21, 159] = 1.
    if late:
        x[23, 159] = 1.
    shadow = dict(observation=x, tick=tick, nominal_sha256='a'*64)
    if not teacher:
        shadow.update(action=np.zeros((len(tick), 4)), sample=-1, reset=tick == 0,
                      actor_sha256='b'*64, goals=np.tile([.7, .8 if medium == 'sand' else .9], (len(tick), 1)))
    np.savez(file('shadow.npz'), **shadow)
    return path


class Leakage(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, key=1, a=None, b=None):
        return (arm(self.root/str(key)/'a'/'first', key, 'sand', **(a or {})),
                arm(self.root/str(key)/'b'/'second', key, 'rock', **(b or {})))

    def test_prefix_exclusive_and_future_duration_is_not_a_feature(self):
        pairs = {str(i): self.make(i, b=dict(n=261+i)) for i in range(1, 5)}
        r = analyze(pairs)
        json.dumps(r, allow_nan=False)
        audit = r['pairs']['1']['prefix']
        self.assertEqual(audit['prefix_decisions'], 24)
        self.assertEqual(audit['first_input_difference'], 120)
        self.assertTrue(audit['identical_actions'])
        leak = r['leakage']
        self.assertEqual(leak['observed_ba_ceiling'], .5)
        self.assertAlmostEqual(leak['iid_ba_upper95'], 1-.5*.05**.25)
        for model in leak['probes'].values():
            self.assertEqual(model['balanced_accuracy'], .5)
            self.assertIsNone(model['descriptive_ci95'])
            self.assertEqual(model['by_template'], dict.fromkeys(pairs, .5))

    def test_known_leak_and_probe_scope(self):
        pairs = {str(i): self.make(i, b=dict(signal=True)) for i in range(1, 5)}
        r = analyze(pairs)
        self.assertEqual(r['pairs']['1']['prefix']['input_columns'], [159])
        self.assertFalse(r['leakage']['indistinguishable_on_observed_prefixes'])
        for model in r['leakage']['probes'].values():
            self.assertEqual(model['balanced_accuracy'], 1.)
        late = analyze({'late': self.make(5, b=dict(late=True))})
        self.assertEqual(late['leakage']['identical_input_pairs'], 0)
        self.assertIsNone(late['leakage']['probes']['linear']['balanced_accuracy'])
        self.assertIsNone(late['summary']['fixed_command_ms']['250']['metrics'])

    def test_exact_receipts_end_at_first_unequal_command(self):
        r = analyze({'only': self.make(b=dict(change=145))})
        record = r['pairs']['only']
        self.assertEqual(record['prefix']['fixed_post_onset_s'], .25)
        self.assertTrue(record['prefix']['matched_at_native_onset'])
        self.assertEqual(record['fixed_command_ms']['250']['b_minus_a']['penetration_mean_n'], 1.)
        self.assertIsNone(record['fixed_command_ms']['500'])
        self.assertEqual(record['closed_loop_ms']['500']['b_minus_a']['penetration_mean_n'], 1.)
        self.assertEqual(record['timing']['a']['cut_tick'], 129)
        self.assertEqual(record['timing']['a']['active_tick'], 130)
        self.assertAlmostEqual(record['goals']['b_minus_a']['0ms_goal_m'], .1)
        self.assertIsNone(record['goals']['b_minus_a']['500ms_goal_m'])
        changed = analyze({'two': self.make(2, b=dict(change=119))})
        self.assertEqual(changed['leakage']['identical_receipt_pairs'], 0)
        self.assertIsNone(changed['pairs']['two']['fixed_command_ms']['250'])

    def test_stricter_prefix_and_no_contact(self):
        pairs = {'early': self.make(b=dict(subthreshold=90)), 'missing': self.make(2, b=dict(onset=None))}
        r = analyze(pairs)
        self.assertEqual(r['pairs']['early']['prefix']['prefix_ticks'], 90)
        self.assertEqual(r['pairs']['early']['timing']['b']['native_tick'], 120)
        self.assertIsNone(r['pairs']['missing']['prefix']['identical_inputs'])
        self.assertEqual(r['leakage']['missing_prefix_pairs'], 1)
        self.assertEqual(r['leakage']['probe_pairs'], 0)
        self.assertEqual(r['summary']['closed_loop_ms']['500']['missing'], 1)

    def test_validity_masks_and_shared_feature_clock(self):
        pairs = {str(i): self.make(i, b=dict(invalid=146, probe=7)) for i in range(1, 5)}
        r = analyze(pairs)
        self.assertEqual(r['leakage']['probes']['linear']['balanced_accuracy'], .5)
        self.assertEqual(r['pairs']['1']['prefix']['feature_ticks'], [10, 105])
        self.assertEqual(r['summary']['fixed_command_ms']['250']['metrics']['penetration_mean_n']['n'], 4)
        long = r['summary']['fixed_command_ms']['500']['metrics']
        self.assertEqual(long['penetration_mean_n']['n'], 0)
        self.assertIsNone(long['penetration_mean_n']['mean_b_minus_a'])
        self.assertEqual(long['penetration_samples']['mean_b_minus_a'], -1.)
        self.assertEqual(long['mean_speed_cmd']['mean_b_minus_a'], 0.)

    def test_settling_does_not_automatically_prove_a_leak(self):
        r = analyze({'case': self.make(b=dict(settle=True))})
        self.assertEqual(r['geometry_exact_pairs'], 0)
        self.assertTrue(r['leakage']['indistinguishable_on_observed_prefixes'])
        self.assertAlmostEqual(r['pairs']['case']['geometry']['approach']['height_gap_m'], .005)
        self.assertIsNone(r['pairs']['case']['fixed_command_ms']['250'])

    def test_teacher_no_targets_or_automatic_credit_on_failure(self):
        measured = dict(teacher=True, n=335, gain=822.)
        r = analyze({'pair': self.make(a=measured, b=dict(teacher=True))})
        pair = r['pairs']['pair']
        self.assertIsNone(pair['prefix']['identical_actions'])
        self.assertIsNone(pair['goals']['a']['0ms_goal_m'])
        self.assertEqual(pair['delivery']['a']['kg'], 822.)
        self.assertIsNone(pair['delivery']['b']['kg'])
        self.assertIsNone(pair['delivery']['b_minus_a']['kg'])
        self.assertIsNone(r['summary']['delivery']['metrics']['kg']['mean_b_minus_a'])
        self.assertEqual(pair['terminal'], ['Fault', 'Fault'])

    def test_fail_closed_on_mixed_or_reused_draws(self):
        a, b = self.make()
        c, d = self.make(2)
        for bad in ({'aa': (a, a)}, {'mixed': (a, d)}, {'one': (a, b), 'again': (a, b)},
                    {'one': (a, b), 'flipped': (d, c)},
                    {'one': self.make(3, b=dict(disable='lift'))}):
            with self.assertRaises(ValueError):
                analyze(bad)
        self.assertIsNone(_mismatch_upper(0, 0))
        self.assertEqual(_mismatch_upper(4, 4), 1.)
        self.assertAlmostEqual(_mismatch_upper(1, 2), .95**.5)

    def test_bootstrap_resamples_whole_templates(self):
        pairs = {str(k): self.make(k, a=dict(n=335, gain=800.), b=dict(n=335, gain=800.+k))
                 for k in range(1, 9)}
        r = analyze(pairs, bootstrap=300, seed=5)
        forward = r['summary']['delivery']['metrics']['kg']
        reverse = analyze(dict(reversed(pairs.items())), bootstrap=300, seed=5)
        self.assertEqual(reverse, r)
        self.assertEqual(forward['n'], 8)
        self.assertEqual(forward['mean_b_minus_a'], 4.5)
        self.assertLess(forward['ci95'][0], 4.5)
        self.assertGreater(forward['ci95'][1], 4.5)


if __name__ == '__main__':
    unittest.main()
