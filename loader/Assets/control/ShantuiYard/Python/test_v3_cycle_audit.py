"""Independent evidence checks, with synthetic windows only. No simulator required."""
from collections import Counter
import csv
import importlib.util
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from v3_collect import plan
from v3_cycle_audit import EXEC, _Audit, _carry, _gate, _stop, audit
import v3_cycle_prior_fit as prior


def records(n):
    """A stopped, rejected simulation. No fabricated successful dispatch."""
    rows, exe, truth = [], [], []
    for k in range(n+1):
        stage = 'Prepare' if k < n else 'Fault'
        m = dict(x=0., y=-7.8, yaw=0., gamma=0., speed=0., wheel_speed=0., lift=.070, curl=.095,
                 left_n=23000., right_n=23000., curl_n=0., split=0., lip_height=1., heel_height=.8,
                 reach=5., enabled=True, valid=True, clear=True, stop=False, scales_ready=False,
                 free_height=1., hopper_kg=0., hopper_id='', obstacle_tick=k, scan=None,
                 stamp=dict(sec=k//100, nanosec=k%100*10000000))
        c = dict(speed=0., rate=0., lift=m['lift'], curl=m['curl'], cycle=1, delivered=0, stage=stage,
                 hold=k == n, done=k == n, success=False, reason='guard' if k == n else '',
                 waiting=False, detour=False)
        rows.append(dict(tick=k, cycle_pre=1, stage_pre='Prepare', obs=m, cmd=c,
                         travel=dict(writer='cycle'), path_pre=None,
                         sensor_ticks={key: k for key in ('scan', 'points', 'camera/image_raw',
                                                          'hopper/depth', 'imu', 'free_height')}))
        e = dict.fromkeys(EXEC, 0)
        e.update(tick=k, cycle=1, accepted=int(k < n), stage=stage, lip_y=1., lift=.070,
                 curl=.095, left_n=23000., right_n=23000.)
        e.update({a+'_cmd': c[a] if k < n else '' for a in ('speed', 'rate', 'lift', 'curl')})
        exe.append(e)
        if k % 5 == 0 or k == n:
            fields = ('tick', 'cycle', 'stage', 'speed', 'wheel_speed', 'lift', 'curl', 'gamma', 'split',
                      'lip_x', 'lip_y', 'lip_z', 'hits', 'traffic_hits', 'left_n', 'right_n', 'curl_n')
            truth.append(dict({a: e[a] for a in fields}, source='S02', receiver='H03', solves=0,
                              heel_y=.8, cmd=0., rate=0., delivered=0, x=0., y=-7.8, est_x=0., est_y=-7.8,
                              est_yaw=0., est_speed=0., depth_m=1., scale_kg=0.,
                              scan_tick=k, cloud_tick=k, image_tick=k))
    return rows, exe, truth


def window(rows, exe, truth):
    return _Audit(plan('S')['steps'][0], rows, exe, truth, None, Counter(cycle=len(rows)))


def digging():
    """An isolated pressure pulse, then braking, clearance and reversal."""
    rows, exe, truth = records(164)
    phases = (['Lower']*55+['Scan']+['Approach']*89+['Probe']*8+
              ['Cut']*3+['Fill']*4+['Breakout']*4+['Reverse'])
    truth[0].update(stage='Approach', entry_x=0., entry_y=5., entry_yaw=0.)
    for k, row in enumerate(rows):
        row.update(stage_pre=phases[k], supervisor=dict(entry=[0., 5., 0.]))
        row['cmd']['stage'] = phases[k+1] if k < 164 else 'Fault'
        m = row['obs']
        m.update(lift=-.048, curl=-.035, lip_height=.08, heel_height=.08,
                 speed=.45 if 56 <= k <= 152 else 0., scan=[.4]*5)
        if k >= 145:
            m.update(left_n=45000., right_n=45000.)
        if k >= 160:
            m.update(lift=.028, curl=.082, lip_height=.82, heel_height=.53)
    return rows, exe, truth


def extraction():
    """A prefix ending at Seal, followed by a separate fault. No discharge record."""
    rows, exe, truth = records(165)
    stages = ['Prepare', 'ToBay', 'Start', 'Lower', 'Scan', 'Approach', 'Probe',
              'Cut', 'Fill', 'Breakout', 'Reverse'] + ['Weigh']*20 + ['Seal', 'ExitBay', 'Fault']
    for i, (q, stage) in enumerate(zip(truth, stages)):
        q.update(stage=stage, x=.05, y=-5.58, yaw=pi/2, entry_x=.05, entry_y=2.2,
                 entry_yaw=pi/2, entry_curl=-.035, face_tick=25, face_slope=.66, toe_m=1.,
                 marker=2, lip_z=1.2 if stage == 'Approach' else 2.2, lip_x=.05,
                 toe_y=2.2, h03_kg=0., carried_kg=800., bucket_kg=790. if stage == 'Weigh' else 0.,
                 curl=.095 if stage == 'Weigh' else -.035, estimate_kg=700., clearance_m=1.)
    rows[155]['stage_pre'] = 'Weigh'
    run = window(rows, exe, truth)
    run.report.update(contact_tick=35, weigh_tick=155, breakout={'tick': 45}, reverse_tick=50,
                      sufficient_estimate=True, estimate_kg=700.)
    return run


class Join(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.rows, self.exe, self.truth = records(7)
        for name in ('trial.plan.json', 'plan_S.json'):
            (self.folder/name).write_text(json.dumps(plan('S')))

    def read(self):
        with (self.folder/'trial.obs.jsonl').open('w') as stream:
            for row in self.rows:
                stream.write(json.dumps(row)+'\n')
        for name, data in (('trial.csv', self.truth), ('trial.exec.csv', self.exe)):
            with (self.folder/name).open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        return audit(self.folder/'trial', self.folder/'plan_S.json')

    def test_failure_is_not_missing_and_never_credited(self):
        r = self.read()
        self.assertEqual(r['ticks'], 7)
        self.assertFalse(any(r[k] for k in ('pass', 'tipped', 'weighed', 'parked')))
        self.assertTrue(all(r[k] is None for k in ('kg', 'lift_mm', 'curl_mm', 'estimate_kg')))
        self.assertIn('guard', r['reason'])
        json.dumps(r, allow_nan=False)

    def test_rejection_without_a_new_sensor_frame_never_becomes_success(self):
        self.rows.pop()
        self.assertIn('sensor frame rejected', self.read()['reason'])
        self.exe[-1]['stage'] = self.truth[-1]['stage'] = 'Complete'
        with self.assertRaises(ValueError):
            self.read()

    def test_corrupt_frames_are_not_scored_as_a_physical_failure(self):
        for item, change in [
            (self.exe[1], {'tick': 0}), (self.exe[2], {'accepted': 0}),
            (self.exe[-1], {'speed_cmd': 0.}), (self.exe[1], {'curl': .096}),
            (self.exe[1], {'speed_cmd': .2}), (self.exe[1], {'speed': float('nan')}),
            (self.rows[4], {'stage_pre': 'Tip'}), (self.rows[5]['sensor_ticks'], {'imu': 6}),
            (self.truth[1], {'cmd': .01}), (self.truth[-1], {'stage': 'Complete'}),
        ]:
            with self.subTest(change=change), patch.dict(item, change), self.assertRaises(ValueError):
                self.read()
        self.truth.pop()
        with self.assertRaises(ValueError):
            self.read()

    def test_single_bucket_and_approved_assignment_required(self):
        for name in ('R', 'SR'):
            (self.folder/'trial.plan.json').write_text(json.dumps(plan(name)))
            with self.assertRaises(ValueError):
                self.read()

    def test_hits_solver_and_handover_including_terminal(self):
        self.exe[-1]['hits'] = self.truth[-1]['hits'] = 1
        self.rows[-1]['travel']['writer'] = 'suffix'
        self.truth[1]['solves'] = 1
        r = self.read()
        self.assertEqual(r['hits'], 1.)
        for issue in ('Collision', 'LPV solver', 'single-actor ownership'):
            self.assertIn(issue, r['reason'])


class PhysicalWindows(unittest.TestCase):
    def test_contact_and_previous_receipt_are_causal(self):
        rows, exe, truth = digging()
        r = window(rows, exe, truth)
        r.scoop()
        self.assertEqual((r.report['contact_tick'], r.report['reverse_tick']), (152, 163))
        self.assertNotIn('Reverse without four clear samples', r.errors)
        # The receipt at 159, not the new requested speed at 160, controls
        # whether the first clear sample is eligible.
        exe[159]['speed_cmd'] = .03
        blocked = window(rows, exe, truth)
        blocked.scoop()
        self.assertEqual(blocked.errors['Reverse without four clear samples'], 163)
        rows[145]['obs'].update(left_n=23000., right_n=23000.)
        short = window(rows, exe, truth)
        short.scoop()
        self.assertIsNone(short.report['contact_tick'])
        self.assertEqual(short.errors['Cut without matching contact confirmation'], 152)

    def test_braking_overshoot_is_measured_not_relabelled_as_forward_cut(self):
        rows, exe, truth = digging()
        rows[159]['obs']['x'] = 1.26
        rows[160]['obs']['x'] = 1.31
        r = window(rows, exe, truth)
        r.scoop()
        self.assertEqual(r.report['exit_bound']['axes'], ['lip'])
        self.assertAlmostEqual(r.report['after_breakout']['lip_m'], .05)
        self.assertEqual(r.report['after_breakout']['peak_ticks']['lip'], 160)
        self.assertNotIn('Propulsion after loading bound', r.errors)
        exe[159]['speed_cmd'] = .031
        rows[159]['cmd']['stage'] = 'Fill'
        forced = window(rows, exe, truth)
        forced.scoop()
        for issue in ('Propulsion after loading bound', 'Continued filling after exit bound'):
            self.assertEqual(forced.errors[issue], 159)

    def test_cut_credit_is_frozen_at_the_weighing_boundary(self):
        r = extraction()
        r.reject('Later collision', 160)
        r.cut()
        self.assertTrue(r.report['cut_pass'], r.report['cut_reason'])
        self.assertEqual(r.report['cut_tick'], 155)
        self.assertEqual(r.report['payload_kg'], 800.)
        self.assertEqual(r.report['minimum_bucket_kg'], 790.)
        self.assertFalse(r.finalize(None)['pass'])
        for key, value in [('bucket_kg', 599.99), ('clearance_m', 0.)]:
            bad = extraction()
            bad.truth[20][key] = value
            bad.cut()
            self.assertFalse(bad.report['cut_pass'])
        wrong = extraction()
        wrong.truth[31]['estimate_kg'] = 899.
        wrong.cut()
        self.assertFalse(wrong.report['cut_pass'])

    def test_stop_uses_all_poses_and_independent_26_sample_speeds(self):
        rows, exe, _ = records(30)
        self.assertTrue(_stop(rows, exe, 29, 30))
        with patch.dict(rows[0]['obs'], x=.005):
            self.assertFalse(_stop(rows, exe, 29, 30))
        for field, value in (('speed', .025), ('wheel_speed', -.035)):
            with patch.dict(exe[4], {field: value}):
                self.assertFalse(_stop(rows, exe, 29, 30))
        self.assertFalse(_stop(rows, exe, 24))

    def test_gate_checks_projection_and_ground_clearance(self):
        m = dict(x=7., y=-7.76, yaw=0., gamma=0., lift=.27, curl=.095, lip_height=1.88, heel_height=1.85)
        self.assertTrue(_gate(m, -7.8))
        for key, bad in [('x', 7.081), ('yaw', .02), ('gamma', .011), ('lift', .254),
                         ('curl', .100), ('heel_height', 1.849)]:
            self.assertFalse(_gate(dict(m, **{key: bad}), -7.8))

    def test_carry_uses_current_measurement_until_last_five_metres(self):
        rows, exe, truth = records(35)
        geometry = dict(arc=[0., 5.16], poses=[[1.84, -7.8, 0., 0.], [7., -7.8, 0., 0.]])
        for k, row in enumerate(rows[:-1]):
            p = dict(revision=1, forward=True, length=5.16, s=.01*k, speed_limit=1., stop_at_end=True,
                     goal=geometry['poses'][-1])
            if k == 0:
                p['geometry'] = geometry
            row.update(path_pre=p, stage_pre='EnterDock')
            row['obs'].update(x=1.84+.01*k, curl=.112)
            exe[k].update(lift=.070 if k < 20 else .090, curl=.112)
        self.assertEqual(_carry(exe[0], 'ExitBay'), (0., 0.))
        r = window(rows, exe, truth)
        r.travel()
        self.assertEqual((r.report['lift_mm'], r.report['carry_steps']), (0., 20))
        exe[19]['lift'] = .06799
        other = window(rows, exe, truth)
        other.travel()
        self.assertAlmostEqual(other.report['lift_mm'], 2.01)
        self.assertEqual(other.errors['loaded lift exceeds 2 mm'], 19)

    def test_overload_requires_consecutive_ticks(self):
        rows, exe, truth = records(40)
        for k in range(25):
            exe[k]['left_n'] = 105001.
        for high, expected in [(105000., 25), (105001., 26)]:
            exe[25]['left_n'] = high
            run = window(rows, exe, truth)
            run.protection()
            self.assertEqual(run.report['peak_overload_ticks'], expected)
            self.assertEqual('Actuator protection' in run.errors, expected == 26)

    def test_force_weighing_requires_49_stable_samples_then_100_readings(self):
        rows, exe, truth = records(147)
        for row in rows:
            row['stage_pre'] = 'Weigh'
            row['obs'].update(left_n=50000., right_n=50000.)
        first = window(rows, exe, truth)
        first.scoop()
        self.assertTrue(first.report['sufficient_estimate'])
        self.assertEqual(first.report['weigh_tick'], 147)
        rows[1]['obs']['speed'] = .026
        interrupted = window(rows, exe, truth)
        interrupted.scoop()
        self.assertIsNone(interrupted.report['estimate_kg'])

    def test_held_tip_and_rim_check(self):
        rows, exe, truth = records(165)
        for row in rows[:-1]:
            row['stage_pre'] = 'Tip'
            row['obs'].update(lift=.40, curl=-.14, lip_height=1.95, heel_height=1.9)
        held = window(rows, exe, truth)
        held.receiver()
        self.assertTrue(held.report['tipped'])
        rows[5]['obs'].update(curl=-.13, heel_height=1.74)
        short = window(rows, exe, truth)
        short.receiver()
        self.assertFalse(short.report['tipped'])
        self.assertEqual(short.errors['Lost rim clearance'], 5)

    def test_report_a_measured_receipt_even_if_return_failed(self):
        rows, exe, truth = records(111)
        truth[0].update(stage='Tip', h03_kg=200., h03_inside=200.)
        for q in truth[1:]:
            q.update(stage='Verify', h03_kg=1020., h03_inside=1018., carried_kg=2., bucket_kg=1.)
        run = window(rows, exe, truth)
        run.report['scale_span_kg'] = 0.
        run.inventory()
        self.assertEqual(run.report['kg'], 820.)
        self.assertEqual(run.report['particles_kg'], 818.)
        unstable = window(rows, exe, truth)
        unstable.report['scale_span_kg'] = 25.
        unstable.inventory()
        self.assertIsNone(unstable.report['kg'])
        self.assertEqual(unstable.report['raw_gain_kg'], 820.)


class PriorFit(unittest.TestCase):
    def test_inputs_use_the_first_contact_only_and_convert_stroke_labels(self):
        x = np.zeros((6, 160), np.float32)
        y = np.tile([.40, .09, .001, .002], (len(x), 1))
        mask = np.ones(y.shape, dtype=bool)
        x[:, 87:89] = 55000.
        x[:, 95:98] = [.125, 1., .5]
        x[[1, 2, 4, 5], 120] = 1.
        x[2, 96] = 0.
        mask[2, 3] = False
        reset = np.array([True, False, False, True, False, False])
        features, target, valid = prior._select(x, y, mask, reset)
        np.testing.assert_allclose(features, [[.5, .6, .125], [.5, .6, 0.]])
        np.testing.assert_allclose(target, np.tile([.40, .09, .02, .04], (2, 1)))
        np.testing.assert_array_equal(valid, mask[1:3])
        with self.assertRaises(ValueError):
            prior._data(None, {}, 'held_out')

    def test_product_digest_and_observation_joins(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        folder = Path(directory.name)
        p, s = folder/'f.policy.npz', folder/'f.signals.npz'
        x = np.zeros((6, 160), np.float32)
        x[:, 120] = 1.
        y = np.zeros((1, 4))
        np.savez(p, tick=[0], reset=[True], mask=np.ones_like(y, dtype=bool),
                 physical_target=y, target=y, observation=prior.normalize(x[:1]))
        np.savez(s, si=x, cycle=np.ones(len(x), int))
        hashes = {p.name: prior.fingerprint(p), s.name: prior.fingerprint(s), 'nominal.json': 'n'}
        quality = folder/'f.quality.json'
        record = dict(name='f', steps=5, windows=1, hashes=hashes, buckets=[{}])
        quality.write_text(json.dumps(record))
        protocol = {'sha256': {'f': hashes[p.name]}, 'nominal_sha256': 'n'}
        block, _, _ = prior._record(folder, 'f', protocol)
        self.assertEqual(block[0].shape, (1, 3))
        x[0, 87] = 12000.
        np.savez(s, si=x, cycle=np.ones(len(x), int))
        with self.assertRaisesRegex(ValueError, 'Changed data'):
            prior._record(folder, 'f', protocol)
        hashes[s.name] = prior.fingerprint(s)
        quality.write_text(json.dumps(record))
        with self.assertRaisesRegex(ValueError, 'Incorrect observation'):
            prior._record(folder, 'f', protocol)

    @unittest.skipUnless(importlib.util.find_spec('scipy'), 'Offline prior fit needs SciPy')
    def test_fit_reports_unexcited_slip_terms(self):
        x = np.column_stack((np.linspace(0., 1.3, 50), np.linspace(.4, .9, 50), np.zeros(50)))
        y = np.zeros((len(x), 4))
        y[:, 0] = prior._predict(prior.INITIAL['speed'], x, 'speed')
        stats = prior._fit('speed', (x, y, np.ones_like(y, dtype=bool)))
        self.assertAlmostEqual(stats['fit']['rmse_mps'], 0.)
        self.assertEqual(stats['fit']['slip_active'], 0)
        self.assertEqual(stats['locally_inactive'], ['slip_slope', 'slip_threshold'])


if __name__ == '__main__':
    unittest.main()
