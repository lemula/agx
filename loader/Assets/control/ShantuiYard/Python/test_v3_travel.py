"""Causal deployment, reversal and PPO invariants. No Unity or ROS required."""
import importlib.util
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from test_v3_phase2 import frame, empty_model, leg
from v3_curriculum import training
from v3_travel_run import YARD, freeze, trial
from shantui_yard.v3_observation import Encoder, pre_control
from shantui_yard.v3_pilot import Pilot
from shantui_yard.v3_rl_actor import INITIAL, STD, TravelActor, latent
from shantui_yard.v3_travel import BUDGET, COURSES, TravelRamp, route, stop_candidate


class EvidenceTests(unittest.TestCase):
    def test_track_must_reach_the_ground_without_id_reuse_or_clock_gaps(self):
        from v3_travel_grains import itinerary, preceding
        q = np.zeros((50, 13))
        q[:, 0] = np.arange(3150, 3200)
        q[:, 2:5] = [1.2, 1.1, -7.9]
        q[:7, 12] = 1.
        q[7:, 3] = np.maximum(.08, 1.1 - .05*np.arange(1, 44))
        q[:, 8] = 1.474
        r = itinerary(q, 3152)
        self.assertTrue(r['in_bucket'] and r['continuous'])
        self.assertEqual(r['depart_tick'], 3157)
        self.assertEqual(preceding(q, 1.2, -7.9, 3186), (3185, 0.))
        self.assertIsNone(preceding(q, 1.2, -7.9, 3170))
        self.assertIsNone(preceding(q, 1.8, -7.9, 3186))
        self.assertFalse(itinerary(q, 3159)['in_bucket'])
        self.assertFalse(itinerary(q, 3100)['present'])
        self.assertFalse(itinerary(np.delete(q, 14, axis=0), 3152)['continuous'])
        q[10, 4] += .2
        self.assertFalse(itinerary(q, 3152)['continuous'])

    def test_bucket_box_and_relative_grain_coordinates_must_agree(self):
        from v3_travel_grains import BEGIN, KEYS, inside, particles
        self.assertTrue(inside(-1.65, 1.28, -.64))
        self.assertFalse(inside(.301, .9, -.1))
        self.assertFalse(inside(0., -1.281, -.1))
        self.assertFalse(inside(0., 0., 1.16))
        frame = np.array([[BEGIN, .5, 1., -6., 0., 1.]])
        p = dict(zip(KEYS, [BEGIN, 427, .7, .9, -6.2, 0., 0., 0., 1.474, -.2, .2, -.1, 1]))
        self.assertIn(427, particles([p], frame))
        with self.assertRaises(ValueError):
            particles([p, p], frame)
        with self.assertRaises(ValueError):
            particles([dict(p, side=-.2)], frame)
        with self.assertRaises(ValueError):
            particles([dict(p, inside=0)], frame)

    def test_terrain_grid_height_change_precedes_entry_and_uses_exact_world_cell(self):
        from v3_travel_terrain import SITES, grid, change
        history = [dict(tick=t, site=j, ix=x, iz=z, height=.011 if j==0 and t>=3 else .010,
                        particles=20-t) for t in range(1, 5) for j, (x, z) in enumerate(SITES)]
        x = grid(history, n=4)
        self.assertIsNone(change(x[:, 0], 3))
        self.assertIsNone(change(x[:, 1], 4))
        self.assertEqual(change(x[:, 0], 4), 3)
        with patch.dict(history[3], {'iz': 138}), self.assertRaises(ValueError):
            grid(history, n=4)
        with patch.dict(history[2], {'tick': 2}), self.assertRaises(ValueError):
            grid(history, n=4)

    def test_wheel_logger_is_synchronized_to_following_observation(self):
        from v3_travel_wheels import clock, compare_receipts, impulses
        samples = [dict(tick=t, wheel=w, speed=.9, spin_mps=.6+.2*w, lip_y=1.3)
                   for t in [1, 2] for w in range(4)]
        commands = [dict(tick=i, speed=.9, wheel_speed=.9, lip_y=1.3) for i in range(3)]
        t = clock(samples, 1, 2)
        compare_receipts(samples, t, commands)
        with patch.dict(samples[5], {'spin_mps': 1.2}), self.assertRaises(ValueError):
            compare_receipts(samples, t, commands)
        with patch.dict(samples[5], {'tick': 1}), self.assertRaises(ValueError):
            clock(samples, 1, 2)
        with patch.dict(samples[0], {'wheel': 2}), self.assertRaises(ValueError):
            clock(samples, 1, 2)
        v = np.array([1., .78, .77, .84, .69])
        self.assertEqual(impulses(v, np.arange(5)).tolist(), [1, 4])
        with self.assertRaises(ValueError):
            impulses(v, np.array([10, 11, 13, 14, 15]))

    def test_contact_timeline_separates_previous_target_from_same_tick_measurement(self):
        from v3_travel_wheels import timeline, clock
        shots = [dict(tick=t, wheel=w, speed=1., spin_mps=.8, lip_y=1.21,
                      front_pitch_rad=.013, rigid_normal_n=1000*t*(w+1))
                 for t in (1, 2) for w in range(4)]
        act = [dict(tick=t, speed=1., wheel_speed=.8, lip_y=1.21, lift=.067, lift_cmd=.070+.001*t,
                    left_n=-90000., right_n=97000.) for t in range(3)]
        with patch('v3_travel_wheels.rows', side_effect=[shots, act]), \
                patch('v3_travel_wheels.clock', return_value=clock(shots, 1, 2)):
            values = list(timeline(None, 'x', dict(start=1, end=2, original='r')))
        self.assertEqual([q['tick'] for q in values], [1, 2])
        self.assertAlmostEqual(values[0]['target_mm'], 0.)
        self.assertAlmostEqual(values[1]['target_mm'], 1.)
        self.assertAlmostEqual(values[1]['lift_mm'], -3.)
        self.assertEqual(values[0]['pitch_mrad'], 13.)
        self.assertEqual(values[1]['max_normal_kn'], 8.)
        self.assertEqual(values[1]['left_kn'], 90.)

    def test_precursor_uses_only_an_observed_rise_and_wheel_gap(self):
        from v3_travel_precursor import detection
        x = np.zeros((10, 160))
        x[:, [69, 75, 150, 152, 154]] = 1.
        x[:, 68] = .35
        x[:, 78] = -.8
        x[:, 76] = .6
        x[4:8, 77] = .7
        x[4:, 92:94] = .01
        alerts = detection(x)
        self.assertEqual(np.flatnonzero(alerts['joint']).tolist(), [4, 5, 6, 7])
        self.assertEqual(np.flatnonzero(alerts['sustained']).tolist(), [6, 7])
        for j in range(len(x)):
            for name, mask in detection(x[:j+1]).items():
                np.testing.assert_array_equal(mask, alerts[name][:j+1])
        for channel in (68, 69, 75, 77, 78, 92, 93, 150, 152, 154):
            corrupted = x.copy()
            corrupted[5, channel] = 0.
            self.assertFalse(detection(corrupted)['joint'][5])
        with self.assertRaises(ValueError):
            detection(x[:, :-1])

    def test_precursor_first_alarm_accounting_and_horizon(self):
        from v3_travel_precursor import grade, summarize
        labels = [('quiet', None, None), ('false_alarm', 5, None), ('miss', None, 90),
                  ('timely', 10, 90), ('timely', 80, 90), ('early', 5, 90),
                  ('late', 85, 90), ('late', 100, 90)]
        records = []
        for expected, alarm, onset in labels:
            self.assertEqual(grade(alarm, onset), expected)
            records.append(dict(joint=expected, onset=onset, joint_lead_ticks=None if alarm is None
                                or onset is None else onset-alarm))
        s = summarize(records, 'joint')
        self.assertEqual([s[k] for k in ('n', 'events', 'timely', 'late', 'miss', 'median_lead_ticks')],
                         [8, 6, 2, 2, 1, 45.])

    def test_rejected_terminal_preserves_exact_action_count_and_cannot_be_partial(self):
        import json
        from test_v3_trace import trial as records
        from v3_trace import read_pairs

        states, sent = records()
        states.pop()
        sent[-1]['stage'] = 'Fault'
        rejected = []

        def join(data, **kwargs):
            return read_pairs(map(json.dumps, states), data, travel=True, **kwargs)

        with self.assertRaises(ValueError):
            join(sent)
        obs, act, *_ = join(sent, rejected_fault=rejected.append)
        self.assertEqual((len(obs), len(act), rejected), (10, 10, [sent[-1]]))
        for key, value in [('stage', 'Complete'), ('tick', '9'), ('emergency', '1'),
                           ('speed_cmd', '0'), ('accepted', '1')]:
            with patch.dict(sent[-1], {key: value}), self.assertRaises(ValueError):
                join(sent, rejected_fault=rejected.append)
        for broken in (sent[:-1], sent+sent[-1:], sent[:3]+sent[4:]):
            with self.assertRaises(ValueError):
                join(broken, rejected_fault=rejected.append)

    def test_fusion_failure_needs_independent_evidence_at_the_next_tick(self):
        from v3_travel_data import rejected_dock_fault
        from v3_travel_handover import terminal_info
        pre = dict(tick=40, stage='Raise', receiver='H03')
        last = dict(tick=40, stage_pre='EnterDock', cmd=dict(stage='Raise'),
                    travel=dict(writer='policy', arrived=True))
        end = dict(tick=41, cycle=1, image_tick=41, marker=-1, stage='Fault', delivered=0,
                   receiver='H03', speed=.0017, gamma=.0001, lift=.27, curl=.095)
        receipt = {k: str(v) for k, v in end.items()}
        reason = 'RuntimeError: H03: invalid or ambiguous tag -1'
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            log = base/'test.fault.txt'
            line = 'Haul 0.41s #1 Fault (0,0,0) '+reason
            log.write_text(line)

            def confirm():
                return rejected_dock_fault(base, 'test', [pre, end], last, receipt)

            self.assertEqual(confirm(), reason)
            report = terminal_info(last, rejected=True)
            self.assertEqual((report['terminal_tick'], report['terminal_writer']), (41, 'fusion'))
            for item, key, val in [(end, 'marker', 13), (end, 'image_tick', 40),
                                   (pre, 'stage', 'Tip'), (last['travel'], 'arrived', False),
                                   (receipt, 'curl', '0'), (receipt, 'tick', '42')]:
                with patch.dict(item, {key: val}), self.assertRaises(ValueError):
                    confirm()
            for wrong in ('', line.replace('0.41', '0.42'), line+'\n'+line, line.replace('H03', 'H04')):
                log.write_text(wrong)
                with self.assertRaises(ValueError):
                    confirm()

    def test_h04_cloud_rejection_is_specific_to_first_raise_and_fresh_cloud(self):
        from v3_travel_data import rejected_dock_fault
        pre = dict(tick=59, stage='Raise', source='S01', receiver='H04')
        last = dict(tick=59, stage_pre='EnterDock', cmd=dict(stage='Raise'),
                    supervisor=dict(hopper_verified=False), travel=dict(writer='policy', arrived=True))
        end = dict(tick=60, cycle=1, image_tick=60, cloud_tick=60, marker=14, stage='Fault',
                   delivered=0, source='S01', receiver='H04', face_m=0., center_m=0.,
                   speed=.0017, gamma=.0001, lift=.27, curl=.095)
        receipt = {k: str(v) for k, v in end.items()}
        reason = 'RuntimeError: Hopper span, height or visibility mismatch'
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            log = base/'test.fault.txt'
            line = 'Haul 0.60s #1 Fault (0,0,0) H04=0.0 '+reason
            log.write_text(line)

            def confirm():
                return rejected_dock_fault(base, 'test', [pre, end], last, receipt)

            self.assertEqual(confirm(), reason)
            for d, k, v in [(pre, 'receiver', 'H03'), (end, 'marker', -1), (end, 'face_m', 5.8),
                            (pre, 'source', 'S02'), (end, 'image_tick', 59), (end, 'cloud_tick', 59),
                            (last['supervisor'], 'hopper_verified', True), (last['cmd'], 'stage', 'Dock'),
                            (last['travel'], 'writer', 'suffix'), (end, 'delivered', 1)]:
                with patch.dict(d, {k: v}), self.assertRaises(ValueError):
                    confirm()
            for wrong in (line.replace('H04', 'H03'), line.replace('0.60', '0.59'),
                          line+'\n'+line, line.replace(reason, 'RuntimeError: Hopper not visible')):
                log.write_text(wrong)
                with self.assertRaises(ValueError):
                    confirm()

    def test_gate_at_rejected_tick_separates_projected_offset_from_yaw(self):
        from v3_travel_handover import terminal_info
        obs = dict(x=7.07828, y=-7.72642, yaw=-.042, gamma=-.004, lift=.2696,
                   curl=.0955, lip_height=2.416, heel_height=2.03)
        row = dict(obs=obs, tick=5309, stage_pre='EnterDock', travel=dict(writer='policy'),
                   supervisor=dict(dock_y=-7.8), cmd=dict(stage='Fault',
                   reason='Transport ended without alignment or clearance'))
        info = terminal_info(row)
        self.assertEqual(info['gate_violations'], 'yaw')
        self.assertLess(abs(info['gate_projection_mm']), 6.)
        obs.update(y=-7.731, yaw=0.)
        self.assertEqual(terminal_info(row)['gate_violations'], 'projection')
        obs.update(y=-7.8, lift=.23, curl=.112, heel_height=1.83)
        self.assertEqual(terminal_info(row)['gate_violations'], 'lift,curl,height')
        obs.update(lift=.255, curl=.095, heel_height=1.85)
        with self.assertRaisesRegex(ValueError, 'gate failure'):
            terminal_info(row)

    def test_portable_replay_warms_prefix_and_checks_final_partial_ramp(self):
        from v3_travel_portable import replay
        class Stub:
            def reset(self):
                self.calls = 0

            def step(self, x):
                self.calls += 1
                return np.zeros(4)

        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'sample.npz'
            inputs = dict(observation=np.zeros((3, 160)), expected=np.zeros((3, 4)),
                          receipt=np.zeros((9, 4)), start=5, gear=np.ones(8), cap=np.ones(8),
                          strokes=np.zeros((8, 2)), lock=np.zeros(8, bool))
            spec = dict(steps=8, decisions=2, locks=0)
            policy = Stub()
            np.savez(path, **inputs)
            self.assertEqual(replay(path, policy, TravelRamp('policy'), spec), (2, 8, 0, 0.))
            self.assertEqual(policy.calls, 3)
            inputs['receipt'][-1, 3] = .001
            np.savez(path, **inputs)
            with self.assertRaisesRegex(ValueError, 'Receipt mismatch'):
                replay(path, policy, TravelRamp('policy'), spec)

    def test_final_speed_is_not_a_stop_interval(self):
        from v3_travel_dwell import diagnostic, tail
        self.assertEqual(tail([False, True, False, True]), 1)
        self.assertEqual(tail([True, True]), 2)
        self.assertEqual(tail([True, False]), 0)
        series = np.zeros((31, 4))
        series[5, 2] = -.025
        stat = diagnostic(series)
        self.assertEqual(stat['truth_samples'], 25)
        self.assertTrue(stat['input_only_26'])
        self.assertEqual(stat['input_samples'], 31)
        series[5, 2] = 0.
        series[5, 1] = .035
        self.assertTrue(diagnostic(series)['truth_only_26'])
        series[-1, 3] = .04
        self.assertEqual(diagnostic(series)['truth_samples'], 0)
        with self.assertRaises(ValueError):
            diagnostic(series[-25:])

    def test_lpv_has_no_policy_guard_denominator(self):
        from v3_travel_followup import summarize
        row = dict(spec=dict(mode='lpv'), drive=dict(drive_guard=5, motor_limit_any=2),
                   passed=True, physical_passed=True, steps=90, physical_steps=110,
                   complete=True, corrections=None, spatial_rmse=[.01],
                   carry_peak_mm=[.9, .2], max_abs_hinge_rad=.3)
        stats = summarize(dict(l1=row), False)
        self.assertIsNone(stats['outside'])
        self.assertIsNone(stats['with_motor_outside'])
        self.assertEqual(stats['actuator_guard'], 5)
        self.assertEqual(stats['all']['drive']['motor_limit_any'], 2)
        with self.assertRaises(ValueError):
            summarize(dict(l1=row, l2=dict(row, spec=dict(mode='policy'))), False)

    def test_timing_uses_first_crossings_and_counts_every_step(self):
        from v3_travel_transit import segments
        self.assertEqual(segments([0., .5, 1., .99, 2., 3., 2.99, 3.7, 3.98], 4.), (2, 3, 4))
        for path in ([], [0., 1., 2.], [0., 1., np.nan, 3.9], [0., 3., 3.99]):
            with self.assertRaises(ValueError):
                segments(path, 4.)

    def test_transit_comparison_keeps_conditions_paired(self):
        from v3_travel_pace import design, OFFSET, UPDATES
        cases = design('primary')
        self.assertEqual(cases, design('trained'))
        self.assertEqual(cases, design('fitted'))
        records = {name: dict(v, mode='lpv') for name, v in cases['route'][1].items()}
        self.assertEqual(design('lpv'), {'route': ('lpv', records)})
        self.assertEqual(len(records), 30)
        self.assertEqual(sum(v['course'] == 'haul' for v in cases['noise'][1].values()), 8)
        trials = [t for _, group in cases.values() for t in group.values()]
        self.assertEqual((len(trials), sum(t['sample'] is not None for t in trials)), (56, 16))
        for j in range(UPDATES):
            trials.extend(training(j, OFFSET, loaded=True, paired=True).values())
        seeds = [t[k] for t in trials for k in ('seed', 'sample') if t[k] is not None]
        self.assertEqual(len(seeds), len(set(seeds)))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'Requires CPU PyTorch')
    def test_auxiliary_modulation_is_shared_by_shape_and_margin(self):
        import torch
        from v3_travel_pace_fit import perturb
        grid = torch.tensor([[1., 2., 3., 4.], [5., 6., 7., 8.]])
        gains = perturb(grid, torch.tensor([-.1, 0., .1])).reshape(2, 3, 4)
        self.assertTrue(torch.equal(gains[:, 1], grid))
        self.assertTrue(torch.allclose(gains[:, 2]-gains[:, 0], torch.tensor([.064, 0., 0., -.1])))
        self.assertTrue(torch.equal(gains[:, 0, 1:3], grid[:, 1:3]))

    def test_quarantine_forbids_test_or_already_updated_records(self):
        from v3_travel_quarantine import pending
        with TemporaryDirectory() as tmp:
            run = Path(tmp)/'train00'
            run.mkdir()
            offer = Path(tmp)/'g00'/'p0'/'rollouts'
            offer.mkdir(parents=True)
            pending(run, 'train')
            pending(offer, 'fit')
            for path, role in ((run, 'test'), (run, 'fit'), (offer, 'train'), (offer, 'stress')):
                with self.assertRaises(ValueError):
                    pending(path, role)
            (run.parent/'ppo01').mkdir()
            (offer.parent.parent/'ranking.json').touch()
            for path, role in ((run, 'train'), (offer, 'fit')):
                with self.assertRaises(ValueError):
                    pending(path, role)

    def test_quarantine_is_explicit_and_preserves_original_evidence(self):
        from v3_collect import write
        from v3_travel_quarantine import quarantine
        from v3_travel_run import digest
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/'train00'
            run.mkdir()
            write(run/'protocol.json', dict(role='train', trials=dict(e01={})))
            for ext in ('csv', 'drive.csv', 'exec.csv', 'fixture.csv', 'plan.json', 'obs.jsonl',
                        'shadow.npz', 'log'):
                (run/('e01.'+ext)).write_text(ext)
            meta = run/'e01.run.json'
            write(meta, dict(unity=1, name='e01', protocol_sha256=digest(run/'protocol.json')))
            with self.assertRaisesRegex(ValueError, 'Not a recorded'):
                quarantine(root, 'train00', 'e01', exclude='x')
            meta.write_text(meta.read_text().replace('"unity": 1', '"unity": -6'))
            with patch('v3_travel_quarantine.evidence', return_value='receipt'):
                prior = quarantine(root, 'train00', 'e01')
                self.assertFalse((root/'excluded').exists())
                self.assertTrue(meta.exists())
                with self.assertRaises(ValueError):
                    quarantine(root, 'train00', 'e01', exclude='../x')
                quarantine(root, 'train00', 'e01', exclude='x')
            copy = root/'excluded/x'
            self.assertEqual((copy/'e01.log').read_text(), 'log')
            self.assertEqual((copy/'e01.shutdown.txt').read_text(), 'receipt')
            self.assertFalse(list(run.glob('e01.*')))
            for key, value in prior['sha256'].items():
                self.assertEqual(digest(copy/key), value)


class Deployment(unittest.TestCase):
    def test_policy_search_changes_only_the_declared_gain_groups(self):
        from v3_travel_refine import blend
        gain = np.arange(18, dtype=np.float32)
        parent = dict(log_gain=gain, log_turn=gain[:5], head=gain.copy())
        primary = {k: v+2 for k, v in parent.items()}
        speed = {k: v+8 for k, v in parent.items()}
        params = blend(parent, primary, speed, [.5, .25, .125, .75])
        np.testing.assert_array_equal(params['log_gain'][:3], gain[:3]+6.)
        np.testing.assert_array_equal(params['log_gain'][4:11], gain[4:11]+1.)
        np.testing.assert_array_equal(params['log_gain'][11:], gain[11:])
        np.testing.assert_array_equal(params['log_turn'][:3], gain[:3]+.5)
        np.testing.assert_array_equal(params['log_turn'][3:], gain[3:5]+.25)
        np.testing.assert_array_equal(params['head'], gain)
        with self.assertRaises(ValueError):
            blend(parent, primary, speed, [0., 1.001, 0., 0.])

    def test_policy_search_has_paired_bounded_candidates_and_unseen_seeds(self):
        from v3_travel_refine import generation, holdout, lessons, ROUNDS, COUNT
        history, seeds = [], set()
        for i in range(ROUNDS):
            members = generation(i, history)
            np.testing.assert_array_equal(generation(i, history), members)
            np.testing.assert_array_equal(members[0], np.zeros(4))
            self.assertEqual(len(np.unique(members, axis=0)), COUNT)
            self.assertTrue(np.all((0. <= members) & (members <= 1.)))
            history.append(dict(order=list(range(COUNT)), members=[dict(fraction=v) for v in members]))
            for spec in lessons(i).values():
                self.assertNotIn(spec['seed'], seeds)
                seeds.add(spec['seed'])
        for _, tests in holdout().values():
            for spec in tests.values():
                self.assertNotIn(spec['seed'], seeds)
                seeds.add(spec['seed'])
        self.assertEqual(len(seeds), 4*ROUNDS+32)

    def test_policy_search_does_not_credit_early_failure_or_lost_exit(self):
        from v3_travel_refine import penalty
        base = dict(steps=2300, duration_s=23., spatial_rmse=[.02], spatial_peak=[.06],
                    carry_peak_mm=[1., 1.], passed=True, unity_exit=0, spec=dict(program='S'),
                    max_abs_hinge_rad=.37, drive=dict(with_motor_outside=0))
        self.assertLess(penalty(base), penalty(dict(base, drive=dict(with_motor_outside=1))))
        self.assertGreater(penalty(dict(base, passed=False, duration_s=.01, unity_exit=1)), 100.)
        with self.assertRaises(ValueError):
            penalty(dict(base, unity_exit=-6))

    def test_corridor_replication_crosses_inputs_without_pooling_repeats(self):
        from v3_travel_withdrawal import design, ACTIONS, SENSORS
        groups = design()
        cells = [(s['seed'], s['sample']) for name, (_, tasks) in groups.items()
                 if name.startswith('grid') for s in tasks.values()]
        self.assertEqual(len(cells), 36)
        self.assertEqual(set(cells), {(s, a) for s in SENSORS for a in ACTIONS})
        self.assertEqual(len(groups['mean'][1]), 6)
        for name, (role, tasks) in groups.items():
            if role == 'stress':
                self.assertEqual(len({e['sample'] for e in tasks.values()}), len(tasks))
            if name.startswith('repeat'):
                self.assertEqual(list(tasks.values()), [groups['grid0'][1]['s0a0']])

    def test_withdrawal_uses_next_input_after_transition(self):
        from v3_travel_handover import clearance, frames, summarize
        rows = [dict(stage=s, tick=t) for t, s in enumerate(
            ('Raise', 'Raise', 'Dock', 'Tip', 'RollBack', 'BackClear', 'Fault'))]
        self.assertEqual(frames(rows), dict(handover=0, tip=3, rollback=4, withdraw=6))
        self.assertNotIn('withdraw', frames(rows[:5]))
        with self.assertRaises(ValueError):
            frames(rows[2:])
        self.assertTrue(clearance(-.18, .09, -.07))
        self.assertFalse(clearance(-.181, 0., 0.))
        self.assertFalse(clearance(.01, -.091, 0.))
        self.assertFalse(clearance(.01, 0., .071))
        partial = summarize([dict(first_allowed=None, handover_mm=None)])
        self.assertEqual((partial['allowed'], partial['incomplete']), (0, 1))

    def test_handover_extremes_include_incomplete_discharge(self):
        from v3_travel_handover import failure_phase, summarize
        self.assertEqual(failure_phase(None, 41), 'before_withdrawal')
        self.assertEqual(failure_phase(41, 41), 'first_input')
        self.assertEqual(failure_phase(41, 42), 'during_withdrawal')
        with self.assertRaises(ValueError):
            failure_phase(41, 40)
        report = summarize([
            dict(first_allowed=None, handover_mm=-70., tip_change_mm=-90.),
            dict(first_allowed=True, handover_mm=32., withdraw_mm=170., tip_change_mm=18.,
                 withdrawal_change_mm=138., reason='H03 corridor error', case='a',
                 failure_phase='during_withdrawal')
        ])
        self.assertEqual((report['handover'], report['withdrawn'], report['incomplete']), (2, 1, 1))
        self.assertEqual((report['max_handover_mm'], report['max_tip_drift_mm']), (70., 90.))
        self.assertEqual((report['allowed'], report['rejected'], report['h03_failures']), (1, [], 1))
        self.assertEqual(report['late_failures'], ['a'])

    def test_stop_window_requires_all_thirty_six_samples(self):
        from v3_travel_braking import ready, stress_stop, PULSES
        w = np.zeros((36, 8))
        w[:, 0] = .012
        w[::2, 7] = np.pi-.0003
        w[1::2, 7] = -np.pi+.0003
        self.assertTrue(ready(w))
        self.assertEqual(stress_stop(w), {k: True for k in PULSES})
        with self.assertRaises(ValueError):
            ready(w[1:])
        w[0, 3] = -.015
        self.assertFalse(ready(w))

    def test_first_batch_digest_covers_values_shapes_and_masks(self):
        from v3_travel_matched import tensor_digest
        x = np.arange(6, dtype=np.float32).reshape(3, 2)
        m = np.array([True, True, False])
        old = tensor_digest(dict(x=x, active=m))
        self.assertEqual(tensor_digest(dict(active=m.copy(), x=x.copy(order='F'))), old)
        for y in (x+1, x.astype(np.float64), x.reshape(2, 3), x[::-1]):
            self.assertNotEqual(tensor_digest(dict(x=y, active=m)), old)
        self.assertNotEqual(tensor_digest(dict(x=x, active=~m)), old)

    def test_first_update_comparison_in_command_units(self):
        from v3_travel_matched import differences
        prev = np.zeros((2, 4))
        now = np.array([[-.5, .1, 1., -.5], [.5, 0., 0., .5]])
        result = differences(now, prev)
        np.testing.assert_allclose(result['peak'], [1000., 30., 4.2, 2.875])
        np.testing.assert_allclose(result['rms'], [1000., 30./np.sqrt(2), 4.2/np.sqrt(2), 2.875])
        for invalid in (prev[:0], prev[1:], prev[:, :3], np.full_like(prev, np.nan)):
            with self.assertRaises(ValueError):
                differences(now, invalid)

    def test_solver_counter_jump_at_takeover_is_not_hidden_by_constant_suffix(self):
        from v3_travel_data import check_solve_window
        truth = [dict(tick=k*5, solves=n) for k, n in enumerate([2, 3, 3, 3, 4])]
        check_solve_window(truth, [10, 19])
        for malformed in (truth[:1]+truth[2:], truth[:2]+truth[3:]):
            with self.assertRaisesRegex(ValueError, 'Missing teacher counter'):
                check_solve_window(malformed, [10, 19])
        for row in truth[2:]:
            row['solves'] += 1
        with self.assertRaisesRegex(ValueError, 'Teacher solve'):
            check_solve_window(truth, [10, 19])

    def setUp(self):
        self.p = np.array([0., 0., .07, .095])
        self.ramp = TravelRamp('policy')

    def test_signed_receipt_anchored_ramp(self):
        prev = self.p
        a = [.03, -.2, .7, -.5]
        for k in range(5):
            prev, audit = self.ramp.step(k, prev, a if not k else None, 1, .65, prev[2:])
            np.testing.assert_allclose(prev, self.p+(k+1)*np.array([.012, -.012, .000588, -.000575]))
            self.assertFalse(audit['changed'])

    def test_debounce_does_not_supply_traction(self):
        prev = self.p
        # Two consistent proposals required. A request of the old sign clears
        # the first. Other channels retain authority throughout the interlock.
        for k in range(25):
            q = 1 if k < 5 else -1
            a = [0., -.02, .02, -.02, -.02][k//5]
            action = [a, .02, .025, 0.] if not k % 5 else None
            new, info = self.ramp.step(k, prev, action, q, .65, prev[2:])
            self.assertEqual(info['lock'], 5 <= k < 20)
            self.assertGreater(new[2], prev[2])
            if k < 20:
                self.assertEqual(new[0], 0.)
            else:
                self.assertLess(new[0], 0.)
            prev = new

    def test_invalid_measurements_grid_and_receipt(self):
        for field in ([np.nan, 0., 0., 0.], [1.01, 0., 0., 0.], [0., 0.], None):
            with self.assertRaises(ValueError):
                TravelRamp('policy').step(0, self.p, field, 1, .7, self.p[2:])
        for cap in (np.nan, 0., 1.8):
            with self.assertRaises(ValueError):
                self.ramp.step(0, self.p, np.zeros(4), 1, cap, self.p[2:])
        self.ramp.step(0, self.p, np.zeros(4), 1, .7, self.p[2:])
        for k, p, a, q in ((2, self.p, None, 1), (1, self.p+.01, None, 1),
                           (1, self.p, np.ones(4), 1), (1, self.p, None, -1)):
            with self.assertRaises(ValueError):
                self.ramp.step(k, p, a, q, .7, self.p[2:])

    def test_strong_guard_keeps_original_slew_and_lead(self):
        prev = self.p
        for k in range(30):
            a = [-1., 1., 1., -1.] if not k % 5 else None
            new, info = self.ramp.step(k, prev, a, 1, .65, self.p[2:])
            self.assertTrue(info['opposite'] and info['changed'])
            self.assertEqual(new[0], 0.)
            self.assertLessEqual(new[1], .28)
            self.assertTrue(np.all(abs(new-prev) <= BUDGET+1.e-10))
            self.assertTrue(np.all(abs(new[2:]-self.p[2:]) <= np.array([.009, .014])+1.e-10))
            prev = new

    def test_blocking_channels_never_gets_teacher_action(self):
        for mode, i in [('no_drive', 0), ('no_rate', 1), ('no_lift', 2), ('no_curl', 3)]:
            new, _ = TravelRamp(mode).step(0, self.p, np.ones(4)*.01, 1, .6, self.p[2:])
            self.assertEqual(new[i], self.p[i])
        new, _ = TravelRamp('all_off').step(0, self.p, np.ones(4), 1, .6, self.p[2:])
        np.testing.assert_array_equal(new, self.p)

    def test_same_bounded_task_goal_throughout_leg(self):
        values = []
        for left in (1, 5, 11):
            row = frame(0, stage='EnterDock', curl=.112)
            row['path_pre'] = leg(n=left)
            result = Encoder(empty_model(), travel=True).step(pre_control(row))
            self.assertEqual(result.actor.shape, (160,))
            np.testing.assert_allclose(result.si[72:74], [.1995, -.0165])
            values.append(result.si[72:74].tolist())
        self.assertEqual(values[0], values[-1])

    def test_unsupported_context_is_rejected(self):
        env = dict(YARD_V3_TRAVEL='a1', YARD_V3_EMPTY='travel', YARD_V3_WRITER='policy',
                   YARD_V3_RL='model', YARD_V3_NOMINAL='nominal', YARD_TRAFFIC='0', YARD_SPAWN='-10,-12.8,0')
        for diff in (dict(YARD_V3_BC='weights'), dict(YARD_V3_TRAVEL='haul'), dict(YARD_TRAFFIC='1'),
                     dict(YARD_V3_RL=''), dict(YARD_V3_WRITER='fallback'), dict(YARD_V3_EMPTY='short')):
            with patch.dict(os.environ, dict(env, **diff), clear=True), self.assertRaises(ValueError):
                Pilot(SimpleNamespace(sim=True, mission=SimpleNamespace(steps=[1])), 'off')
        with patch.dict(os.environ, env, clear=True), self.assertRaises(ValueError):
            Pilot(SimpleNamespace(sim=False), 'off')

    def test_geometry_and_splits(self):
        sys.path.insert(0, str(YARD/'ROS2/src/shantui_planning'))
        try:
            for name, course in COURSES.items():
                if course.loaded:
                    continue
                legs = route((-10., -12.8, 0.), course)
                for leg0, leg1 in zip(legs, legs[1:]):
                    self.assertNotEqual(leg0.forward, leg1.forward)
                    np.testing.assert_allclose(leg0.states[-1], leg1.states[0], atol=1.e-10)
                for leg0 in legs:
                    self.assertLessEqual(abs(leg0.states[:, 3]).max(), .28)
                    self.assertTrue(np.all(np.diff(leg0.s) > 0.))
            seeds = []
            for i in range(5):
                tasks = training(i, loaded=i >= 4)
                self.assertEqual(len(tasks), 16)
                for s in tasks.values():
                    self.assertIn(s['course'][0], 'ath')
                    seeds.append(s['sample'])
            self.assertEqual(len(seeds), len(set(seeds)))
        finally:
            sys.path.pop(0)

    def test_stochastic_validation_forbidden(self):
        for bad in (dict(sample=1, mode='lpv'), dict(mode='manual'), dict(height=.7)):
            with self.assertRaises(ValueError):
                trial('a1', 1, **bad)
        with self.assertRaises(ValueError):
            freeze(None, None, None, {'a': trial('a1', 1, sample=1)}, 'test')

    def test_report_recorded_fault_when_supervisor_was_interrupted(self):
        from v3_travel_data import check_editor_exit
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'course.log'
            path.write_text('Haul 65.50s #1 Fault (0,0) H03 corridor error\n'
                            'Application is shutting down...\nCleanup mono\n##utp:{"type":"MemoryLeaks"}\n')
            check_editor_exit(None, 'stress', 'Fault', 6550, path, supervisor_exit=143)
            for code, role, supervisor, steps in [(None, 'stress', None, 6550), (None, 'stress', 143, 6549),
                                                  (None, 'train', 143, 6550), (-6, 'stress', 143, 6550)]:
                with self.assertRaises(ValueError):
                    check_editor_exit(code, role, 'Fault', steps, path, supervisor_exit=supervisor)

    def test_shutdown_diagnosis_needs_the_terminal_frame_and_ordered_log(self):
        from v3_travel_data import check_editor_exit
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'course.log'
            lines = ['Haul 25.03s #1 EmptyComplete (0,0)', 'Application is shutting down...',
                     'Cleanup mono', 'corrupted double-linked list']
            path.write_text('\n'.join(lines))
            check_editor_exit(-6, 'lpv', 'EmptyComplete', 2503, path)
            check_editor_exit(-6, 'stress', 'EmptyComplete', 2503, path)
            with self.assertRaises(ValueError):
                check_editor_exit(None, 'stress', 'EmptyComplete', 2503, path)
            path.write_text('\n'.join(lines[:-1]+['##utp:{"type":"MemoryLeaks"}']))
            check_editor_exit(None, 'stress', 'EmptyComplete', 2503, path)
            check_editor_exit(None, 'test', 'EmptyComplete', 2503, path, supervisor_exit=143)
            for role in ('train', 'fit', 'dev'):
                with self.assertRaises(ValueError):
                    check_editor_exit(None, role, 'EmptyComplete', 2503, path, supervisor_exit=143)
            for role in ('train', 'dev', 'test', 'lpv'):
                with self.assertRaises(ValueError):
                    check_editor_exit(None, role, 'EmptyComplete', 2503, path)
            path.write_text('\n'.join(lines))
            for args in [(-6, 'train', 'EmptyComplete', 2503), (-6, 'dev', 'EmptyComplete', 2503),
                         (-6, 'lpv', 'EmptyComplete', 2502), (-6, 'test', 'Complete', 2503),
                         (-6, 'test', 'Fault', 2503), (-9, 'test', 'EmptyComplete', 2503),
                         (1, 'test', 'EmptyComplete', 2503), (0, 'test', 'Fault', 2503)]:
                with self.assertRaises(ValueError):
                    check_editor_exit(*args, path)
            for failed in (lines[:-1], lines[1:], lines[::-1]):
                path.write_text('\n'.join(failed))
                with self.assertRaises(ValueError):
                    check_editor_exit(-6, 'test', 'EmptyComplete', 2503, path)

    def test_standstill_margin_rejects_rolling_receipts(self):
        self.assertTrue(stop_candidate(.02, 0., .014, .014, -.014))
        for j, lim in enumerate((.025, .009, .015, .015, .015)):
            vals = np.zeros(5)
            vals[j] = lim
            self.assertFalse(stop_candidate(*vals))
            self.assertFalse(stop_candidate(*-vals))
        self.assertFalse(stop_candidate(.0, .0, .0, np.nan, .0))

    def test_calibration_rejects_drift_without_external_projection(self):
        x = np.zeros(160, np.float32)
        x[68:71] = [.62, 1., .88]
        n = np.zeros(4)
        x[126] = 1.
        for q in (-1., 1.):
            p = np.array([.070+q*.005, .112-q*.002])
            x[82:84] = p/[.45, .15]
            x[124:126] = p/[.52, .15]
            x[72:74] = ([.2695, .0955]-p)/[.45, .25]
            old = latent(x, n, np.log(INITIAL))
            new = latent(x, n, np.log(INITIAL), equilibrium_mm=np.array([199.5, -16.5]))
            self.assertLess(max(abs(old[2:])), 1.e-5)
            self.assertLess(new[2]*q, -.2)
            self.assertGreater(new[3]*q, .1)
            np.testing.assert_array_equal(new[:2], old[:2])

    def test_long_horizon_is_twelve_distinct_legs(self):
        for name in ('long1', 'long2'):
            legs = COURSES[name].legs
            self.assertEqual(len(legs), 12)
            self.assertAlmostEqual(sum(abs(v) for v, _ in legs), 57.6)
            self.assertTrue(all(a[0]*b[0] < 0. for a, b in zip(legs, legs[1:])))

    def test_every_control_interval_and_gap_is_accounted_for(self):
        from v3_travel_data import windows

        def row(stage, writer='policy', leg=0):
            return dict(stage_pre=stage, travel=dict(writer=writer, leg=leg),
                        obs=dict(speed=0.), cmd=dict(waiting=False, detour=False, stage=stage))

        rows = [row('Prepare', 'prefix') for _ in range(5)]
        for stage in ('ToBay', 'Seal', 'ExitBay', 'EnterDock', 'Tip', 'ReturnPark'):
            writer = 'prefix' if stage in ('Seal', 'Tip') else 'policy'
            rows.extend(row(stage, writer, int(stage == 'EnterDock')) for _ in range(5))
        rows.append(row('Complete', 'prefix'))
        spec = trial('circuit', 19)
        parts = windows(rows, spec)
        self.assertEqual([(s, len(t)) for s, t, _ in parts], [('ToBay', 5), ('haul', 10), ('ReturnPark', 5)])
        failed = windows(rows[:25], spec, rejected=True)
        self.assertEqual([(s, len(t)) for s, t, _ in failed], [('ToBay', 5), ('haul', 10)])
        self.assertEqual(failed[-1][1][-1], 24)
        for i, field, value in [(7, 'writer', 'prefix'), (12, 'writer', 'policy'),
                                 (17, 'leg', 1), (26, 'writer', 'policy')]:
            with patch.dict(rows[i]['travel'], {field: value}), self.assertRaises(ValueError):
                windows(rows, spec)
        with patch.dict(rows[23]['cmd'], {'waiting': True}), self.assertRaises(ValueError):
            windows(rows, spec)

    def test_selection_excludes_missing_cases_and_failed_truth_stops(self):
        from v3_travel_cases import development, evaluation, circuit, extended
        from v3_travel_select import score
        seeds = [{s['seed'] for s in group.values()} for group in
                 (development(), evaluation(), circuit(), extended())]
        self.assertEqual(sum(map(len, seeds)), len(set().union(*seeds)))
        c = dict(any_over_1pct=1, any_over_10pct=1, outside_lock_over_1pct=0, intent_lock=1)
        drive = dict(combined=1, combined_outside=0, with_motor=1, with_motor_outside=0)
        suite = {k: dict(spec=s, steps=300, corrections=c, drive=drive, command_replay_error=0., passed=True,
                         complete=True, duration_s=3., spatial_rmse=[.01], max_abs_hinge_rad=.3,
                         carry_rms_mm=[.5, .5], carry_peak_mm=[1., 1.]) for k, s in development().items()}
        self.assertTrue(score(suite)['eligible'])
        with patch.dict(suite['v'], passed=False):
            self.assertFalse(score(suite)['eligible'])
        with patch.dict(drive, combined_outside=4):
            self.assertFalse(score(suite)['eligible'])
        with self.assertRaises(ValueError):
            score(dict(suite, additional=suite['a']))
        with patch.dict(suite['a'], spec=evaluation()['s1']), self.assertRaises(ValueError):
            score(suite)

    def test_paired_statistics_keep_failures_and_different_prefixes(self):
        from v3_travel_report import paired
        ref = dict(prefix_sha256='a', passed=True, duration_s=3., spatial_rmse=[.1])
        stats = paired(dict(a=ref, b=ref), dict(a=ref, b=dict(ref, prefix_sha256='b', passed=False)))
        self.assertEqual(stats['n'], 2)
        self.assertEqual(stats['seconds_a'], 3.)
        self.assertEqual(stats['unmatched_prefixes'], ['b'])
        self.assertEqual(stats['excluded_from_timing'], ['b'])
        with self.assertRaises(ValueError):
            paired(dict(a=ref), dict(b=ref))

    def test_actuator_clamp_is_counted_even_if_receipt_matched(self):
        from v3_drive_audit import reconstruct, summarize
        # One integration clamp, then one outward block and an inward
        # turn. The final step touches a motor-speed limit separately.
        trace = np.array([[0, .01, .22, .399, .399, .4, 0, 0, 0, 0],
                          [1, .01, 0., .4, .4, .4, 0, 0, 0, 0],
                          [2, .01, -.1, .4, .4, .399, 2, 0, 0, 0]])
        receipt = np.array([[.01, .22], [.01, .21], [.01, -.1]])
        gamma = [.399, .401, .402]
        values = reconstruct(trace, receipt, gamma)
        upper = np.zeros((3, 4))
        upper[1, 0] = .1
        report = summarize(values, np.arange(3), upper, np.array([False, True, False]))
        self.assertEqual(report['hinge_block'], 1)
        self.assertEqual(report['target_clamp'], 1)
        self.assertEqual(report['combined'], 2)
        self.assertEqual(report['combined_outside'], 1)
        self.assertEqual(report['with_motor'], 3)
        for i, j, value in [(1, 2, .21), (2, 3, 0.), (1, 0, 2), (1, 6, 9), (1, 9, np.nan)]:
            bad = trace.copy()
            bad[i, j] = value
            with self.assertRaises(ValueError):
                reconstruct(bad, receipt, gamma)

    def test_common_distance_cannot_reward_an_early_failure(self):
        from v3_travel_report import common_distance

        def episode(x):
            return dict(legs=[dict(index=0, forward=True, lateral_every_20cm_m=x)])

        a = dict(short=episode([.04]), none=episode([]))
        b = dict(short=episode([.01, .30]), none=episode([.1]))
        stats = common_distance(a, b)
        self.assertEqual(stats['no_shared_distance'], ['none'])
        self.assertEqual(stats['paired'], 1)
        self.assertAlmostEqual(stats['mean_delta_m'], .03)
        self.assertEqual(stats['lower'], 0)

    def test_directional_rmse_uses_equal_distances_and_joint_pass_times(self):
        from v3_travel_report import by_direction

        def example(ok, forward, samples):
            leg = dict(forward=forward, index=0, lateral_every_20cm_m=samples, steps=30)
            return dict(legs=[leg], spec=dict(course='haul'), passed=ok)

        a = dict(full=example(True, True, [1., 1., 4.]), part=example(False, True, [4.]),
                 reverse=example(False, False, []))
        b = dict(full=example(True, True, [1., 2.]), part=example(True, True, [3., 1.]),
                 reverse=example(True, False, [2.]))
        score = by_direction(a, b)
        self.assertEqual(score['loaded_forward']['bins'], 3)
        self.assertEqual(score['loaded_forward']['joint_legs'], 1)
        self.assertEqual(score['loaded_forward']['joint_time_s'], [.3, .3])
        np.testing.assert_allclose(score['loaded_forward']['rmse_m'], np.sqrt([6., 14./3]))
        self.assertEqual(score['loaded_reverse']['rmse_m'], [None, None])
        self.assertEqual(score['loaded_reverse']['no_common_bins'], [['reverse', 0]])

    def test_paired_loads_are_real_distinct_and_not_test_conditions(self):
        from v3_travel_cases import evaluation, regression
        seeds = {s['seed'] for s in [*evaluation().values(), *regression().values()]}
        for batch in range(6):
            cases = training(batch, 12000, loaded=True, paired=True)
            active = [s for s in cases.values() if s['course'] == 'haul']
            self.assertEqual(len(active), 4)
            self.assertEqual({(s['program'], s['fixture']) for s in active},
                             {(p, f) for p in ('S', 'R') for f in ('standard', 'cross')})
            self.assertTrue(all(s['seed'] not in seeds for s in cases.values()))
        with self.assertRaises(ValueError):
            training(1, 12000, loaded=False, paired=True)

    def test_supplementary_pairs_use_new_seeds_and_same_geometry(self):
        from v3_travel_stress import design
        from v3_travel_suite import ARMS
        used = {x['seed'] for _, _, groups in ARMS.values() for x in groups.values()}
        noise, base = design(True), design(False)
        self.assertEqual({k: dict(v, sample=None) for k, v in noise.items()}, base)
        self.assertEqual(len(set(t['sample'] for t in noise.values())), 10)
        self.assertEqual(len(set(t['seed'] for t in noise.values())-used), 10)
        self.assertEqual({(v['fixture'], v['height'], v['program'])
                          for v in noise.values() if v['course'] == 'haul'},
                         {(a, h, p) for a in ('standard', 'cross')
                          for h in (.94, 1.06) for p in ('S', 'R')})

    def test_comparator_noise_does_not_replace_the_calibrated_mean(self):
        from v3_travel_stress import variant
        main = dict(log_std=np.log(STD), log_gain=np.log(INITIAL))
        calibration = {k: v+.01 for k, v in main.items()}
        model = variant(main, 'noPPO', calibration)
        np.testing.assert_array_equal(model['log_gain'], calibration['log_gain'])
        np.testing.assert_array_equal(model['log_std'], main['log_std'])
        self.assertTrue(np.all(model['log_std'] != calibration['log_std']))
        with self.assertRaises(ValueError):
            variant(main, 'noPPO', {'log_std': main['log_std']})

    def test_replication_keeps_sensors_exploration_and_validation_separate(self):
        from v3_travel_replicates import OFFSETS, cases
        from v3_travel_stress import design
        from v3_travel_suite import ARMS
        history = [v for _, _, tasks in ARMS.values() for v in tasks.values()]
        history.extend(design(True).values())
        for offset, n in ((0, 5), (4000, 3), (8000, 6), (12000, 3)):
            for i in range(n):
                history.extend(training(i, offset, loaded=True, paired=offset == 12000).values())
        used = {v[k] for v in history for k in ('seed', 'sample')}
        test = cases()
        self.assertEqual(len(test), 16)
        self.assertEqual(len(set(v['seed'] for v in test.values())-used), len(test))
        self.assertTrue(all(v['sample'] is None for v in test.values()))
        used.update(v['seed'] for v in test.values())
        for offset in OFFSETS.values():
            for i in range(2):
                tasks = training(i, offset, loaded=True, paired=True)
                unique = {v[k] for v in tasks.values() for k in ('seed', 'sample')}
                self.assertEqual(len(unique-used), 32)
                used |= unique


class FollowupTests(unittest.TestCase):
    def test_tail_repeats_are_separate_from_new_seeds(self):
        from v3_travel_stress import design
        from v3_travel_tail import cases, comparison
        tasks = cases()
        previous = design(True)
        self.assertEqual(len(tasks), 12)
        self.assertEqual(len({s['sample'] for s in tasks.values()}), 12)
        for field in ('seed', 'sample'):
            old = {s[field] for s in previous.values()}
            self.assertEqual({key for key, s in tasks.items() if s[field] in old}, {'w4', 'w5'})
        for k, s in tasks.items():
            self.assertEqual(dict(previous[k[:2]], seed=s['seed'], sample=s['sample']), s)
        trial0 = dict(prefix_sha256='p', t0=120, passed=False, physical_passed=False,
                      carry_peak_mm=[2.5, .3])
        trial1 = dict(trial0, passed=True, physical_passed=True, carry_peak_mm=[.5, .3])
        ref = dict(a=trial1, b=trial1)
        alt = dict(a=trial0, b=dict(trial0, t0=125))
        results = comparison(alt, ref)
        self.assertEqual(results['matched_lift_delta_mm'], {'a': 2.})
        self.assertEqual(results['reference_only_passed'], ['a'])

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'Offline PyTorch optional')
    def test_exact_optimizer_replay_rejects_a_different_adam_moment(self):
        import torch
        from v3_retrain import compare
        state = dict(moment=[torch.tensor([0., 1.])], actor='unchanged')
        self.assertEqual(compare(state, state), 2)
        with self.assertRaisesRegex(ValueError, 'Tensor mismatch'):
            compare(state, dict(state, moment=[torch.tensor([0., 1.00001])]))
        with self.assertRaisesRegex(ValueError, 'State keys'):
            compare(state, dict(state, stale=True))

    def test_direction_intent_is_the_20hz_target_before_interpolation(self):
        from v3_travel_data import confirmed_direction
        a = np.zeros((3, 4))
        a[1:, 0] = [.03343, .03867]
        receipt = np.zeros((15, 4))
        receipt[4, 0] = -.017744
        rows = [dict(path_pre=dict(forward=True), travel=dict(lock=5 <= k < 10))
                for k in range(15)]
        e = SimpleNamespace(spec=dict(mode='policy'), rows=rows, sent=receipt, shadow=dict(action=a))
        self.assertLess(.8*receipt[4, 0]+.2*2*a[1, 0], 0.)
        self.assertTrue(confirmed_direction(e, 5, 14))
        self.assertFalse(confirmed_direction(e, 5, 9))
        receipt[7, 0] = .005
        self.assertFalse(confirmed_direction(e, 5, 14))
        receipt[7, 0] = 0.
        a[2, 0] = .00049
        self.assertFalse(confirmed_direction(e, 5, 14))
        a[2, 0] = .03867
        rows[8]['travel']['lock'] = False
        self.assertFalse(confirmed_direction(e, 5, 14))

    def test_noise_removal_resets_to_the_observed_receipt_each_decision(self):
        from v3_travel_events import event_counts
        ticks = np.arange(5, 15)
        rows = [dict(obs=dict(lift=.07, curl=.095), path_pre=dict(forward=True, speed_limit=.65),
                     stage_pre='travel', travel=dict(lock=False)) for _ in range(15)]
        sent = np.tile(np.array([.0, .0, .07, .095]), (15, 1))
        act = np.zeros((3, 4))
        # The first sample asks for .2 m/s. A second .18 m/s request is legal
        # from the actual .09 m/s, but illegal from the noise-free zero speed.
        act[1:, 0] = [.1, .09]
        mean = np.arctanh(act)
        mean[1, 0] = 0.
        delta = np.zeros((10, 4))
        delta[:5, 0] = np.linspace(.022, .11, 5)/.09
        sent[5:, 0] = np.arange(1, 11)*.018
        e = SimpleNamespace(ticks=ticks, rows=rows, sent=sent, drive={}, delta=delta,
                            shadow=dict(action=act, mu=mean), spec=dict(mode='policy', sample=42))
        with patch('v3_travel_events.intervention', return_value=np.zeros(15, dtype=bool)):
            stat, events = event_counts(e, 'probe', 's')
            self.assertEqual([r['tick'] for r in events], list(range(5, 10)))
            self.assertEqual((stat['sample_only'], stat['mean_outside'], stat['slew']), (5, 0, 5))
            e.ticks = ticks[1:]
            with self.assertRaisesRegex(ValueError, 'decision prefix'):
                event_counts(e, 'probe', 's')

    def test_peak_is_decomposed_using_the_previous_accepted_command(self):
        from v3_travel_report import posture_diagnostics
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'p.exec.csv'
            header = 'tick,accepted,lift,curl,lift_cmd,curl_cmd,left_n,right_n,curl_n\n'
            records = ('0,1,.07,.095,.0702,.0947,2000,9000,230\n'
                       '1,1,.066,.096,.071,.095,-106000,95000,300\n'
                       '2,1,.070,.095,.07,.094,0,0,-109001\n')
            path.write_text(header+records)
            row = dict(t0=1, t1=2, steps=2, spec={'course': 'h1'}, carry_peak_mm=[4., 1.])
            diag = posture_diagnostics(root, 'p', row)
            self.assertEqual((diag['lift_peak_tick'], diag['lift_outside_2mm']), (1, 1))
            self.assertAlmostEqual(diag['lift_target_error_mm'], .2)
            self.assertAlmostEqual(diag['lift_tracking_error_mm'], -4.2)
            self.assertAlmostEqual(diag['curl_tracking_error_mm'], 1.3)
            self.assertEqual(diag['lift_force_at_peak_n'], 106000)
            self.assertEqual((diag['lift_high_force'], diag['curl_high_force']), (1, 1))
            path.write_text(header+records.replace('0,1,', '0,0,', 1))
            with self.assertRaisesRegex(ValueError, 'Missing previous'):
                posture_diagnostics(root, 'p', row)

    def test_followup_avoids_reusing_main_or_replication_seeds(self):
        from v3_travel_cases import circuit
        from v3_travel_followup import STUDIES, fresh
        from v3_travel_replicates import cases
        from v3_travel_stress import design
        from v3_travel_suite import ARMS
        used = {v['seed'] for _, _, group in ARMS.values() for v in group.values()}
        used.update(v['seed'] for group in (cases(), design(False)) for v in group.values())
        seeds = {spec['seed'] for spec in fresh().values()}
        self.assertFalse(used & seeds)
        self.assertEqual(len(seeds), 8)
        self.assertEqual(STUDIES['freshNew'][2], STUDIES['freshRef'][2])
        self.assertEqual(list(STUDIES['knownNew'][2].values()), [circuit()['c7']]*2)
        self.assertEqual(sum(len(arm[2]) for arm in STUDIES.values()), 35)

    def test_followup_has_no_permission_to_change_any_other_parameters(self):
        from v3_travel_followup import changes
        before = dict(log_turn=np.zeros(5), log_gain=np.zeros(18), memory=np.ones(5))
        after = {k: v.copy() for k, v in before.items()}
        after['log_turn'][:] = .21
        after['log_gain'][4:11] = -.14
        self.assertEqual(changes(before, after), 12)
        for field, i, value in (('log_turn', 0, .9), ('log_gain', 1, .001),
                                ('log_gain', 11, .01), ('log_gain', 7, .3), ('memory', 0, .1)):
            probe = {k: v.copy() for k, v in after.items()}
            probe[field][i] = value
            with self.assertRaises(ValueError):
                changes(before, probe)

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'Offline PyTorch optional')
    def test_reverse_sampling_is_mirrored_causal_and_reproducible(self):
        import torch
        from v3_travel_recovery import reserve_loss, reverse
        inputs = dict(length=16., cap=1.4, angles=[0., -.3, 0., .3, 0.], change_m=8.)
        library = torch.ones(4, 12, 5)
        trial_a, disturbance, curve = reverse(inputs, library, 128, 501)
        trial_b, same, _ = reverse(inputs, library, 128, 501)
        for a, b in zip(trial_a+disturbance, trial_b+same):
            self.assertTrue(torch.equal(a, b))
        gear, loaded, speed, length = trial_a[:4]
        self.assertTrue((gear == -1.).all() and (loaded == 0.).all())
        self.assertTrue((library == 1.).all())
        first = curve(length*.25)
        self.assertTrue(first.min() < 0. and first.max() > 0.)
        self.assertTrue(torch.allclose(first, -curve(length*.75), atol=1.e-6))
        self.assertTrue(torch.allclose(curve(length*2.), torch.zeros_like(gear)))
        rates = torch.tensor([0., .27, -.27], requires_grad=True)
        z = torch.zeros_like(rates)
        cost = reserve_loss(speed[:3], z, z, gear[:3], rates)
        self.assertEqual(cost[0], 0.)
        self.assertEqual(cost[1], cost[2])
        cost.sum().backward()
        self.assertGreater(rates.grad[1], 0.)
        self.assertLess(rates.grad[2], 0.)


class ApproachTests(unittest.TestCase):
    def test_increment_accounting_slices_ramps_and_excludes_current_action(self):
        from v3_travel_accumulation import attribution
        ticks = np.arange(5, 13)
        action = np.zeros((3, 4))
        action[1, 2:], action[2, 2:] = (1., -1.), (-1., 1.)
        # At k=12 only two fifths of the second decision can have acted.
        accepted = np.zeros((len(ticks), 2))
        accepted[0] = [.1, -.1]
        accepted[-1] = [2.3, -3.]
        measured = accepted+.2
        net, total, residual, tracking = attribution(ticks, action, measured, accepted)
        np.testing.assert_allclose(net[0], [0., 0.])
        np.testing.assert_allclose(net[5], [4.2, -5.75])
        np.testing.assert_allclose(net[-1], [2.52, -3.45])
        np.testing.assert_allclose(total[-1], [5.88, 8.05])
        np.testing.assert_allclose(residual[-1], [-.32, .55])
        np.testing.assert_allclose(tracking[-1], [.2, .2])
        with self.assertRaisesRegex(ValueError, 'carry prefix'):
            attribution(np.delete(ticks, 1), action, measured[1:], accepted[1:])

    def test_two_individual_lift_servos_and_bucket_deadband(self):
        from v3_travel_accumulation import deadband
        left = np.array([.07, .07002, .07], np.float32)
        right = np.array([.07, .06998, .07], np.float32)
        curl = np.full(3, .095, np.float32)
        goal = curl.copy()
        goal[-1] += .00001
        lo, hi = deadband(.5*(left+right), left-right, curl, np.full(3, .07), goal)
        np.testing.assert_array_equal(lo, [True, False, False])
        np.testing.assert_array_equal(hi, lo)

    def test_confirmation_design_disjoint_balanced_and_contains_recovery(self):
        from v3_travel_confirm import tests as confirm
        from v3_travel_value import tests as price
        from v3_travel_challenge import PROBES, designs
        def seeds(groups):
            return [s[k] for _, trials in groups.values() for s in trials.values()
                    for k in ('seed', 'sample') if s[k] is not None]
        plan = confirm()
        keys = seeds(plan)
        self.assertEqual(len(keys), 54)
        self.assertEqual(len(set(keys)), len(keys))
        for earlier in (price(), PROBES, designs()):
            self.assertTrue(set(keys).isdisjoint(seeds(earlier)))
        self.assertEqual(set(plan['pose'][1]), {'pose1', 'pose2'})
        self.assertEqual(len(plan['route'][1]), 28)
        for group, (role, trials) in plan.items():
            self.assertTrue(all((s['sample'] is not None) == (role == 'stress') for s in trials.values()))
            loads = [s for s in trials.values() if s['fixture'] != 'empty']
            for h in {s['height'] for s in loads}:
                cells = [(s['fixture'], s['program']) for s in loads if s['height'] == h]
                self.assertEqual(len(cells), 4)
                self.assertEqual(len(set(cells)), 4)

    def test_ranking_rejects_failed_probe_and_lower_level_intervention(self):
        from v3_travel_confirm import PROBE, rank
        def rows(group):
            return {k: dict(passed=True, physical_passed=True, steps=500, duration_s=5.,
                            complete=True, corrections=dict(intent_lock=0, any_over_1pct=0,
                            any_over_10pct=0, outside_lock_over_1pct=0), max_abs_hinge_rad=.10,
                            physical_steps=550, drive=dict(combined=0, combined_outside=0, drive_guard=0,
                            with_motor=0, with_motor_outside=0, motor_limit_any=0),
                            carry_rms_mm=[.5, .5], carry_peak_mm=[.5, .5], spec=v,
                            spatial_rmse=[.01], command_replay_error=0.) for k, v in PROBE[group][1].items()}
        self.assertTrue(rank(rows('dev'), rows('faults'))['eligible'])
        for k in ('s', 'cr1'):
            dev = rows('dev')
            dev[k]['passed'] = False
            self.assertFalse(rank(dev, rows('faults'))['eligible'])
        for channel in ('drive_guard', 'motor_limit_any'):
            faults = rows('faults')
            faults['b0e10']['drive'][channel] = 1
            self.assertFalse(rank(rows('dev'), faults)['eligible'])

    def test_matched_checkpoint_only_borrows_reference_noise(self):
        from v3_travel_guard import paired_parameters
        actor = dict(weight=np.eye(3), log_gain=np.arange(18), log_std=np.arange(4))
        ref = {k: -v.copy() for k, v in actor.items()}
        clean = paired_parameters(actor, ref)
        np.testing.assert_array_equal(clean['log_std'], ref['log_std'])
        for k in ('weight', 'log_gain'):
            np.testing.assert_array_equal(clean[k], actor[k])
            self.assertFalse(np.shares_memory(clean[k], actor[k]))

    def test_quick_check_uses_exactly_one_case_of_each_course(self):
        from v3_travel_cases import evaluation
        from v3_travel_check import scenarios
        cases = scenarios()
        self.assertEqual(list(cases), ['f3', 'h3', 'hr1', 'l1'])
        for k, case in cases.items():
            self.assertEqual(case, evaluation()[k])
            self.assertIsNone(case['sample'])
            self.assertEqual(case['mode'], 'policy')

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'Offline PyTorch optional')
    def test_conditional_slew_probability_matches_real_five_frame_ramp(self):
        import torch
        from v3_travel_slew import expected
        # Mid-quantile integration with the real adapter. Include an
        # opposite proposal, route cap and the two possible change limits.
        for gear, velocity, target in [(1, .4, .49), (-1, .70, .609),
                                       (-1, .006, .001), (1, .965, .999)]:
            v, m = torch.tensor([velocity, target], dtype=torch.float64)
            mean, var = expected(v, m, 1., .003, variance=True)
            quantiles = (torch.arange(512, dtype=torch.float64)+.5)/512.
            noise = torch.special.ndtri(quantiles)
            samples = torch.tanh(torch.atanh(m*.5)+.003*noise).numpy()
            counts = []
            for draw in samples:
                guard = TravelRamp('policy')
                prev = np.array([gear*velocity, 0., .070, .095])
                hit = 0
                for tick in range(5):
                    cmd = [gear*draw, 0., 0., 0.] if not tick else None
                    prev, info = guard.step(tick, prev, cmd, gear, 1., [.070, .095])
                    hit += int(abs(info['raw'][0]-prev[0]) > .0009)
                counts.append(hit)
            self.assertAlmostEqual(float(mean), float(np.mean(counts)), delta=.011)
            self.assertAlmostEqual(float(var), float(np.var(counts)), delta=.05)

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'Offline PyTorch optional')
    def test_auxiliary_stop_requires_contiguous_rest(self):
        import torch
        from v3_travel_slew import horizon
        path = torch.zeros((16, 2, 7))
        path[2, 0, 4] = .5
        path[6, 1, 2] = .04
        path[12, 1, 2] = .03
        valid, active, end = horizon(path)
        self.assertEqual(valid.tolist(), [True, False])
        self.assertEqual(end.tolist(), [10, 15])
        self.assertEqual(active.sum(0).tolist(), [11, 16])

    def test_distinguish_torque_exposure_from_out_of_range_measurements(self):
        from v3_travel_capacity import CURL_FORCE, LIFT_FORCE, force_mask, runs
        data = np.array([[0., LIFT_FORCE-.9, -CURL_FORCE], [LIFT_FORCE+.2, 0., 0.],
                         [LIFT_FORCE-1.1, -LIFT_FORCE+1.1, 0.], [0., LIFT_FORCE, 0.]])
        mask = force_mask(data)
        self.assertEqual(mask.sum(0).tolist(), [1, 2, 1])
        self.assertEqual(runs(mask[:, :2].any(1)), [(0, 2), (3, 4)])
        self.assertEqual(runs(np.zeros(10, bool)), [])
        with self.assertRaisesRegex(ValueError, 'ceiling'):
            force_mask(data+3.)
        with self.assertRaisesRegex(ValueError, 'finite'):
            force_mask(np.full((2, 3), np.nan))

    def test_matched_budget_assigns_separate_probe_and_test_seeds(self):
        from v3_travel_challenge import designs, OFFSET as first
        from v3_travel_value import tests, OBJECTIVES, OFFSET, UPDATES, ENDPOINTS
        self.assertEqual(len(OBJECTIVES), 3)
        self.assertTrue(all(ENDPOINTS[name].endswith('ppo04') for name in OBJECTIVES))
        self.assertEqual(sum(len(t) for _, t in tests().values()), 32)
        other = [t for _, t in designs().values()]
        other += [training(i, first, loaded=True, paired=True) for i in range(2)]
        known = {r[k] for g in other for r in g.values() for k in ('seed', 'sample')}
        fresh = [training(i, OFFSET, loaded=True, paired=True) for i in range(UPDATES)]
        self.assertEqual(sum(len(g) for g in fresh), 64)
        fresh += [t for _, t in tests().values()]
        ids = [r[k] for g in fresh for r in g.values() for k in ('seed', 'sample') if r[k]]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(ids) & known)

    def test_run_queue_must_reject_the_same_output_and_can_mix_groups(self):
        from v3_travel_run import run_queue
        path = Path('/tmp/example')
        jobs = [(path/'x', path/'a', 'e01'), (path/'y', path/'b', 'e01')]
        with patch('v3_travel_run.execute') as worker:
            run_queue(jobs, path/'n', [path/'u'], 88)
            self.assertEqual(worker.call_count, 2)
            self.assertEqual([call.args[0] for call in worker.call_args_list], [path/'x', path/'y'])
            with self.assertRaisesRegex(ValueError, 'repeated'):
                run_queue([jobs[0], (path/'x', path/'b', 'e01')], path/'n', [path/'u'], 88)
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                run_queue(jobs, path/'n', [path/'u', path/'u'], 88)

    def test_fixed_endpoint_and_disjoint_sensor_and_action_seeds(self):
        from v3_travel_challenge import OFFSET, MODELS, PROBES, designs, stages
        from v3_travel_cases import evaluation
        from v3_travel_followup import fresh
        from v3_travel_replicates import cases
        from v3_travel_tail import cases as stress
        self.assertEqual(MODELS['ppo'], 'approach/ppo02')
        self.assertEqual(set(stages('comparisons')[0]), {'main', 'fit', 'ppo'})
        self.assertEqual([len(tasks) for _, tasks in designs().values()], [16, 8, 8])
        with self.assertRaises(ValueError):
            stages('validation')
        known = [fresh(), cases(), stress(), evaluation()]+[group for _, group in PROBES.values()]
        used = {s[k] for group in known for s in group.values() for k in ('seed', 'sample')}
        worlds = [training(j, OFFSET, loaded=True, paired=True) for j in range(2)]
        for role, tasks in designs().values():
            self.assertTrue(all((spec['sample'] is not None) == (role == 'stress')
                                for spec in tasks.values()))
            worlds.append(tasks)
        seeds = [s[k] for group in worlds for s in group.values() for k in ('seed', 'sample')
                 if s[k] is not None]
        self.assertEqual(len(seeds), len(set(seeds)))
        self.assertFalse(set(seeds) & used)

    def test_screen_requires_physical_pass_and_no_drive_guard(self):
        from v3_travel_challenge import screen
        dev = dict(n=9, passed=9, with_motor_outside=0)
        faults = dict(n=2, passed=2, actuator_guard=0, outside=97)
        inputs = dict(dev=dev, faults=faults)
        self.assertTrue(screen(inputs)['eligible'])
        for key, field, value in [('dev', 'passed', 8), ('dev', 'with_motor_outside', 1),
                                  ('faults', 'passed', 1), ('faults', 'actuator_guard', 1)]:
            case = dict(inputs)
            case[key] = dict(inputs[key], **{field: value})
            self.assertFalse(screen(case)['eligible'])
        # A diagnostic result must never change the development decision.
        self.assertEqual(screen(inputs), screen(dict(inputs, known={}, route={}, loop={})))

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'Offline PyTorch optional')
    def test_approach_uses_matched_random_draws_and_mirrored_geometry(self):
        import torch
        from v3_travel_envelope import inbound
        from v3_travel_robust_fit import replicate
        path = dict(length=12., cap=1.32, low=2., high=7., angles=[0., .35, .35, .2, 0.])
        lib = torch.ones(6, 12, 5)
        data, shock, curve = inbound(path, lib, 32, 1)
        g, loaded, _, length = data[:4]
        self.assertTrue(((g == 1.) & (loaded == 1.)).all())
        self.assertTrue((shock[0] > 0.).all() and (shock[0] < length).all())
        self.assertTrue((lib == 1.).all())
        mid = curve(.5*length)
        self.assertTrue(mid.min() < 0. and mid.max() > 0.)
        group, shocks, fn = replicate(data, shock, curve, 3)
        for xs in group+shocks:
            first, second, third = xs.chunk(3)
            self.assertTrue(torch.equal(first, second) and torch.equal(second, third))
        for factor in (0., .17, .35, .85, 1.2):
            self.assertTrue(torch.equal(fn(group[3]*factor), curve(length*factor).repeat(3)))

    @unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'Offline PyTorch optional')
    def test_synthetic_cost_does_not_reward_incomplete_motion_or_large_steering(self):
        import torch
        from v3_travel_robust_fit import score
        z = torch.zeros(8, 6, 8)
        # The second pair reaches the stop with neutral steering. Only
        # the third pair misses its terminal condition.
        z[:-1, 2:4, 2] = .399
        z[:, 4:, 3] = 11.
        costs = score(z, 2, 13., 1.04)
        self.assertEqual(costs.shape, (3,))
        self.assertLess(costs[0], costs[1])
        self.assertLess(costs[1], costs[2])
        z[:, 2:4, 4] = 1.25
        self.assertGreater(score(z, 2, 13., 1.04)[1], costs[1])


@unittest.skipUnless(importlib.util.find_spec('torch') is not None, 'Offline PyTorch optional')
class ScopeTests(unittest.TestCase):
    def test_turn_motion_and_work_position_are_distinct(self):
        from v3_travel_shock import excursion
        up, down = excursion([1., 1., 1.04, 1.02, .99], lag=2)
        self.assertAlmostEqual(up, 40.)
        self.assertAlmostEqual(down, 50.)
        self.assertEqual(excursion([1., 1.]), (0., 0.))
        with self.assertRaisesRegex(ValueError, 'Invalid cutting-edge'):
            excursion([0., np.nan], lag=1)

    def test_impact_search_keeps_the_policy_architecture_and_bounds(self):
        from v3_travel_shock import HIGH, LOW, ROUNDS, candidates, parameters, rank
        from shantui_yard.v3_rl_actor import INITIAL, TURN
        parent = dict(log_gain=np.log(INITIAL), log_turn=np.log(TURN), gru=np.arange(12))
        rng = []
        for i in range(ROUNDS+1):
            points = candidates(i, rng)
            self.assertEqual(len(points), 6)
            self.assertIsNone(points[0])
            self.assertEqual(len({tuple(v) for v in points[1:]}), 5)
            for x in [*points, LOW, HIGH]:
                p = parameters(parent, x)
                np.testing.assert_array_equal(p['gru'], parent['gru'])
                for area in [slice(0, 6), slice(8, None)]:
                    np.testing.assert_array_equal(p['log_gain'][area], parent['log_gain'][area])
                self.assertTrue((abs(p['log_turn']-np.log(TURN)) <= 2.).all())
                self.assertTrue((abs(p['log_gain']-np.log(INITIAL)) <= 1.5).all())
            order = rank([dict(passed=3 if j == 1 else 4, score=j) for j in range(6)])
            self.assertEqual(order, [2, 3, 4, 5, 1])
            rng.append(dict(points=points, order=order))
        with self.assertRaises(ValueError):
            parameters(parent, [0.]*7)

    def test_supplementary_holdout_uses_fresh_single_actor_assignments(self):
        from v3_travel_shock import ROUNDS, lessons, holdout
        learn = [v for i in range(ROUNDS+1) for v in lessons(i).values()]
        test = [v for _, plan in holdout().values() for v in plan.values()]
        self.assertEqual((len(learn), len(test)), (28, 56))
        self.assertEqual(len({r['seed'] for r in learn+test}), len(learn+test))
        layouts = lambda items: {(s['program'], s['fixture'], s['height']) for s in items}
        self.assertFalse(layouts(learn) & layouts(test))
        self.assertFalse(layouts(learn[:16]) & layouts(learn[16:]))
        self.assertEqual(sum(r['sample'] is not None for r in test), 8)
        self.assertTrue(all(r['mode'] == 'policy' for r in learn+test))

    def test_suffix_vs_policy_endpoint_failure(self):
        from v3_travel_handover import terminal_info
        row = dict(tick=504, stage_pre='ReturnPark', travel={'writer': 'suffix'},
                   obs=dict(x=-9.99, y=-12.6, yaw=0.),
                   path_pre={'goal': [-10., -12.8, 0., 0.]}, cmd={'reason': 'Travel endpoint error'})
        report = terminal_info(row)
        self.assertEqual(report['terminal_writer'], 'suffix')
        self.assertGreater(report['endpoint_mm'], 200.)
        row['obs'].update(y=-12.8, yaw=2*np.pi+.08)
        row['travel']['writer'] = 'policy'
        self.assertEqual(terminal_info(row)['terminal_writer'], 'policy')
        self.assertAlmostEqual(terminal_info(row)['endpoint_yaw_rad'], .08)
        row['obs']['yaw'] = .05
        with self.assertRaisesRegex(ValueError, 'endpoint fault'):
            terminal_info(row)

    def test_integer_grid_includes_decimal_endpoints_without_extrapolation(self):
        from v3_travel_grid import integer_crossings
        for k in range(1, 601):
            end = k/5.
            near = np.nextafter(end, 0.)
            self.assertEqual(len(integer_crossings([0., near])), k-1)
            samples = integer_crossings([0., near, end, end, near])
            self.assertEqual((len(samples), samples[-1]), (k, 2))
        np.testing.assert_array_equal(integer_crossings([.2, .4, .3, .6, .42]), [0, 1, 3])
        with self.assertRaisesRegex(ValueError, 'Invalid reach'):
            integer_crossings([0., np.inf])

    def test_non_adjacent_windows_and_interlocks_split_corrections(self):
        from v3_travel_scope import contiguous
        ticks = np.array([5, 6, 7, 8, 118, 119, 120])
        chunks = contiguous(ticks, [True, True, False, True, True, True, False])
        self.assertEqual([ticks[g].tolist() for g in chunks], [[5, 6], [8], [118, 119]])
        self.assertEqual(contiguous(ticks, np.zeros(7, dtype=bool)), [])
        with self.assertRaisesRegex(ValueError, 'control clock'):
            contiguous([1, 1], [False, True])

    def test_exact_twenty_centimetre_endpoint_and_incomplete_leg(self):
        from v3_travel_data import first_crossings
        before = np.nextafter(3.4, 0.)
        self.assertGreater(17*.20, 3.4)
        self.assertEqual(len(first_crossings([0., before])), 16)
        exact = first_crossings([0., 2., before, 3.4, 3.4, 3.35])
        self.assertEqual((len(exact), exact[-1]), (17, 3))
        self.assertTrue(all(exact[:10] == 1))
        self.assertEqual(len(first_crossings([.10, .14, .11])), 0)
        with self.assertRaises(ValueError):
            first_crossings([0., np.nan])

    def test_existing_reachable_distance_grid_unchanged(self):
        from v3_travel_data import first_crossings
        curve = np.r_[np.linspace(0., 2., 37), np.linspace(1.9, 12.5, 128)]
        grid = np.arange(1, int(max(curve)/.20)+1)*.20
        old = np.searchsorted(np.maximum.accumulate(curve), grid)
        np.testing.assert_array_equal(first_crossings(curve), old)

    def test_exclude_previously_sampled_and_offset_probes(self):
        from v3_travel_scope import include, check_assignments
        self.assertFalse(include('validation/extended', 'pose2', {'course': 'pose2'}))
        self.assertFalse(include('tail/noise', 'w5', {'course': 'haul'}))
        self.assertTrue(include('tail/noise', 'w5r4', {'course': 'haul'}))
        mission = dict(name='haul', program='R', fixture='cross', height=.98, seed=10, sample=None)
        coverage = check_assignments([mission, dict(mission, sample=17), dict(mission, seed=11)])
        self.assertEqual((coverage['assignments'], coverage['without_action_seed'],
                          coverage['without_seeds']), (3, 2, 1))
        with self.assertRaises(ValueError):
            check_assignments([mission, dict(mission, trial='new-name')])

    def test_aggregate_keeps_missions_and_frames_distinct(self):
        from v3_travel_scope import summarize
        a = dict(steps=25, passed=True, physical=True, locks=5, upper=0, drive=0,
                 outside=0, motor=0, with_motor=0, hold_fail=False, fault=False, lift_mm=.4, curl_mm=.3)
        b = dict(a, steps=75, passed=False, upper=3, drive=3, outside=4, with_motor=4)
        c = dict(a, steps=100, motor=1, with_motor=1)
        scores = summarize([a, b, c])
        self.assertEqual((scores['n'], scores['physical'], scores['passed']), (3, 3, 2))
        self.assertEqual((scores['corrected'], scores['clean_pass']), (1, 1))
        self.assertAlmostEqual(scores['pct'], 2.)
        self.assertAlmostEqual(scores['worst_pct'], 400./75.)
        self.assertEqual((scores['outside'], scores['with_motor']), (4, 5))

    def test_material_comparison_rejects_wrong_assignment(self):
        from v3_travel_scope import pair_family
        a = dict(spec={'mode': 'policy', 'course': 'haul'}, material='sand')
        b = dict(a, spec=dict(a['spec'], mode='lpv'), material='gravel')
        with self.assertRaisesRegex(ValueError, 'actual material'):
            pair_family({'l1': a}, {'l1': b}, 'test')


class LiftStudyTests(unittest.TestCase):
    def test_speed_sensitivity_counts_measured_receipts_below_replay_tolerance(self):
        from types import SimpleNamespace
        from v3_travel_spread_report import receipt_motion, sensitivity
        case = SimpleNamespace(ticks=np.array([1, 2]), sent=np.array([[7.], [.2], [.3]]),
                               delta=np.array([[.0015/90.], [0.]]))
        # A 0.0015 mm/s replay error could hide a 0.001 mm/s threshold event.
        pairs = [(.2000015, .199, .2000015, .199, False, False),
                 (.3, .3, .3, .3, True, True)]
        outside, change, accepted, raw, gap = receipt_motion(case, pairs)
        self.assertEqual(sensitivity(change, outside)['gt_0.001'], 1)
        self.assertAlmostEqual(gap, .0015)
        self.assertAlmostEqual(accepted[0], 1.)
        self.assertAlmostEqual(raw[0], 1.0015)
        self.assertEqual(outside.tolist(), [True, False])

    def test_exploration_energy_and_raw_sensitivity_thresholds(self):
        from v3_travel_spread_report import normal_motion, sensitivity
        mu = np.array([0., .6, -.6])
        sigma = np.full_like(mu, .004)
        bias, square = normal_motion(mu, sigma)
        self.assertLess(bias[0], 1.e-13)
        self.assertAlmostEqual(square[1], square[2])
        self.assertGreater(bias[1], 0.)
        self.assertLess(square[0], 8.**2)
        delta = np.array([0., .9, .9001, 9.01])
        mask = np.array([True, True, True, False])
        counts = sensitivity(delta, mask)
        self.assertEqual((counts['gt_0.090'], counts['gt_0.900'], counts['gt_9.000']), (2, 1, 0))

    def test_exploration_protocol_crosses_only_the_sampling_law(self):
        from v3_travel_spread import design, training, OFFSET, UPDATES
        data = design()
        self.assertEqual(data['constant'], data['conditional'])
        self.assertEqual(len(data['constant'][1]), 20)
        old = [s for i in range(UPDATES) for s in training(i, OFFSET, loaded=True, paired=True).values()]
        new = [s for k, (_, p) in data.items() if k != 'constant' for s in p.values()]
        self.assertEqual((len(old), len(new)), (48, 46))
        ids = [s[c] for s in old+new for c in ('seed', 'sample') if s[c] is not None]
        self.assertEqual(len(ids), len(set(ids)))

    def test_lift_ranking_sensitivity_keeps_outcomes_and_original_order(self):
        from v3_travel_lift import METHODS
        from v3_travel_lift_sensitivity import alternative
        scores = {k: dict(missed=1, bad_exit=0, cost=8.) for k in METHODS}
        scores['fit'].update(bad_exit=3, cost=1.)
        scores['strong']['cost'] = 2.
        scores['mild'].update(missed=2, cost=0.)
        scores['zero']['cost'] = 0.
        original, other = alternative(scores)
        self.assertEqual((original[0], other[0]), ('strong', 'fit'))
        self.assertEqual(scores['fit']['bad_exit'], 3)
        self.assertEqual(original[-1], 'mild')
        self.assertNotIn('zero', other)

    def test_lift_sensitivity_needs_both_identical_assignments(self):
        from v3_travel_lift_sensitivity import pairs
        a = dict(tasks={'c': {'seed': 1}}, parent='p', source='s', role='test')
        groups = {'lift/test/zero/haul': a, 'lift/test/trained/haul': dict(a)}
        self.assertEqual(list(pairs(groups)), [('lift/test/sensitivity/haul', *groups)])
        for changed in (dict(parent='other'), dict(tasks={'c': {'seed': 2}}), dict(role='stress')):
            groups['lift/test/trained/haul'] = dict(a, **changed)
            with self.assertRaisesRegex(ValueError, 'Unpaired'):
                list(pairs(groups))

    def test_lift_assignments_separate_seen_cases_and_posture_probes(self):
        from v3_travel_lift import tests, known
        from v3_travel_shock import holdout
        tasks = tests()
        self.assertEqual({k:len(d) for k, (_, d) in tasks.items()},
                         dict(empty=22, pose=2, haul=24, loop=12, noise=12))
        self.assertEqual(len(known()), 16)
        seeds = [t['seed'] for _, d in tasks.values() for t in d.values()]
        self.assertEqual(len(set(seeds)), len(seeds))
        old = {s['seed'] for _, d in holdout().values() for s in d.values()}
        self.assertFalse(old & set(seeds))
        for part, (role, spec) in tasks.items():
            for trial in spec.values():
                self.assertEqual(trial['mode'], 'policy')
                self.assertEqual(trial['sample'] is not None, part == 'noise')
                self.assertEqual(trial['course'].startswith('pose'), part == 'pose')
                self.assertEqual(role == 'circuit', part == 'loop')

    def test_lift_order_uses_outcomes_before_cost_and_retains_zero_as_reference(self):
        from v3_travel_lift import METHODS, order, score
        values = {}
        for i, k in enumerate(METHODS):
            r = dict(physical_passed=k != 'mild', unity_exit=-6 if k == 'fit' else 0,
                     drive=dict(with_motor_outside=i), spatial_rmse=[.01], carry_peak_mm=[.1*i, .3])
            values[k] = score([(r, dict(both=1))])
        self.assertEqual(order(values), ['tail', 'strong', 'late', 'fit', 'mild'])
        del values['zero']
        with self.assertRaises(ValueError):
            order(values)

    def test_leave_assignment_out_excludes_all_its_policies(self):
        from v3_travel_lift_holdout import folds, cohort
        labels = np.array(['x', 'y', 'x', 'z', 'z', 'z', 'y', 'x'])
        seen = []
        for train, test in folds(labels):
            self.assertFalse(set(labels[train]) & set(labels[test]))
            self.assertEqual(len(set(labels[test])), 1)
            seen.extend(test)
        self.assertEqual(sorted(seen), list(range(len(labels))))
        self.assertEqual(cohort(.1, True), 'small')
        self.assertEqual(cohort(2., True), 'rise')
        self.assertEqual(cohort(2.0001, False), 'severe')

    def test_circuit_pair_excludes_teacher_and_rejects_early_history_mismatch(self):
        from v3_travel_lift_report import active, compare
        s = dict(spec={'course':'circuit'}, sections={'ToBay':dict(t0=5, t1=9), 'haul':dict(t0=15, t1=19)})
        np.testing.assert_array_equal(active(s, 4), [False, True, False, True])
        with TemporaryDirectory() as t:
            a, b = Path(t)/'a', Path(t)/'b'
            u, x = np.zeros((4, 4)), np.zeros((4, 160))
            for f in (a, b):
                f.mkdir()
                np.savez(f/'k.shadow.npz', action=u, observation=x)
                for ext in ('csv', 'exec.csv', 'drive.csv', 'obs.jsonl'):
                    (f/('k.'+ext)).write_text('tick\n0\n1\n')
            u[2, 0] = .9
            np.savez(b/'k.shadow.npz', action=u, observation=x)
            self.assertTrue(compare(a, b, 'k', s, s)['same'])
            u[3, 2] = .2
            np.savez(b/'k.shadow.npz', action=u, observation=x)
            match = compare(a, b, 'k', s, s)
            self.assertTrue(match['matched_change'])
            self.assertEqual((match['first_action'], match['axes']), (15, '2'))
            (b/'k.drive.csv').write_text('tick\n0\n17\n')
            self.assertFalse(compare(a, b, 'k', s, s)['matched_change'])
            (b/'k.drive.csv').write_text('tick\n0\n1\n')
            x[-1, 65] = .00001
            np.savez(b/'k.shadow.npz', action=u, observation=x)
            self.assertFalse(compare(a, b, 'k', s, s)['matched_change'])


class PolicyTests(unittest.TestCase):
    def test_causal_lift_window_does_not_respond_to_prelift_or_future(self):
        from shantui_yard.v3_lift_actor import causal_design, equilibrium_offset, SHAPE, LIMIT_MM
        x = np.zeros((30, 160), np.float32)
        x[:, [152, 154]] = 1.
        x[8:, 92:94] = .030
        z = causal_design(x)
        np.testing.assert_array_equal(z[:8], 0.)
        np.testing.assert_array_equal(z[:13], causal_design(x[:13]))
        self.assertGreater(z[8, 0, 0], 0.)
        self.assertTrue(np.all((0. <= equilibrium_offset(z, np.ones(SHAPE))) &
                               (equilibrium_offset(z, np.ones(SHAPE)) <= LIMIT_MM)))
        np.testing.assert_array_equal(equilibrium_offset(z, -np.ones(SHAPE)), 0.)
        x[8:, 82] = .032
        np.testing.assert_array_equal(causal_design(x), 0.)
        x[8:, 82] = 0.
        x[8:, 154] = 0.
        np.testing.assert_array_equal(causal_design(x), 0.)

    def test_static_lift_center_never_wraps_to_beginning_of_trajectory(self):
        from v3_travel_lift_fit import center
        y = np.array([-4., 0., -3., 1., 0., 0.])
        np.testing.assert_allclose(center(y, np.array([0, 2, 5]), 1, 3), [1., -.5, 0.])
        with self.assertRaises(ValueError):
            center(y, np.array([-1]))

    def test_optional_build_preserves_default_runtime_and_checks_both_copies(self):
        import shutil
        from v3_travel_run import CODE, YARD, ROS, source
        from v3_travel_runtime import LIFT, MODULE, SHADOW, identity, verify, install, actor_class
        with self.assertRaises(ValueError):
            actor_class('arbitrary')
        with self.assertRaises(ValueError):
            install(YARD.parents[2], LIFT)
        self.assertEqual(identity(None), {'code':source(YARD)})
        self.assertIs(actor_class(None), TravelActor)
        with TemporaryDirectory() as tmp:
            project = Path(tmp)
            folder = project/'Assets/control/ShantuiYard'
            built = folder/'ROS2/.install/shantui_yard/lib/python3.12/site-packages/shantui_yard'
            built.mkdir(parents=True)
            for file in CODE:
                (folder/file).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(YARD/file, folder/file)
                if file.parent == ROS:
                    shutil.copyfile(YARD/file, built/file.name)
            original = source(YARD)
            install(project, LIFT)
            verify(folder, identity(LIFT))
            with self.assertRaises(ValueError):
                verify(folder, identity(None))
            self.assertIn(str(MODULE), identity(LIFT)['code'])
            self.assertEqual(source(YARD), original)
            install(project, None)
            verify(folder, identity(None))
            import v3_travel_backend as deployment
            variant = deployment.identity(deployment.SPREAD)
            self.assertNotEqual(variant['code'], original)
            with self.assertRaisesRegex(RuntimeError, 'probe'):
                with deployment.configured([project], deployment.SPREAD):
                    deployment.verify(folder, variant)
                    with self.assertRaises(ValueError):
                        deployment.verify(folder, identity(None))
                    raise RuntimeError('probe')
            verify(folder, identity(None))
            self.assertEqual(source(YARD), original)
            (built/SHADOW.name).write_bytes(b'unknown')
            with self.assertRaises(ValueError):
                install(project, LIFT)
            with self.assertRaises(ValueError):
                verify(folder, identity(None))

    def test_speed_exploration_has_positive_spread_and_matched_linear_energy(self):
        from v3_travel_spread import multiplier
        from shantui_yard.v3_spread_actor import basis, scale, MINIMUM, CEILING
        x = np.zeros((6, 160))
        x[:, [69, 70, 126]] = [1., .5, 1.]
        v = np.array([0., .09, .75, .24, .003, -.02])
        x[:, 122] = np.array([0., 0., .72, .24, 0., 0.])/2.
        mu = np.zeros((6, 4))
        mu[:, 0] = np.arctanh(.5*v)
        f = scale(x, mu)
        np.testing.assert_allclose(f[[0, 1, 2, -1]], MINIMUM)
        self.assertTrue(MINIMUM < f[4] < f[3] <= CEILING)
        z = basis(x, mu)
        w = (1.-(v*.5)**2)**2
        limit = multiplier(z, w)
        self.assertAlmostEqual(np.average((MINIMUM+(limit-MINIMUM)*z)**2, weights=w), 1.)
        x[:, [69, 122]] *= -1.
        np.testing.assert_allclose(scale(x, -mu), f)
        with self.assertRaises(ValueError):
            multiplier(np.zeros_like(z), w)

    def test_conditional_speed_logp_and_entropy_recompute_current_variance(self):
        import torch
        from shantui_yard.v3_spread_actor import scale
        x = torch.zeros((1, 3, 160), dtype=torch.float64)
        x[..., [69, 70, 126]] = 1.
        mu = torch.zeros((1, 3, 4), dtype=torch.float64)
        mu[0, :, 0] = torch.atanh(torch.tensor([.009, .041, .0], dtype=torch.float64)*.5)
        mu.requires_grad_()
        z = mu.detach()+.00064
        self.model.conditional_speed = True
        self.model.double()
        factor = scale(x, mu, torch)
        std = self.model.log_std.exp().expand_as(mu).clone()
        std[..., 0] = self.model.log_std[0].exp()*factor
        reference = torch.distributions.Normal(mu, std)
        mask = torch.tensor([[True, True, False]])
        lp = self.model.logp(z, mu, x)
        h = self.model.entropy_proxy(x, mu, mask)
        torch.testing.assert_close(lp, reference.log_prob(z).sum(-1))
        torch.testing.assert_close(h, reference.entropy().sum(-1)[mask].mean())
        grad = torch.autograd.grad(h, mu, retain_graph=True)[0]
        self.assertGreater(grad[0, 0, 0].item(), 0.)
        self.assertEqual(grad[0, -1, 0].item(), 0.)
        torch.testing.assert_close(torch.autograd.grad(lp.sum(), mu)[0],
                                   torch.autograd.grad(reference.log_prob(z).sum(), mu)[0])
        with self.assertRaises(ValueError):
            self.model.logp(z, mu)

    def test_speed_sampling_preserves_means_other_draws_and_unbounded_support(self):
        import torch
        from v3_rl import export
        from shantui_yard.v3_spread_actor import TravelActor as Conditional
        self.x[:, 68] = .9
        self.x[:, 69] = 1.
        self.x[:, 70] = .64
        self.x[:, 122] = 0.
        self.x[:, 126] = 1.
        self.model.conditional_speed = True
        with TemporaryDirectory() as tmp:
            model = Path(tmp)/'actor.npz'
            export(self.model, model, 'same')
            a, b = TravelActor(model, 'same', 23), Conditional(model, 'same', 23)
            aa, bb = TravelActor(model, 'same'), Conditional(model, 'same')
            changed, outside = False, False
            for row in self.x:
                u, v = a.step(row), b.step(row)
                np.testing.assert_array_equal(a.mu, b.mu)
                np.testing.assert_array_equal(u[1:], v[1:])
                np.testing.assert_array_equal(aa.step(row), bb.step(row))
                expected = self.model.logp(torch.tensor(b.z), torch.tensor(b.mu), torch.tensor(row))
                self.assertAlmostEqual(float(expected.detach()), b.logp, delta=.0005)
                changed |= bool(u[0] != v[0])
                outside |= bool(2.*v[0] > .09)
            self.assertTrue(changed and outside)

    def test_lift_variant_changes_only_one_neuron_and_zero_kernel_is_exact(self):
        import torch
        from v3_rl import export
        from v3_travel_lift_fit import extend
        from v3_travel_run import digest
        from shantui_yard.v3_rl_actor import TURN
        from shantui_yard.v3_lift_actor import TravelActor as LiftActor, SHAPE, causal_design, equilibrium_offset
        x = self.x
        x[:, 68] = .30
        x[:, 72] = .1995/.45
        x[:, 82:84] = [.07/.45, .112/.15]
        x[:, 124] = .07/.52
        x[:, 92:94] = [.4, .28]
        x[7:15, 92:94] += .03
        x[:, [152, 154]] = 1.
        self.model.equilibrium_mm = torch.nn.Parameter(torch.tensor([199.5, -16.5]))
        self.model.log_turn = torch.nn.Parameter(torch.tensor(TURN).log())
        with TemporaryDirectory() as tmp:
            base, none, variant, nominal = [Path(tmp)/n for n in ('a.npz', 'b.npz', 'c.npz', 'n')]
            nominal.write_bytes(b'example')
            sha = digest(nominal)
            export(self.model, base, sha)
            extend(base, none, nominal, np.zeros(SHAPE))
            extend(base, variant, nominal, np.full(SHAPE, .12))
            a, b, c = TravelActor(base, sha, 17), LiftActor(none, sha, 17), LiftActor(variant, sha, 17)
            expected = equilibrium_offset(causal_design(x), c.kernel)
            changed = []
            for obs, target in zip(x, expected):
                u, v, w = a.step(obs), b.step(obs), c.step(obs)
                np.testing.assert_array_equal(u, v)
                self.assertEqual(a.logp, b.logp)
                np.testing.assert_array_equal(a.hidden, c.hidden)
                np.testing.assert_array_equal(u[[0, 1, 3]], w[[0, 1, 3]])
                self.assertEqual(c.offset_mm, target)
                changed.append(u[2] != w[2])
            self.assertTrue(any(changed) and not any(changed[:7]))
            c.reset()
            self.assertFalse(c.memory.any())
            self.assertEqual(len(c.delay), 0)
            with self.assertRaises(ValueError):
                LiftActor(base, sha)
            with self.assertRaises(ValueError):
                TravelActor(variant, sha)
            with self.assertRaises(ValueError):
                extend(base, Path(tmp)/'bad.npz', nominal, np.full(SHAPE, np.nan))

    def test_critic_comparison_uses_same_price_and_full_returns(self):
        from v3_travel_critic import estimate
        reward = np.array([[-.1, .1], [-.2, .1], [1., .2]])
        dual = np.array([[.8, .4], [.8, .3], [1., .2]])
        a = estimate(dual, reward, 2.)
        b = estimate((dual[:, :1]-2.*dual[:, 1:]), reward, 2.)
        np.testing.assert_allclose(a[0], [[.7, .4], [.8, .3], [1., .2]])
        np.testing.assert_allclose(a[1], [-.1, .2, .6])
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, atol=1.e-12)

    def test_critic_rmse_weights_each_trial_once(self):
        from v3_travel_critic import aggregate
        rows = [dict(phase='all', n=n, bias=x, mse=x*x, first_error=x, mse_x=None, mse_y=None)
                for n, x in ((10, -.5), (150, .5))]
        out = aggregate(rows)['all']
        self.assertEqual(out['decisions'], 160)
        self.assertEqual(out['mean_error'], 0.)
        self.assertEqual(out['rmse'], .5)
        self.assertNotIn('rmse_x', out)

    def test_guard_gradient_avoids_reversal_and_overrun_without_variance_gradient(self):
        import torch
        from v3_rl import guard_cost
        mu = torch.zeros(1, 6, 4, dtype=torch.float64)
        mu[0, :, 0] = torch.atanh(torch.tensor([.49, -.49, 0., 0., .49, -.49])*.5)
        mu.requires_grad_()
        sigma = torch.tensor([.003, .012, .035, .032], dtype=torch.float64).log().requires_grad_()
        mask = torch.tensor([[1, 1, 1, 1, 0, 1]], dtype=torch.bool)
        info = torch.tensor([[[1, .4, 1], [-1, .4, 1], [1, 0, 1], [-1, 0, 1],
                              [1, .4, 1], [0, 0, 0]]], dtype=torch.float64)
        cost = guard_cost(dict(active=mask, guard_inputs=info), mu, sigma)
        self.assertTrue(0. < float(cost.detach()) < 1.)
        cost.backward()
        sign = torch.sign(mu.grad[0, :, 0])
        torch.testing.assert_close(sign, sign.new_tensor([1., -1., -1., 1., 0., 0.]))
        self.assertFalse(mu.grad[..., 1:].any())
        self.assertIsNone(sigma.grad)

    def test_guard_cost_does_not_train_on_direction_lock_or_future_receipts(self):
        from v3_rl import guard_inputs
        rows = [dict(travel=dict(lock=k < 14), path_pre=dict(forward=k < 25, speed_limit=.75))
                for k in range(45)]
        rec = SimpleNamespace(rows=rows, ticks=np.arange(5, 43), sent=np.zeros((45, 4)),
                              indices=np.r_[np.zeros(20, int), np.ones(18, int)])
        rec.sent[19, 0], rec.sent[39, 0] = .60, -.5
        info = guard_inputs(rec, 9)
        np.testing.assert_array_equal(info[:, 0], [0, 0, 0, 1, 1, 0, 0, -1, -1])
        np.testing.assert_allclose(info[4], [1., .6, .75])
        np.testing.assert_allclose(info[8], [-1., .5, .75])
        rec.sent[40:, 0] = 1.
        rows[14]['travel']['lock'] = True
        edited = guard_inputs(rec, 9)
        self.assertFalse(edited[3].any())
        np.testing.assert_array_equal(edited[4:], info[4:])

    def test_scalarized_critic_keeps_the_same_trunk_and_shuffle_sequence(self):
        import torch
        from v3_rl import value_model, value_rewards
        heads, shuffled = [], []
        for label in ('adaptive', 'single', 'fixed'):
            torch.manual_seed(1902)
            heads.append(value_model(label))
            shuffled.append(torch.randperm(16))
        self.assertTrue(all(torch.equal(shuffled[0], x) for x in shuffled[1:]))
        for key, value in heads[0].state_dict().items():
            self.assertTrue(torch.equal(value, heads[2].state_dict()[key]))
            expected = value[:1] if key.startswith('out.2.') else value
            self.assertTrue(torch.equal(expected, heads[1].state_dict()[key]))
        reward = torch.randn(4, 8, 2)
        combined = value_rewards(reward, 2.5, 'single')
        self.assertEqual(tuple(combined.shape), (4, 8, 1))
        self.assertTrue(torch.allclose(combined[..., 0], reward[..., 0]-2.5*reward[..., 1]))
        for label in ('adaptive', 'fixed'):
            self.assertTrue(torch.equal(value_rewards(reward, 2.5, label), reward))
        with self.assertRaises(ValueError):
            value_model('unsupported')

    def setUp(self):
        import torch
        from v3_rl import TravelPolicy
        torch.set_num_threads(1)
        torch.manual_seed(172)
        self.model = TravelPolicy()
        x = np.random.default_rng(1).uniform(-1., 1., (32, 160)).astype(np.float32)
        x[:, 68:71] = np.array([.08, 1., .8])
        x[:, 75] = x[:, 126] = 1.
        x[:, 122:126] = [.23, -.38, .15, .65]
        x[:, 72:74] = [.005, .012]
        self.x = x

    def test_residual_column_ablation_matches_zeroed_inputs_at_all_ticks(self):
        from v3_rl import export
        from v3_travel_stress import variant
        with TemporaryDirectory() as tmp:
            original, masked = [Path(tmp)/name for name in ('actor.npz', 'masked.npz')]
            export(self.model, original, 'test')
            with np.load(original, allow_pickle=False) as archive:
                np.savez_compressed(masked, **variant(archive, 'noResidual'))
            a, b = [TravelActor(p, 'test', 714) for p in (original, masked)]
            for x in self.x:
                y = x.copy()
                y[138:150] = 0.
                np.testing.assert_allclose(a.step(y), b.step(x), atol=2.e-7)
                np.testing.assert_allclose(a.hidden, b.hidden, atol=2.e-7)

    def test_gaussian_before_guard_and_numpy_parity(self):
        import torch
        from v3_rl import export
        with TemporaryDirectory() as folder, torch.no_grad():
            path = Path(folder)/'actor.npz'
            export(self.model, path, 'a')
            with self.assertRaises(ValueError):
                TravelActor(path, 'wrong')
            actor = TravelActor(path, 'a', 93)
            sampled = []
            for o in self.x:
                action = actor.step(o)
                np.testing.assert_array_equal(action, np.tanh(actor.z))
                sampled.append((actor.z, actor.logp))
            x = torch.from_numpy(self.x[None])
            mu, _ = self.model(x)
            z = torch.from_numpy(np.stack([a[0] for a in sampled])[None])
            logp = self.model.logp(z, mu).numpy()[0]
            np.testing.assert_allclose(logp, [a[1] for a in sampled], atol=.001)
            self.assertGreater(abs(z-mu).max().item(), .001)
            actor = TravelActor(path, 'a')
            np.testing.assert_allclose(mu.tanh().numpy()[0], [actor.step(o) for o in self.x], atol=2.e-6)

    def test_gae_no_bootstrap_or_padded_reward(self):
        import torch
        from v3_rl import gae
        active = torch.tensor([[False, True, True, False], [True, True, True, True]])
        r = torch.tensor([[[2., 9.], [0., .1], [1., .2], [99., 99.]], [[0., .2]]*4])
        values = torch.ones_like(r)*.4
        out = gae(r, values, active, 1.)
        torch.testing.assert_close(out[0, 1], torch.tensor([.6, -.1]))
        torch.testing.assert_close(out[1, 0], torch.tensor([-.4, .4]))
        torch.testing.assert_close(out[~active], torch.zeros_like(out[~active]))

    def test_hidden_not_reset_at_reversal_and_all_layers_trainable(self):
        import torch
        self.x[16:, 69] = -1.
        x = torch.from_numpy(self.x[None])
        mu, _ = self.model(x)
        y, h = self.model(x[:, :16])
        z, _ = self.model(x[:, 16:], h)
        torch.testing.assert_close(torch.cat((y, z), 1), mu)
        self.assertGreater((self.model(x[:, 16:])[0]-z).abs().max().item(), .00001)
        self.model.logp(mu.detach()+.01, mu).mean().backward()
        for n, p in self.model.named_parameters():
            self.assertGreater(float(p.grad.abs().max()), 0., n)

    def test_zero_tracking_error_does_not_wind_up(self):
        x = np.zeros(160, np.float32)
        x[69:71] = [-1., .5]
        x[82:84] = [.07/.45, .095/.15]
        x[122:127] = [0., 0., .07/.52, .095/.15, 1.]
        for score in (0., 100., -100.):
            np.testing.assert_allclose(latent(x, np.full(4, score), np.log(INITIAL)), np.zeros(4))

    def test_equilibrium_model_must_have_its_learned_parameter(self):
        import torch
        from v3_rl import export, load_policy
        with TemporaryDirectory() as folder:
            path = Path(folder)/'actor.npz'
            self.model.equilibrium_mm = torch.nn.Parameter(torch.tensor([199.5, -16.5]))
            export(self.model, path, 'same')
            new = load_policy(path, 'same')
            self.assertEqual(tuple(new.equilibrium_mm.shape), (2,))
            self.x[:, 68] = .52
            self.x[:, 72:74] = [.20/.45, -.017/.25]
            self.x[:, 82:84] = [.07/.45, .112/.15]
            self.x[:, 124:126] = [.07/.52, .112/.15]
            y, _ = new(torch.tensor(self.x[None]))
            y.sum().backward()
            self.assertGreater(float(new.equilibrium_mm.grad.abs().min()), 0.)
            runtime = TravelActor(path, 'same')
            np.testing.assert_allclose(y[0].detach().tanh().numpy(), [runtime.step(x) for x in self.x],
                                       atol=8.e-6)
            with np.load(path, allow_pickle=False) as archive:
                np.savez(Path(folder)/'incomplete.npz',
                         **{k: archive[k] for k in archive.files if k != 'equilibrium_mm'})
            with self.assertRaises(ValueError):
                TravelActor(Path(folder)/'incomplete.npz', 'same')

    def test_gaussian_shape_and_clamped_step_are_distinct(self):
        import torch
        from v3_rl import validate_collection
        x = torch.from_numpy(self.x[None])
        mu = self.model(x)[0].detach()
        trial0 = dict(observation=x, mu=mu, z=mu, active=torch.ones_like(mu[..., 0], dtype=torch.bool),
                      old=self.model.logp(mu, mu).detach())
        validate_collection(self.model, trial0)
        with self.assertRaises(ValueError):
            validate_collection(self.model, dict(trial0, z=mu.tanh()))
        self.assertEqual(tuple(mu.shape), (1, 32, 4))
        np.testing.assert_allclose(self.model.log_std.detach().exp().numpy(), STD, rtol=1.e-6)

    def test_steering_features_are_part_of_the_exported_policy(self):
        import torch
        from v3_rl import TURN, export, load_policy
        from v3_travel_sensitivity import zero_modulation
        from v3_trace import fingerprint
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            nominal = root/'example'
            nominal.write_bytes(b'test')
            sha = fingerprint(nominal)
            path = root/'reserve.npz'
            self.model.equilibrium_mm = torch.nn.Parameter(torch.tensor([199.5, -16.5]))
            self.model.log_turn = torch.nn.Parameter(torch.tensor(TURN).log())
            self.x[:, 4] = .82
            self.x[:, 12] = .84
            self.x[:, 15] = 1.
            self.x[:, 64:68] = [.01, .01, 1., .03]
            self.x[:, 78] = .82
            export(self.model, path, sha)
            y = load_policy(path, sha)
            result = y(torch.tensor(self.x[None]))[0].tanh()
            result.sum().backward()
            self.assertTrue((y.log_turn.grad.abs() > 0).all())
            deployed = TravelActor(path, sha)
            actual = [deployed.step(o) for o in self.x]
            np.testing.assert_allclose(result.detach().numpy()[0], actual, atol=2.e-6)
            zero_modulation(path, nominal, root/'neutral')
            neutral = TravelActor(root/'neutral/actor.npz', sha)
            np.testing.assert_array_equal(neutral.scores(self.x[0]), np.zeros(4))
            np.testing.assert_array_equal(neutral.log_turn, deployed.log_turn)


if __name__ == '__main__':
    unittest.main()
