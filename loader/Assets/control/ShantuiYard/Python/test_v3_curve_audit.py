"""V3 loaded-curve audit tests. Use small synthetic clocks, never start Unity."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

import v3_curve_audit as audit


def episode():
    rows = [dict(obs=dict(lift=.070, curl=.112, speed=.8), sensor_ticks={}, stage_pre='ExitBay',
                 cycle_pre=1, path_pre={}, supervisor={}, cmd={}, travel={'arrived': i in (9, 19)})
            for i in range(21)]
    physics = np.zeros((21, len(audit.STATE)))
    physics[:, 2:4] = .07, .112
    sent = np.zeros((20, 4))
    sent[:, 2:] = .07, .112
    x = np.zeros((5, 160), np.float32)
    x[:, 68] = [0., 0., 5./30., .15, .14]
    return SimpleNamespace(rows=rows, physics=physics, electric=np.zeros((20, 9)), sent=sent,
                           shadow=dict(action=np.zeros((5, 4)), observation=x),
                           truth=[dict(tick=t, x=t*.01, y=0., yaw=0.) for t in range(0, 21, 5)],
                           ticks=np.arange(5, 20), indices=np.repeat([0, 1, 1], 5))


def ledger():
    legs = [dict(tick=k, passed=True, truth_stable=True) for k in (9, 19)]
    return dict(legs=legs, spatial_rmse=[.01], carry_peak_mm=[0., 0.],
                drive=dict(with_motor_outside=0))


def matrix():
    return [dict(name=name, arm=arm, posture_pass=True, haul_pass=True,
                 strict=True, physical=True, withdrawal_pass=True, reached=True,
                 outside=0, haul_steps=700, lift_mm=1., both_steps=0)
            for arm in ['parent', *audit.ORDER] for name in audit.HISTORY]


class PairTests(unittest.TestCase):
    def setUp(self):
        self.a = episode()
        self.b = deepcopy(self.a)
        self.b.shadow['action'][2, 0] = .6
        self.b.sent[10, 0] = .01
        self.b.electric[10, 0] = .01
        self.b.rows[10]['cmd'] = dict(speed=.01)
        self.b.physics[11, 0] = .01
        self.b.shadow['observation'][3, 68] = .12

    def test_matching_includes_sensing_but_not_receipt_of_divergence_tick(self):
        r = audit.compare(self.a, self.b)
        self.assertTrue(r['matched_speed'])
        self.assertEqual((r['first_action'], r['first_drive'], r['first_receipt']), (10, 10, 10))
        self.assertEqual((r['first_physics'], r['first_input_160']), (11, 15))
        self.assertIsNone(r['first_sensing'])
        self.assertTrue(audit.compare(self.a, self.a)['identical'])

    def test_intra_decision_difference_prevents_pairing(self):
        self.b.rows[8]['obs']['curl'] += .0001
        self.assertFalse(audit.compare(self.a, self.b)['matched_speed'])
        self.assertEqual(audit.compare(self.a, self.b)['first_sensing'], 8)

    def test_physics_at_receipt_must_match(self):
        self.b.physics[10, 9] = 1.
        self.assertFalse(audit.compare(self.a, self.b)['matched_speed'])

    def test_truth_pose_must_match_but_next_stage_is_not_a_measurement(self):
        self.b.truth[2]['stage'] = 'EnterDock'
        self.assertTrue(audit.compare(self.a, self.b)['matched_speed'])
        self.b.truth[2]['yaw'] = .00001
        result = audit.compare(self.a, self.b)
        self.assertFalse(result['matched_speed'])
        self.assertEqual(result['first_rear_pose'], 10)

    def test_lagging_receipt_uses_the_later_matching_boundary(self):
        self.b.sent[10, 0] = self.b.electric[10, 0] = 0.
        self.b.sent[11, 0] = .01
        self.assertFalse(audit.compare(self.a, self.b)['matched_speed'])

    def test_changed_other_axis_cannot_count(self):
        self.b.shadow['action'][2, 3] = .02
        self.assertFalse(audit.compare(self.a, self.b)['matched_speed'])
        self.b.shadow['action'][2, 3] = 0.
        self.b.sent[10, 1] = .00002
        self.assertFalse(audit.compare(self.a, self.b)['matched_speed'])

    def test_missing_suffix_is_not_identical(self):
        c = deepcopy(self.a)
        c.ticks = c.ticks[:-1]
        r = audit.compare(self.a, c)
        self.assertEqual(r['first_ownership'], 19)
        self.assertFalse(r['identical'])
        self.assertFalse(r['matched_speed'])

    def test_reject_drive_change_before_speed_receipt(self):
        self.b.electric[6, 0] = .005
        self.assertFalse(audit.compare(self.a, self.b)['matched_speed'])

    def test_drive_clock_and_terminal_lengths(self):
        with TemporaryDirectory() as tmp:
            d = Path(tmp)
            e = episode()
            e.physical_speed = np.zeros((21, 2))

            def table(filename, columns, ids):
                with (d/filename).open('w') as stream:
                    stream.write(','.join(columns)+'\n')
                    for k in ids:
                        stream.write(str(k)+',0'*(len(columns)-1)+'\n')

            table('a.exec.csv', ('tick', *audit.STATE), range(21))
            table('a.drive.csv', audit.drive.FIELDS, range(20))
            audit.raw_streams(d, 'a', e)
            for ticks in [range(21), [*range(19), 18], range(19)]:
                table('a.drive.csv', audit.drive.FIELDS, ticks)
                with self.assertRaises(ValueError):
                    audit.raw_streams(d, 'a', e)

    def test_paired_lead_requires_matched_state_and_receipt(self):
        self.a.spec = self.b.spec = {'course': 'haul'}
        old = dict(arm='parent', name='a', first_exceeded=17, lift_mm=3.2,
                   strict=False, reached=True, haul_steps=19)
        new = dict(arm='mix', name='a', lift_mm=1.7, strict=True, reached=True, haul_steps=21)
        row = audit.paired(self.a, self.b, old, new)
        self.assertEqual(row['lead_to_parent_excess_steps'], 7)
        self.assertAlmostEqual(row['delta_lift_mm'], -1.5)
        self.assertAlmostEqual(row['delta_haul_seconds'], .02)
        self.assertIsNone(row['delta_received_kg'])
        self.b.physics[9, 2] = .069
        self.assertIsNone(audit.paired(self.a, self.b, old, new)['lead_to_parent_excess_steps'])
        self.b.spec = {'course': 'circuit'}
        with self.assertRaises(ValueError):
            audit.paired(self.a, self.b, old, new)


class PhysicalTests(unittest.TestCase):
    def test_five_metre_boundary_and_previous_target(self):
        e, r, out = episode(), ledger(), {}
        # 10..14 are all covered by the observation at 10, exactly five m.
        e.rows[14]['obs']['lift'] = e.physics[14, 2] = .067
        e.rows[15]['obs']['lift'] = e.physics[15, 2] = .060
        e.sent[13, 2], e.sent[14, 2] = .071, .065
        e.physics[11:15, 6:8] = audit.LIFT_FORCE
        e.physics[12, 7] = 0.
        r['carry_peak_mm'][0] = 3.
        events = audit.transfer(e, r, out)
        self.assertFalse(out['posture_pass'])
        self.assertEqual([t['steps'] for t in events], [1, 2])
        self.assertTrue(events[1]['contains_peak'])
        self.assertEqual((out['peak_tick'], out['both_steps'], out['first_exceeded']), (14, 3, 14))
        self.assertAlmostEqual(out['target_at_peak_mm'], 1.)
        self.assertAlmostEqual(out['tracking_at_peak_mm'], -4.)
        self.assertAlmostEqual(out['max_event_drop_mm'], 3.)
        self.assertAlmostEqual(out['best_fixed_shift_error_mm'], 1.5)

    def test_incomplete_carry_fails_even_if_small(self):
        e, out = episode(), {}
        e.shadow['observation'][3, 68] = .30
        audit.transfer(e, ledger(), out)
        self.assertFalse(out['posture_pass'])

    def test_false_stop_does_not_negate_posture(self):
        e, r, out = episode(), ledger(), {}
        r['legs'][1]['truth_stable'] = False
        audit.transfer(e, r, out)
        self.assertTrue(out['posture_pass'])
        self.assertFalse(out['haul_pass'])

    def test_curl_failure_counts_even_if_lift_held(self):
        e, r, out = episode(), ledger(), {}
        e.physics[12, 3] = e.rows[12]['obs']['curl'] = .1141
        r['carry_peak_mm'][1] = 2.1
        audit.transfer(e, r, out)
        self.assertFalse(out['posture_pass'])
        self.assertEqual(out['first_exceeded'], 12)

    def test_reject_disagreement_with_original_ledger(self):
        e, r = episode(), ledger()
        r['carry_peak_mm'] = [3., .1]
        with self.assertRaises(ValueError):
            audit.transfer(e, r, {})

    def test_no_unlogged_reentry_or_force_outside_ceiling(self):
        e = episode()
        e.shadow['observation'][2:4, 68] = [0., .3]
        with self.assertRaises(ValueError):
            audit.transfer(e, ledger(), {})
        e = episode()
        e.physics[8, 6] = audit.LIFT_FORCE+5.
        with self.assertRaises(ValueError):
            audit.transfer(e, ledger(), {})

    def test_retreat_success_requires_verify_not_just_dump(self):
        rows = [dict(stage_pre=s, cmd={'delivered': 0}, supervisor={'dock_y': -8.},
                     obs=dict(y=-8., yaw=.01, gamma=.01))
                for s in ('Tip', 'RollBack', 'BackClear', 'LowerClear', 'Verify')]
        self.assertFalse(audit.withdrawal(rows[:-1])['withdrawal_pass'])
        self.assertTrue(audit.withdrawal(rows)['withdrawal_pass'])
        with self.assertRaises(ValueError):
            audit.withdrawal(rows[1:])
        rows[3]['obs']['yaw'] = .090033
        self.assertFalse(audit.withdrawal(rows[:-1])['withdrawal_pass'])
        with self.assertRaises(ValueError):
            audit.withdrawal(rows)


class RankingTests(unittest.TestCase):
    def test_no_replacement_or_cherry_picking(self):
        rows = matrix()
        with self.assertRaises(ValueError):
            audit.selection(rows[:-1])
        rows[-1]['name'] = 'new'
        with self.assertRaises(ValueError):
            audit.selection(rows)

    def test_control_is_never_a_treatment(self):
        rows = matrix()
        self.assertEqual(audit.selection(rows)['winner'], 'early')
        for r in rows:
            if r['arm'] != 'parent':
                r['strict'] = False
        self.assertFalse(audit.selection(rows)['qualified'])

    def test_precedence_and_time_ties(self):
        rows = matrix()
        by_arm = {r['arm']: r for r in rows}
        by_arm['early']['posture_pass'] = False
        by_arm['half']['haul_pass'] = False
        by_arm['slow']['strict'] = False
        by_arm['mix']['outside'] = 2
        by_arm['late']['outside'] = 9
        self.assertEqual(audit.selection(rows)['candidates'], ['mix', 'late', 'slow', 'half', 'early'])
        by_arm['mix']['outside'] = 9
        by_arm['mix']['haul_steps'] = 690
        self.assertEqual(audit.selection(rows)['winner'], 'mix')
        by_arm['mix']['reached'] = False
        self.assertEqual(audit.selection(rows)['winner'], 'late')

    def test_model_comparison_rejects_unassigned_changes(self):
        with TemporaryDirectory() as tmp:
            ref, out = Path(tmp)/'ref.npz', Path(tmp)/'variant.npz'
            np.savez(ref, format='base', weight=[1.])
            for weight in (1., 2.):
                np.savez(out, format=audit.CURVE, weight=[weight],
                         slowdown=np.array(audit.ARMS['late'], dtype=np.float32))
                if weight == 1.:
                    audit.validate_model(ref, out, 'late')
                else:
                    with self.assertRaises(ValueError):
                        audit.validate_model(ref, out, 'late')


if __name__ == '__main__':
    unittest.main()
