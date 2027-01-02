"""Synthetic negative controls for the V3 material audit. No Unity or ROS required."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from v3_cycle_material import PROFILES, contact, paired_prefix, verify


FIELDS = 'station,x,z,height_m,density,friction_deg,cohesion_pa'
GRID = ('tick,source,zone,' + FIELDS +
        ',young_pa,compression_index,particle_cohesion_pa,particle_friction,compaction,occupancy')
FORCE = ('tick,force_x,force_y,force_z,contact_n,separation_n,deformation_n,inner_kg,total_kg,'
         'penetration_valid,penetration_n')
DRIVE = ('tick,cycle,stage,accepted,speed_cmd,rate_cmd,lift_cmd,curl_cmd,speed,wheel_speed,'
         'lift,curl,lip_z')


def write(prefix, ext, keys, rows):
    with Path(f'{prefix}.{ext}').open('w', newline='', encoding='utf-8') as f:
        out = csv.writer(f)
        out.writerow(keys.split(','))
        out.writerows(rows)


def setup_grid(prefix, site='S01', medium='dirt', arrived=True, scale=1.):
    rows, direct = [], []
    for tick in ([0, 3] if arrived else [0]):
        for station, center in (('S01', -12.3), ('S02', 0.)):
            ordinary = 'rock' if station == 'S01' else 'sand'
            backup = 'sand' if station == 'S01' else 'rock'
            code = medium if station == site else (ordinary if ordinary != medium else backup)
            props = PROFILES[code]
            for dx in (-.9, 0., .9):
                for z in (2.6, 3.2, 5.5):
                    base = [station, center+dx, z, .66*(z-2.2)*scale, *props[:3]]
                    rows.append([tick, site, 'heap', *base, *props[3:], 1., .25])
                    if tick == 0:
                        direct.append(base)
            rows.append([tick, site, 'lane', station, center, 0, 0, *PROFILES['sand'], '', ''])
    write(prefix, 'fixture.csv', FIELDS, direct)
    write(prefix, 'medium.csv', GRID, rows)
    return rows


def setup_run(prefix, *, onset=12, seed=121, actions=False):
    n = 126
    setup_grid(prefix)
    write(prefix, 'csv', 'tick,source,receiver,sensor_seed,start_x,start_y,start_yaw',
          [[0, 'S01', 'H04', seed, -10, -12.8, 0]])
    forces, drive = [], []
    for tick in range(n):
        cut = tick >= onset
        forces.append([tick, 0, 0, 0, 0, 0, 0, 0, 0, int(cut), 2. if cut else 0.])
        stage = 'Scan' if tick == 2 else 'Approach' if tick > 2 else 'Lower'
        drive.append([tick, 1, stage, int(tick < n-1),
                      *([.4, 0., -.048, -.035] if tick < n-1 else ['']*4),
                      .39, .4, -.048, -.035, tick*.0039])
    write(prefix, 'exec.csv', DRIVE, drive)
    write(prefix, 'contact.csv', FORCE, forces)
    obs = dict(tick=np.arange(0, n, 5), observation=np.zeros((26, 160)), nominal_sha256='a'*64)
    if actions:
        obs.update(actor_sha256='b'*64, action=np.zeros((26, 4)), sample=-1)
    np.savez(f'{prefix}.shadow.npz', **obs)
    return drive, forces, obs


class TestCycleMaterial(unittest.TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.a, self.b = (Path(root.name)/n for n in ('a', 'b'))

    def test_assignments(self):
        for site in ('S01', 'S02'):
            for code in ('sand', 'rock', 'dirt', 'lime', 'wet'):
                with self.subTest(site=site, medium=code):
                    setup_grid(self.a, site, code, scale=1.1)
                    result = verify(self.a, site, code, 1.1)
                    self.assertNotEqual(code, result['other_medium'])
                    self.assertEqual(result['approach_tick'], 3)
                    self.assertEqual(result['density'], 1400 if code == 'lime' else 1474)
                    self.assertFalse(result['checked_execution'])
                    json.dumps(result, allow_nan=False)

    def test_assignment_mismatch(self):
        setup_grid(self.a)
        for name, code, h in [('S02', 'dirt', 1.), ('S01', 'sand', 1.), ('S01', 'wet', 1.),
                              ('S01', 'dirt', .90), ('S01', 'dirt', 1.001),
                              ('OTHER', 'dirt', 1.), ('S02', 'other', 1.)]:
            with self.assertRaises(ValueError):
                verify(self.a, name, code, h)

    def test_voxel_tampering(self):
        for row, column, value in [(12, 'x', -7), (33, 'density', 1450), (9, 'height_m', .22),
                                   (26, 'friction_deg', 39.), (27, 'cohesion_pa', 0.),
                                   (30, 'particle_cohesion_pa', 5.), (37, 'compression_index', .4),
                                   (38, 'young_pa', 0.), (29, 'zone', 'heap'), (0, 'compaction', .7),
                                   (25, 'occupancy', 'nan'), (27, 'tick', 10)]:
            with self.subTest(row=row, column=column):
                rows = setup_grid(self.a)
                rows[row][GRID.split(',').index(column)] = value
                write(self.a, 'medium.csv', GRID, rows)
                with self.assertRaises(ValueError):
                    verify(self.a, 'S01', 'dirt', 1.)

    def test_missing_duplicate_and_early_stop(self):
        rows = setup_grid(self.a)
        for broken in (rows[:-1], rows[:21]+[rows[20]]+rows[22:], rows+[rows[0]]):
            write(self.a, 'medium.csv', GRID, broken)
            with self.assertRaises(ValueError):
                verify(self.a, 'S01', 'dirt', 1.)
        drive, _, _ = setup_run(self.a)
        setup_grid(self.a, arrived=False)
        with self.assertRaisesRegex(ValueError, 'settled'):
            verify(self.a, 'S01', 'dirt', 1.)
        write(self.a, 'exec.csv', DRIVE, drive[:2])
        result = verify(self.a, 'S01', 'dirt', 1.)
        self.assertIsNone(result['approach_tick'])
        self.assertIsNone(result['max_change_to_approach'])

    def test_native_onset_and_corruption(self):
        _, rows, _ = setup_run(self.a)
        rows[9][1:5] = [3., 4., 0., 5.]
        write(self.a, 'contact.csv', FORCE, rows)
        result = contact(self.a)
        self.assertEqual((result['native_1n'], result['penetration_1n']), (9, 12))
        for index, value in [(0, 13), (1, 5.), (8, -1.), (9, 0), (10, 'inf')]:
            with self.subTest(column=index):
                _, rows, _ = setup_run(self.a)
                rows[12][index] = value
                write(self.a, 'contact.csv', FORCE, rows)
                with self.assertRaises(ValueError):
                    contact(self.a)

    def test_prefix_timing(self):
        setup_run(self.a)
        drive, _, _ = setup_run(self.b, onset=14)
        drive[39][4] += 1e-8
        drive[40][4] += 1e-5
        write(self.b, 'exec.csv', DRIVE, drive)
        result = paired_prefix(self.a, self.b)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['prefix_decisions'], 3)
        self.assertTrue(result['identical_inputs'])
        self.assertIsNone(result['identical_actions'])
        self.assertEqual(result['first_receipt_difference'], 39)
        self.assertEqual(result['first_receipt_over_tolerance'], 40)
        self.assertEqual(result['fixed_post_onset_s'], .25)
        self.assertTrue(result['response_ms']['250']['exact_commands'])
        self.assertFalse(result['response_ms']['500']['exact_commands'])
        self.assertAlmostEqual(result['response_ms']['250']['b']['lip_z_change_m'], .0039*25)
        self.assertIsNone(result['native_ms']['0']['a']['goal_m'])
        self.assertIsNone(result['native_ms']['0']['b']['proposal_si'])

    def test_cut_and_native_clocks_are_distinct(self):
        for prefix, goal in [(self.a, 1.1), (self.b, 1.2)]:
            drive, _, obs = setup_run(prefix, actions=True)
            drive[17][2] = 'Cut'
            write(prefix, 'exec.csv', DRIVE, drive)
            obs['observation'][4:15, 120] = 1.
            obs['observation'][8, 97:99] = [.12, .08]
            obs['goals'] = np.tile([1.24, goal], (26, 1))
            obs['action'][8] = [.2, -.1, .5, -.5]
            np.savez(f'{prefix}.shadow.npz', **obs)
        result = paired_prefix(self.a, self.b)
        json.dumps(result, allow_nan=False)
        self.assertEqual(result['native_onsets'], [12, 12])
        self.assertEqual(result['cut_ticks'], [17, 17])
        self.assertEqual(result['first_active_ticks'], [20, 20])
        sample = result['cut_ms']
        self.assertIsNone(sample['-500']['a'])
        self.assertFalse(sample['0']['a']['goal_valid'])
        self.assertIsNone(sample['0']['a']['prediction_m'])
        self.assertIsNone(sample['0']['b']['goal_m'])
        self.assertIsNone(sample['0']['goal_b_minus_a_m'])
        self.assertIsNone(sample['1000']['a']['goal_m'])
        self.assertAlmostEqual(sample['250']['goal_b_minus_a_m'], .1)
        row = sample['250']['a']
        self.assertEqual((row['tick'], row['decision_tick']), (42, 40))
        self.assertAlmostEqual(row['observed_lip_now_m'], .1)
        self.assertAlmostEqual(row['observed_lip_peak_m'], .15)
        np.testing.assert_allclose(row['proposal_si'], [.4, -.03, .0021, -.002875])

    def test_invalid_goal_or_contact_bit(self):
        setup_run(self.a, actions=True)
        _, _, obs = setup_run(self.b, actions=True)
        obs['goals'] = np.zeros((26, 2))
        obs['goals'][10, 1] = 1.4
        np.savez(f'{self.b}.shadow.npz', **obs)
        with self.assertRaisesRegex(ValueError, 'goal grid'):
            paired_prefix(self.a, self.b)
        obs['goals'][10, 1] = 1.
        obs['observation'][10, 120] = .5
        np.savez(f'{self.b}.shadow.npz', **obs)
        with self.assertRaisesRegex(ValueError, 'observation grid'):
            paired_prefix(self.a, self.b)

    def test_disagreement_reported_without_inference_of_cause(self):
        setup_run(self.a, actions=True)
        drive, _, obs = setup_run(self.b, seed=122, actions=True)
        rows = setup_grid(self.b)
        rows[21][6] += .03
        write(self.b, 'medium.csv', GRID, rows)
        self.assertAlmostEqual(verify(self.b, 'S01', 'dirt', 1.)['max_change_to_approach']['height_m'], .03)
        obs['observation'][1, 87] = .05
        obs['action'][1, 0] = .2
        np.savez(f'{self.b}.shadow.npz', **obs)
        drive[6][5] = .025
        write(self.b, 'exec.csv', DRIVE, drive)
        result = paired_prefix(self.a, self.b)
        self.assertAlmostEqual(result['approach_height_gap_m'], .03)
        self.assertFalse(result['same_station_seed_start'])
        self.assertFalse(result['identical_inputs'])
        self.assertEqual(result['first_input_difference'], 5)
        self.assertEqual(result['first_input_columns'], [87])
        self.assertFalse(result['identical_actions'])
        self.assertFalse(result['identical_receipts'])
        self.assertEqual(result['fixed_post_onset_s'], 0)

    def test_unreached_contact_and_truncation(self):
        setup_run(self.a)
        drive, _, _ = setup_run(self.b, onset=150)
        result = paired_prefix(self.a, self.b)
        self.assertIsNone(result['fixed_post_onset_s'])
        self.assertIsNone(result['identical_inputs'])
        self.assertFalse(result['response_ms'])
        write(self.b, 'exec.csv', DRIVE, drive[:-1])
        with self.assertRaises(ValueError):
            paired_prefix(self.a, self.b)

    def test_missing_policy_frame(self):
        setup_run(self.a)
        _, _, obs = setup_run(self.b)
        obs['tick'][1] = 6
        np.savez(f'{self.b}.shadow.npz', **obs)
        with self.assertRaisesRegex(ValueError, 'observation grid'):
            paired_prefix(self.a, self.b)

    def test_missing_actor_identity(self):
        setup_run(self.a, actions=True)
        _, _, obs = setup_run(self.b, actions=True)
        obs.pop('actor_sha256')
        np.savez(f'{self.b}.shadow.npz', **obs)
        with self.assertRaisesRegex(ValueError, 'identity'):
            paired_prefix(self.a, self.b)


if __name__ == '__main__':
    unittest.main()
