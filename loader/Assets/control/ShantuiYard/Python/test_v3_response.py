"""Known-response straight probes, including stalls and unmatched poses."""
import csv
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from v3_response import analyze, main, slip


def trace(material='sand', dz=.01, extra_n=0., pair=None):
    samples = []
    for tick in range(14):
        # Six empty samples, three at each of two tool poses. The probe holds
        # the second pose. Both repeats have the same command, not speed.
        d = (tick - 6) * dz
        load = 0 if tick < 6 else extra_n + 1000 * d
        offset = 2000 if tick < 3 else 0
        row = dict(tick=tick, material=material, density=1500 if material=='sand' else 1750,
                   friction_deg=32, cohesion_pa=0, speed=dz * 100, wheel_speed=1.,
                   lift=.02 if tick < 3 else .04, curl=.01,
                   left_n=30000 + offset + .5 * load, right_n=20000 + offset + .5 * load,
                   curl_n=-10000 - offset - 2 * load, lip_x=0, lip_y=.15, lip_z=3 + d,
                   reach=1., lift_cmd=.04, curl_cmd=.01, speed_cmd=1, rate_cmd=0,
                   unused='OK')
        if pair is not None:
            row['pair_id'] = pair
        samples.append(row)
    return samples


class ResponseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)

    def write(self, name, rows):
        path = self.folder / name
        with path.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        return path

    def run_trials(self, *trials, **opts):
        paths = [self.write(f'run{i}.csv', rows) for i, rows in enumerate(trials)]
        return analyze(paths, tare_end=5, stations=5, **opts)

    def test_equal_distance_not_equal_time_and_signed_tare(self):
        result, profiles = self.run_trials(trace(), trace('gravel', .005, 500), stop_tick=12)
        self.assertEqual(result['probe_ticks'], [6, 12])
        self.assertAlmostEqual(result['common_lip_z_m'][1], 3.03)
        self.assertAlmostEqual(profiles[0][-1]['tick'], 9)
        self.assertAlmostEqual(profiles[1][-1]['tick'], 12)
        self.assertAlmostEqual(profiles[0][-1]['lift_delta_n'], 30)
        self.assertAlmostEqual(profiles[1][-1]['curl_delta_n'], -1060)
        delta = result['comparisons'][0]['mean_delta']
        self.assertAlmostEqual(delta['lift_delta_n'], 500)
        self.assertAlmostEqual(delta['curl_delta_n'], -1000)
        self.assertAlmostEqual(delta['wheel_gap_mps'], .5)
        self.assertAlmostEqual(delta['slip'], .5)
        self.assertAlmostEqual(result['comparisons'][0]['mean_net_advance_delta_m'], -.03)
        self.assertAlmostEqual(result['comparisons'][0]['pairs'][0]['tare_max_abs_gap']['lip_m'], .03)
        self.assertEqual(result['trials'][1]['high_slip_s'], .07)
        self.assertEqual(result['warnings'], [])

    def test_first_pass_not_retroactive_second_pass(self):
        rows = trace('gravel')
        for i in range(9, 14):
            rows[i]['lip_z'] -= .025
            rows[i]['left_n'] += 8000
        result, profiles = self.run_trials(trace(), rows)
        self.assertAlmostEqual(result['common_lip_z_m'][1], 3.045)
        self.assertLess(profiles[1][1]['tick'], 8)
        self.assertAlmostEqual(profiles[1][1]['lift_delta_n'], 11.25)
        self.assertGreater(profiles[1][-1]['lift_delta_n'], 8000)

    def test_nonoverlapping_poses_and_low_speed_are_missing(self):
        rows = trace('gravel')
        for row in rows[6:]:
            row.update(curl=.025, wheel_speed=.1)
        result, _ = self.run_trials(trace(), rows)
        censored = result['comparisons'][0]['pairs'][0]
        self.assertEqual(censored['force_stations'], 0)
        self.assertEqual(censored['slip_stations'], 0)
        self.assertIsNone(censored['mean_delta']['lift_delta_n'])
        self.assertIsNone(censored['mean_delta']['slip'])
        self.assertAlmostEqual(censored['mean_delta']['wheel_gap_mps'], -.9)
        self.assertTrue(result['warnings'])
        self.assertEqual(slip(dict(wheel_speed=.5, speed=-.1)), 1)
        self.assertEqual(slip(dict(wheel_speed=.5, speed=.6)), 0)

    def test_force_comparison_requires_both_strokes_to_match_across_runs(self):
        rows = trace('gravel')
        for row in rows:
            row['lift'] += .004
        result, _ = self.run_trials(trace(), rows)
        self.assertEqual(result['trials'][1]['valid_tare_stations'], 5)
        self.assertEqual(result['comparisons'][0]['pairs'][0]['force_stations'], 0)

    def test_explicit_pairing_order_and_material_combinations(self):
        trials = [trace('sand', extra_n=100, pair='a'), trace('sand', extra_n=500, pair='b'),
                  trace('gravel', extra_n=600, pair='b'), trace('gravel', extra_n=150, pair='a'),
                  trace('mixed', pair='b'), trace('mixed', pair='a')]
        report, _ = self.run_trials(*trials)
        self.assertEqual(report['pairing'], 'pair_id')
        self.assertEqual(len(report['comparisons']), 3)
        entry = report['comparisons'][0]
        self.assertEqual([p['pair_id'] for p in entry['pairs']], ['a', 'b'])
        self.assertAlmostEqual(entry['pairs'][0]['mean_delta']['lift_delta_n'], 50)
        self.assertAlmostEqual(entry['mean_delta']['lift_delta_n'], 75)

    def test_reject_invalid_pairs_or_trace(self):
        for key, value in [('tick', 6), ('tick', 5.5), ('density', 9999),
                           ('material', 'other'), ('speed', float('nan')), ('curl_cmd', -.08)]:
            gravel = trace('gravel')
            gravel[5][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.run_trials(trace(), gravel)
        for trials in [(trace(), trace()), (trace(), trace('gravel'), trace()),
                       (trace(pair='a'), trace('gravel', pair='b')),
                       (trace(pair='a'), trace('gravel')), (trace(), trace('gravel', dz=0))]:
            with self.assertRaises(ValueError):
                self.run_trials(*trials)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            self.run_trials(trace(), trace('gravel'), stop_tick=14)
        with self.assertRaisesRegex(ValueError, 'unloaded'):
            self.run_trials(trace(), trace('gravel'), start_tick=5)

    def test_timing_command_check_covers_prefix_and_stop_but_excludes_suffix(self):
        for i in (0, 9, 10):
            gravel = trace('gravel')
            gravel[i]['rate_cmd'] = .08
            if i <= 9:
                with self.assertRaisesRegex(ValueError, f'rate_cmd at tick {i}'):
                    self.run_trials(trace(), gravel, tare_start=3, stop_tick=9)
            else:
                report, _ = self.run_trials(trace(), gravel, tare_start=3, stop_tick=9)
                self.assertEqual(report['commands_checked_ticks'], [0, 9])

    def test_reject_inconsistent_repeat_settings_and_missing_columns(self):
        repeated = trace()
        for row in repeated:
            row['cohesion_pa'] = 1000
        with self.assertRaisesRegex(ValueError, 'inconsistent settings'):
            self.run_trials(trace(), trace('gravel'), repeated, trace('gravel'))
        missing = trace()
        for row in missing:
            del row['speed']
        with self.assertRaisesRegex(ValueError, 'missing'):
            self.run_trials(missing, trace('gravel'))

    def test_fixture_defaults_use_common_end_and_check_initial_height(self):
        paths = []
        for material, stop in [('sand', 1040), ('gravel', 1039)]:
            row = trace(material)[6]
            rows = [dict(row, tick=i, lip_z=i*.004, initial_height_m=.66) for i in range(stop+1)]
            paths.append(self.write(material+'.csv', rows))
        result, _ = analyze(paths)
        self.assertEqual(result['tare_ticks'], [700, 840])
        self.assertEqual(result['probe_ticks'], [850, 1039])
        self.assertEqual(result['stations'], 251)
        self.assertEqual(result['initial_height_m'], .66)
        paths[1] = self.write('different.csv', [dict(r, initial_height_m=.8) for r in rows])
        with self.assertRaisesRegex(ValueError, 'initial_height_m'):
            analyze(paths)

    @unittest.skipUnless(importlib.util.find_spec('matplotlib'), 'Plot needs matplotlib')
    def test_json_plot_and_implicit_repeat_pairing(self):
        paths = [self.write(f'{i}.csv', trace(name)) for i, name in
                 enumerate(('sand', 'gravel', 'sand', 'gravel'))]
        out, png = self.folder / 'report.json', self.folder / 'response.png'
        table = self.folder / 'profiles.csv'
        main([*map(str, paths), '--tare-start', '2', '--tare-end', '5', '--stop-tick', '10',
              '--output', str(out), '--plot', str(png), '--profiles', str(table)])
        report = json.loads(out.read_text(encoding='utf-8'))
        with table.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 4 * report['stations'])
        self.assertEqual(float(rows[0]['advance_m']), 0.)
        self.assertEqual(report['tare_ticks'], [2, 5])
        self.assertEqual(len(report['comparisons'][0]['pairs']), 2)
        self.assertEqual(png.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')


if __name__ == '__main__':
    unittest.main()
