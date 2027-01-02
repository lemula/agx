import unittest
from collections import Counter, defaultdict

import numpy as np

from v3_cycle_design import cases
from v3_cycle_mass_panel import derive, gate, layout, SEEDS, VARIANTS
from v3_cycle_mass_report import average, comparisons, history, indices, outcomes, WINDOWS


def mock(spec, ok=True, kg=800., s='417', label='original'):
    return dict(spec=spec, passed=ok, scope='full', actor=label+s,
                physical=dict(estimate_kg=650. if ok else 590., payload_kg=720.,
                              minimum_bucket_kg=680., peak_overload_ticks=0, tipped=ok,
                              lift_mm=1.4 if ok else None, parked=ok),
                drive=dict(stage_steps={}, motor_limit_any=0, with_motor_outside=0, combined_outside=0),
                ticks=10000 if ok else 3000, seconds=100. if ok else 30., kg=kg if ok else None,
                reason='' if ok else 'Insufficient load from lift-force estimate')


class MassPanelTest(unittest.TestCase):
    def test_fresh_matched_blocks(self):
        plan = layout()
        self.assertEqual(plan, layout())
        self.assertEqual(len(plan['dev']), 8)
        self.assertEqual({r['medium'] for r in plan['dev'].values()}, {'sand','rock'})
        self.assertEqual(Counter(plan['cluster'].values()), {f'm{i}{x}':3 for x in 'SR' for i in (1,2,3)})
        groups = defaultdict(list)
        for k, row in plan['test'].items():
            groups[plan['cluster'][k]].append(row)
        for group in groups.values():
            self.assertEqual({v['medium'] for v in group}, {'dirt', 'lime', 'wet'})
            self.assertTrue(all(dict(v, medium=group[0]['medium']) == group[0] for v in group))
        for key in ('seed', 'spawn'):
            new = {str(r[key]) for r in plan['test'].values()}
            self.assertEqual(len(new), 6)
            self.assertFalse(new & {str(r[key]) for r in cases().values()})
        for part, modes in [('dev', VARIANTS[1:]), ('test', VARIANTS)]:
            draws = plan['order'][part]
            self.assertEqual(len(draws), len(plan[part])*len(modes)*3)
            self.assertEqual(len(set(map(tuple, draws))), len(draws))
            for j in range(0, len(draws), len(modes)):
                group = draws[j:j+len(modes)]
                self.assertEqual(len({(a[-3:],k) for a,k in group}), 1)
                self.assertEqual({a[:-3] for a,k in group}, set(modes))

    def test_one_bad_arm_drops_whole_training_seed_no_replacement(self):
        plan = layout()
        plan['original_dev'] = {str(s):dict(passed=8) for s in SEEDS}
        development = {a:dict(passed=7) for a,k in plan['order']['dev']}
        _, order = gate(plan, development)
        self.assertEqual(len(order), 162)
        development['level521']['passed'] = 6
        seeds, partial = gate(plan, development)
        self.assertEqual(seeds, ['417', '643'])
        self.assertEqual(partial, [[a,k] for a,k in order if not a.endswith('521')])
        development['response417']['passed'] = 6
        development['level643']['passed'] = 6
        self.assertEqual(gate(plan, development), ([], []))
        development['response417']['passed'] = 9
        with self.assertRaises(ValueError):
            gate(plan, development)

    def test_only_approved_parameters(self):
        parent = dict(goal_bias=np.array([2.4], np.float32), goal_weight=np.ones(192, np.float32))
        fit = dict(coefficients=np.arange(192), intercept=600., shift=.48)
        level = derive(parent, fit, 700., 'level')
        self.assertEqual(set(level), {'goal_bias'})
        state = derive(parent, fit, 700., 'response')
        self.assertEqual(set(state), set(parent))
        self.assertAlmostEqual(float(state['goal_bias'][0]), 3.4, places=6)
        self.assertAlmostEqual(float(state['goal_weight'][100]), .5)
        self.assertTrue(all(x.dtype == np.float32 for x in state.values()))
        with self.assertRaises(ValueError):
            derive(parent, fit, 700., 'unknown')

    def test_clocks_missing_windows_and_causal_weight(self):
        obs = np.zeros((52, 160))
        obs[12:48,120] = 1.
        obs[25:,97] = .55
        obs[43:,118:120] = 1.
        idx = indices(obs, 212, 256)
        self.assertEqual(set(idx), set(WINDOWS))
        summary = average(np.arange(len(obs)), idx)
        self.assertEqual(summary, dict(first=12., half=22., second=32., cross=25., tail=37.5))
        partial = average(np.arange(len(obs)), indices(obs, 106, 256))
        self.assertIsNone(partial['half'])
        self.assertIsNone(partial['cross'])
        self.assertEqual(partial['tail'], 16.5)
        early = indices(obs[:21], None, 101)
        self.assertEqual(len(early['tail']), 0)
        obs[41,119] = 1.
        with self.assertRaises(ValueError):
            indices(obs, 212, 256)
        obs[41,119] = obs[22,120] = 0.
        with self.assertRaises(ValueError):
            indices(obs, 212, 256)

    def test_no_weight_or_no_load_not_scored_as_delivery(self):
        a, b, c = [mock({}, ok=False) for _ in range(3)]
        b['physical']['minimum_bucket_kg'] = 530.
        c['physical']['payload_kg'] = None
        c['physical']['estimate_kg'] = None
        c['reason'] = 'fault'
        record = outcomes([a,b,c])
        self.assertEqual(record['qeff_tph'], 0.)
        self.assertEqual((record['weighed'], record['missing']), (2,1))
        self.assertEqual((record['low'],record['stopped'],record['low_only']), (2,2,1))
        self.assertEqual(record['low_reference'], 1)
        self.assertIsNone(record['peak_mm'])

    def test_prespecified_direction_and_charge(self):
        plan = dict(layout(), bootstrap=100)
        panel = {m:{'417':{k:mock(spec, ok=m!='level' or k!='m1SW', label=m)
                           for k,spec in plan['test'].items()}} for m in VARIANTS}
        result = comparisons(panel, plan)
        self.assertEqual(result['primary']['cells']['candidate_only'], 1)
        self.assertEqual(result['primary']['base']['charged_seconds'], 1855.)
        self.assertAlmostEqual(result['primary']['paired']['qeff_diff_tph']['point'],
                               3.6*800.*(18/1800.-17/1855.))
        self.assertEqual(result['secondary']['paired']['qeff_diff_tph']['point'], 0.)
        panel['response']['417'].pop('m2RD')
        with self.assertRaises(ValueError):
            comparisons(panel, plan)

    def test_missing_active_interval_contributes_no_goal_measurements(self):
        row = mock({}, ok=False)
        self.assertIsNone(history(dict(obs=np.zeros((600,160))), row, {},
                                  {'coefficients':np.ones(192)}))


if __name__ == '__main__':
    unittest.main()
