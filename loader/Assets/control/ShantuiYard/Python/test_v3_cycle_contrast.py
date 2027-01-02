"""Small synthetic assignment grids. No editor, external logs or actor weights required."""
import copy
import json
import unittest

import numpy as np

from v3_cycle_contrast import aggregate, contrast


def row(seed, kg=900., sec=80., ok=True, actor='net', medium='sand', **extra):
    spec = dict(program='S', medium=medium, height=1., seed=seed,
                sample=None, disable='', goal=None, spawn=[-10., -12.8, 0.])
    return dict(spec=spec, actor=actor, scope='full', kg=kg, seconds=sec, passed=ok, **extra)


def missing(r):
    return dict(spec=r['spec'], passed=False, seconds=None, kg=None)


class Ledger(unittest.TestCase):
    def test_v3_example(self):
        data = dict(a=row(1), b=row(2, None, 10, False), c=row(3, 800, 100))
        x = aggregate(data, max_seconds=120.)
        self.assertEqual((x['n'], x['passed'], x['failed']), (3, 2, 1))
        self.assertEqual((x['qualified_kg'], x['charged_seconds']), (1700., 300.))
        self.assertAlmostEqual(x['qeff_tph'], 20.4)
        self.assertEqual(x['actual_seconds'], 190.)
        self.assertAlmostEqual(x['real_qualified_tph'], 3.6*1700/190)
        self.assertIsNone(x['real_receipt_tph'])
        self.assertIsNone(x['received_kg'])
        self.assertEqual(x['known_received_kg'], 1700.)
        self.assertEqual(x['missing_received_kg'], 1)
        self.assertEqual(x['missing_received_kg_rate'], 1/3)

    def test_reference_overrun_has_true_occupancy_and_shared_penalty(self):
        x = aggregate({'a': row(1, actor=None), 'b': row(2, 820., 161., False, actor=None)})
        self.assertEqual((x['overrun_count'], x['actual_seconds'], x['charged_seconds']), (1, 241., 235.))
        self.assertEqual((x['received_kg'], x['qualified_kg']), (1720., 900.))
        self.assertAlmostEqual(x['real_receipt_tph'], 3.6*1720/241)
        self.assertAlmostEqual(x['qeff_tph'], 3.6*900/235)

    def test_failed_after_delivery_and_time_penalty(self):
        a = dict(x=row(1), y=row(2, 810., 30., False))
        b = dict(x=row(1), y=row(2, 810., 30.))
        r = contrast({'A': a}, {'A': b}, max_seconds=120., bootstrap=60)
        self.assertEqual(r['base']['received_kg'], 1710.)
        self.assertEqual(r['base']['qualified_kg'], 900.)
        self.assertAlmostEqual(r['base']['real_receipt_tph'], 3.6*1710/110)
        self.assertEqual(r['paired']['received_kg_diff']['point'], 0.)
        self.assertEqual(r['paired']['qualified_kg_diff']['point'], 405.)
        for factor in (1, 1.5, 2):
            group = r['sensitivity'][str(factor)]
            self.assertAlmostEqual(group['base_qeff_tph']['point'], 3.6*900/(80+120*factor))
            self.assertAlmostEqual(group['candidate_qeff_tph']['point'], 3.6*1710/110)
        self.assertEqual(r['paired']['qeff_diff_tph'], r['sensitivity']['1']['qeff_diff_tph'])

    def test_missing_retained_explicitly(self):
        a = dict(x=row(1), y=row(2))
        b = dict(x=row(1), y=missing(a['y']))
        r = contrast({'A': a}, {'A': b}, bootstrap=50)
        s = r['candidate']
        self.assertEqual((s['n'], s['passed'], s['missing_seconds']), (2, 1, 1))
        self.assertEqual((s['known_seconds'], s['charged_seconds']), (80., 235.))
        self.assertIsNone(s['actual_seconds'])
        self.assertIsNone(s['real_qualified_tph'])
        self.assertAlmostEqual(s['qeff_tph'], 3.6*900/235)
        self.assertEqual(r['paired']['success_diff']['point'], -.5)
        self.assertEqual(r['paired']['seconds_diff']['pairs'], 1)
        self.assertTrue(any('Missing runs' in w for w in r['warnings']))

    def test_all_missing_no_mock_readings(self):
        m = missing(row(1))
        r = contrast({'A': {'x': m}}, {'B': {'x': m}}, bootstrap=20)
        self.assertEqual(r['base']['qeff_tph'], 0.)
        self.assertIsNone(r['base']['known_received_kg'])
        self.assertIsNone(r['base']['known_seconds'])
        for key in ('qeff_ratio', 'intervention_rate_diff', 'received_kg_diff'):
            self.assertIsNone(r['paired'][key]['point'])
            self.assertEqual(r['paired'][key]['undefined_bootstrap'], 20)
        json.dumps(r, allow_nan=False)

    def test_invalid_records(self):
        records = [None, {}, row(1, kg=None), row(1, kg=float('inf')), row(1, kg=0.),
                   row(1, sec=155.), row(1, sec=0.), row(1, sec=None, ok=False),
                   row(1, sec=156.), row(1, sec=float('nan')), row(1, ok=1),
                   row(1, physical={'pass': False}), row(1, physical={'kg': 899.}),
                   row(1, ticks=7999), row(1, drive={'steps': 8001}),
                   row(1, physical=dict(lift_mm=float('nan'))),
                   row(1, drive=dict(steps=8000, combined_outside=4, with_motor_outside=3)),
                   row(1, drive=dict(steps=8000, with_motor_outside=8001))]
        records.extend({k: v for k, v in missing(row(1)).items() if k != field}
                       for field in ('seconds', 'kg', 'spec', 'passed'))
        for data in records:
            with self.subTest(data=data), self.assertRaises(ValueError):
                aggregate({'x': data})

    def test_no_cut_or_mixed_scope(self):
        a = {'A': {'x': row(1)}}
        b = copy.deepcopy(a)
        for mode in ('cut', 'tail'):
            b['A']['x']['scope'] = mode
            with self.assertRaises(ValueError):
                contrast(a, b)
        r = contrast(b, b, bootstrap=5)
        self.assertEqual(r['design']['scope'], 'tail')
        self.assertTrue(any('partial' in x for x in r['warnings']))


class Design(unittest.TestCase):
    def setUp(self):
        self.a = {'1': {'x': row(1), 'y': row(2)}}
        self.b = copy.deepcopy(self.a)
        self.b['2'] = {'x': row(1, actor='net2'), 'y': row(2, actor='net2')}

    def test_fixed_base_counts_and_seed_summaries(self):
        self.b['2']['x'] = missing(row(1))
        r = contrast(self.a, self.b, bootstrap=80)
        self.assertTrue(r['design']['fixed_base'])
        self.assertEqual((r['base']['n'], r['candidate']['n']), (2, 4))
        self.assertEqual(r['design']['paired_cells'], 4)
        self.assertEqual(r['cells'], dict(both_passed=3, base_only=1, candidate_only=0, both_failed=0))
        self.assertEqual(r['by_seed']['1']['success_diff'], 0.)
        self.assertEqual(r['by_seed']['2']['success_diff'], -.5)
        self.assertEqual(r['paired']['success_diff']['point'], -.25)
        self.assertEqual(r['by_medium']['sand']['candidate']['n'], 4)
        self.assertTrue(any('Small sample' in w for w in r['warnings']))

    def test_reject_missing_cells_or_wrong_seed_ids(self):
        for arm in (self.a, self.b):
            x = copy.deepcopy(arm)
            del x['1']['x']
            with self.assertRaises(ValueError):
                contrast(x, self.b)
        with self.assertRaises(ValueError):
            contrast(self.b, {'1': self.b['1'], '3': self.b['2']})
        with self.assertRaises(ValueError):
            contrast(self.a, self.b, cluster={'x': 'A', 'y': 'B', 'omitted': 'C'})
        with self.assertRaises(ValueError):
            contrast(self.a, self.b, cluster={'x': 'A'})
        for kwargs in ({'bootstrap': 0}, {'max_seconds': -1}, {'seed': True}, {'allow_intervention': 1}):
            with self.assertRaises(ValueError):
                contrast(self.a, self.b, **kwargs)

    def test_no_fake_training_repetitions(self):
        with self.assertRaisesRegex(ValueError, 'Repeated actor'):
            contrast(self.a, {'1': self.a['1'], '2': self.a['1']})
        self.b['2']['x']['actor'] = 'other'
        with self.assertRaisesRegex(ValueError, 'Mixed actors'):
            contrast(self.a, self.b)

    def test_no_duplicate_templates(self):
        a = {'1': {'x': row(1), 'y': row(1)}}
        with self.assertRaisesRegex(ValueError, 'Duplicate assignment'):
            contrast(a, a)
        a['1']['y']['spec']['sample'] = 721
        with self.assertRaisesRegex(ValueError, 'Replicas'):
            contrast(a, a)
        r = contrast(a, a, cluster={'x': 'one', 'y': 'one'}, bootstrap=10)
        self.assertEqual(r['design']['n_clusters'], 1)
        self.assertIsNone(r['paired']['success_diff']['ci95'])

    def test_only_explicit_interventions(self):
        for block in self.b.values():
            block['y']['spec'].update(goal=.75, disable='curl')
        with self.assertRaises(ValueError):
            contrast(self.a, self.b)
        r = contrast(self.a, self.b, allow_intervention=True, bootstrap=10)
        delta = r['design']['interventions']
        self.assertEqual(set(delta), {'y'})
        self.assertEqual(delta['y']['goal']['candidate'], .75)
        self.assertIsNone(delta['y']['goal']['base'])
        self.assertEqual(delta['y']['disable']['candidate'], 'curl')
        self.b['2']['y']['spec']['goal'] = .76
        with self.assertRaises(ValueError):
            contrast(self.a, self.b, allow_intervention=True)

    def test_no_other_spec_mismatch(self):
        for field, value in [('medium', 'rock'), ('height', .99), ('seed', 11), ('sample', 17),
                             ('spawn', [-10., -12.8, .01]), ('program', 'R'), ('extra', True)]:
            b = copy.deepcopy(self.a)
            b['1']['y']['spec'][field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                contrast(self.a, b, allow_intervention=True)


class Estimates(unittest.TestCase):
    def test_product_resampling_against_explicit_replay(self):
        # Two training seeds, two clusters. The first cluster has TWO assigned
        # runs. Sample the whole cluster on each draw, even if sampled twice.
        base, cand = {}, {}
        for i in (0, 1):
            left, right = {}, {}
            for j, name in enumerate(('a', 'b', 'c')):
                params = dict(actor='net'+str(i), medium='rock' if j == 2 else 'sand')
                left[name] = row(10+j, 770+100*i+60*j, 77+5*i+j, **params)
                right[name] = row(10+j, 880+20*i-10*j, 86+i+j, i+j != 1, **params)
            base[str(i)], cand[str(i)] = left, right
        r = contrast(base, cand, bootstrap=211, seed=111, cluster=dict(a='A', b='A', c='B'))
        self.assertEqual(r['design']['n_clusters'], 2)
        self.assertEqual(r['by_medium']['rock']['candidate']['n'], 2)
        self.assertEqual(r['by_medium']['sand']['candidate']['n'], 4)
        rng = np.random.default_rng(111)
        s = rng.multinomial(2, [.5, .5], size=211)
        c = rng.multinomial(2, [.5, .5], size=211)
        ratios, differences = [], []
        for train, groups in zip(s, c):
            ids = [(seed, k) for seed in np.repeat(['0', '1'], train)
                   for k in list('ab')*groups[0]+list('c')*groups[1]]
            q = []
            for arm in (base, cand):
                draws = [arm[i][k] for i, k in ids]
                mass = sum(trial['kg'] for trial in draws if trial['passed'])
                time = sum(trial['seconds'] if trial['passed'] else 155 for trial in draws)
                q.append(3.6*mass/time)
            ratios.append(q[1]/q[0])
            differences.append(q[1]-q[0])
        for key, values in (('qeff_ratio', ratios), ('qeff_diff_tph', differences)):
            for ci, levels in (('ci90', [.05, .95]), ('ci95', [.025, .975])):
                np.testing.assert_allclose(r['paired'][key][ci], np.quantile(values, levels))

    def test_shared_draws_and_seed_reproducibility(self):
        data = {'1': {str(i): row(i, 500+i, 70+i) for i in range(1, 5)}}
        reverse = {'1': dict(reversed(list(data['1'].items())))}
        first = contrast(data, reverse, bootstrap=320)
        again = contrast(reverse, data, bootstrap=320)
        self.assertEqual(first, again)
        self.assertEqual(first['paired']['qeff_ratio']['ci95'], [1., 1.])
        self.assertEqual(first['paired']['qeff_diff_tph']['ci90'], [0., 0.])
        self.assertTrue(first['paired']['base_qeff_tph']['ci95'][0] <
                        first['paired']['base_qeff_tph']['ci95'][1])

    def test_zero_denominator_samples_reported(self):
        a = {'A': dict(a=row(1), b=row(2, 10., 15., False))}
        b = {'B': dict(a=row(1), b=row(2))}
        z = contrast(a, b, bootstrap=300)['paired']
        ratio = z['qeff_ratio']
        self.assertGreater(ratio['point'], 1.)
        self.assertGreater(ratio['undefined_bootstrap'], 0)
        self.assertEqual(ratio['valid_bootstrap']+ratio['undefined_bootstrap'], 300)
        self.assertIsNone(ratio['ci90'])
        self.assertIsNotNone(z['qeff_diff_tph']['ci95'])

    def test_step_weighting_and_matched_measurements(self):
        a = {'A': dict(x=row(1, sec=80., drive=dict(steps=8000, with_motor_outside=8,
                                                      combined_outside=5),
                            physical=dict(lift_mm=.5, curl_mm=.8,
                                          truth_lateral_rmse_m=dict(haul=.03, ToBay=.01))),
                      y=row(2, sec=20., drive=dict(steps=2000, with_motor_outside=20,
                                                    combined_outside=16),
                            physical=dict(lift_mm=1.2, curl_mm=.3)))}
        b = copy.deepcopy(a)
        b['A']['x']['drive'].update(with_motor_outside=16)
        b['A']['x']['physical'].update(lift_mm=1., truth_lateral_rmse_m=dict(haul=.04))
        del b['A']['y']['physical']['lift_mm']
        z = contrast(a, b, bootstrap=100)
        self.assertAlmostEqual(z['base']['intervention_rate'], 28/10000)
        self.assertAlmostEqual(z['base']['combined_rate'], 21/10000)
        self.assertAlmostEqual(z['paired']['intervention_rate_diff']['point'], 8/10000)
        self.assertEqual(z['base']['lift_mm']['peak'], 1.2)
        self.assertEqual(z['candidate']['lift_mm']['n'], 1)
        self.assertEqual(z['paired']['lift_mm_diff']['pairs'], 1)
        self.assertEqual(z['paired']['lift_mm_diff']['point'], .5)
        self.assertAlmostEqual(z['paired']['rmse_haul_m_diff']['point'], .01)
        self.assertIsNone(z['paired']['rmse_ToBay_m_diff']['point'])
        json.dumps(z, allow_nan=False)

    def test_reference_without_motor_ledger(self):
        base = {'ref': {'x': row(1, actor=None, drive=None, decisions=None)}}
        trial = {'A': {'x': row(1, drive=dict(steps=8000, with_motor_outside=4))}}
        z = contrast(base, trial, bootstrap=20)
        self.assertIsNone(z['base']['intervention_rate'])
        self.assertEqual(z['candidate']['intervention_rate'], 4/8000)
        self.assertIsNone(z['paired']['intervention_rate_diff']['point'])
        self.assertIsNone(z['paired']['success_diff']['ci90'])


if __name__ == '__main__':
    unittest.main()
