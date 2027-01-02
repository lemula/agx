"""Numerical and assignment tests for V3 distance integration and inference."""
import copy
import json
import math
import unittest

import numpy as np

from v3_cycle_distance import _FORMAT, _integrate, _legs, _project, _summary, compare, GROUPS


def point(tick, x, y):
    # Estimated pose, vehicle speed and the policy's cursor are not truth.
    return dict(tick=tick, x=x, y=y, est_x=222., est_y=777., speed=0.)


def segment(start, end, revision, forward, x0):
    x1 = x0+(1 if forward else -1)
    geometry = dict(poses=[[x0, 0., 0., 0.], [x1, 0., 0., 0.]], arc=[0., 1.])
    path = dict(revision=revision, forward=forward, length=1., stop_at_end=True, s=.73,
                goal=geometry['poses'][-1], speed_limit=1.1)
    rows = [dict(tick=k, stage_pre='ToBay', path_pre=path.copy()) for k in range(start, end+1)]
    rows[0]['path_pre']['geometry'] = geometry
    return rows, [point(start, x0, .02), point(end, x1, .02)]


class Integration(unittest.TestCase):
    def test_true_distance_and_trapezoid(self):
        path = np.array([[0., 0., 0., 0.], [10., 0., 0., 0.]])
        points = [point(0, 0., 0.), point(5, 3., 4.), point(7, 3., 4.), point(10, 3., 8.)]
        out = _integrate(points, path)
        self.assertEqual(out['stationary_intervals'], 1)
        self.assertAlmostEqual(out['moving_seconds'], .08)
        self.assertAlmostEqual(out['sampled_seconds'], .10)
        self.assertEqual(out['weight_m'], 9.)
        self.assertEqual(out['integral_m3'], 5*8.+4*40.)
        self.assertAlmostEqual(out['rmse_m'], math.sqrt(200./9.))

    def test_reverse_body_heading_and_yaw_unwrap(self):
        path = np.array([[0., 2., math.pi/2, 0.], [0., 0., math.pi/2, 0.]])
        self.assertAlmostEqual(_project([[.1, .75]], path)[0], -.1)
        path = np.array([[1., 0., math.pi-.01, 0.], [-1., 0., -math.pi+.01, 0.]])
        self.assertAlmostEqual(_project([[0., .2]], path)[0], -.2)

    def test_no_movement_no_zero_error_claim(self):
        path = np.array([[0., 0., 0., 0.], [1., 0., 0., 0.]])
        points = [point(0, .5, .08), point(5, .5, .08)]
        for samples in ([], points[:1], points):
            out = _integrate(samples, path)
            self.assertEqual(out['weight_m'], 0.)
            self.assertIsNone(out['rmse_m'])
        with self.assertRaises(ValueError):
            _integrate([point(2, .5, .1), point(8, .6, .1)], path)

    def test_never_bridge_revisions_even_with_same_stage(self):
        a, u = segment(0, 5, 1, False, 0.)
        b, v = segment(6, 10, 2, True, 100.)
        legs = _legs(a+b+[dict(tick=11, stage_pre='Start', path_pre=None)], u+v)
        self.assertEqual([l['group'] for l in legs], ['empty_reverse', 'empty_forward'])
        self.assertEqual(sum(l['weight_m'] for l in legs), 2.)
        self.assertAlmostEqual(sum(l['travel_seconds'] for l in legs), .11)
        self.assertAlmostEqual(sum(l['sampled_seconds'] for l in legs), .09)
        self.assertFalse(any(l['truncated'] for l in legs))

    def test_leg_interrupted_or_far_from_endpoint(self):
        rows, truth = segment(0, 5, 1, True, 0.)
        self.assertTrue(_legs(rows, truth)[0]['truncated'])
        rows.append(dict(tick=6, stage_pre='Start', path_pre=None))
        truth[-1]['x'] = .8
        self.assertTrue(_legs(rows, truth)[0]['truncated'])

    def test_bad_path_updates(self):
        for key, value in (('forward', False), ('stop_at_end', False), ('length', .99)):
            rows, truth = segment(0, 5, 1, True, 0.)
            rows[1]['path_pre'][key] = value
            with self.assertRaises(ValueError):
                _legs(rows, truth)
        rows, truth = segment(0, 5, 1, True, 0.)
        rows[0]['path_pre'].pop('geometry')
        with self.assertRaises(ValueError):
            _legs(rows, truth)
        rows, truth = segment(0, 5, 1, True, 0.)
        rows[2]['path_pre'] = None
        with self.assertRaises(ValueError):
            _legs(rows, truth)


def record(scenario, actor='actor', weight=1., error=.02, sec=2., complete=True):
    legs = []
    for stage, label in (('ToBay', 'empty_forward'), ('ExitBay', 'loaded_reverse'),
                         ('EnterDock', 'loaded_forward'), ('ReturnPark', 'empty_reverse')):
        if not complete and stage == 'ReturnPark':
            break
        legs.append(dict(stage=stage, group=label, geometry_sha256=stage, stop_at_end=True,
                         speed_limits=[1.2], weight_m=weight, integral_m3=weight*error**2,
                         reference_m=1., travel_seconds=sec, moving_seconds=sec*.8,
                         sampled_seconds=sec*.9, stationary_intervals=2, truncated=False))
    return dict(format=_FORMAT, actor=actor, final='Complete' if complete else 'Fault',
                unity=0 if complete else 1, scope='full', role='test', frozen=True,
                spec=dict(seed=scenario, medium='rock', sample=None), route_complete=complete,
                groups=_summary(legs, complete), legs=legs)


class Comparisons(unittest.TestCase):
    def test_aggregate_is_ratio_of_integrals_not_mean_of_mission_rmse(self):
        a = {'fixed': dict(x=record(1), y=record(2))}
        b = {'1': dict(x=record(1, error=.03, weight=3., sec=3.),
                       y=record(2, error=.01, weight=1., sec=1.))}
        out = compare(a, b, bootstrap=80)
        for key in GROUPS:
            group = out['groups'][key]['complete']
            self.assertAlmostEqual(group['rmse_diff_m']['point'], math.sqrt(.0007)-.02)
            self.assertAlmostEqual(group['time_growth']['point'], 0.)
        self.assertEqual(out['travel']['complete']['pairs'], 2)
        json.dumps(out, allow_nan=False)

    def test_tail_can_finish_every_leg_but_cannot_certify_full_test(self):
        a = {'A': dict(x=record(1), y=record(2))}
        b = {'B': {k:dict(v, scope='tail') for k, v in a['A'].items()}}
        out = compare(a, b, bootstrap=100)
        self.assertEqual(out['design']['complete_pairs'], 2)
        self.assertEqual(out['design']['candidate_truncated'], [])
        self.assertIsNone(out['full_test_upper95'])

    def test_missing_and_truncated_do_not_count_as_complete(self):
        a = {'fixed': dict(a=record(1), b=record(2), c=record(3))}
        b = {'1': dict(a=record(1), b=record(2, complete=False),
                       c=dict(spec=a['fixed']['c']['spec'], missing=True))}
        out = compare(a, b, bootstrap=60)
        self.assertEqual(out['design']['candidate_missing'], [['1', 'c']])
        self.assertEqual(out['design']['candidate_truncated'], [['1', 'b']])
        self.assertIsNone(out['full_test_upper95'])
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)
        self.assertEqual(out['design']['complete_pairs'], 1)
        self.assertFalse(out['design']['all_routes_matched'])
        self.assertEqual(out['groups']['empty_forward']['observed']['pairs'], 2)
        self.assertEqual(out['groups']['empty_reverse']['observed']['pairs'], 1)
        self.assertEqual(out['groups']['empty_forward']['matched']['pairs'], 1)
        self.assertIsNone(out['groups']['empty_forward']['complete']['rmse_diff_m']['upper95'])
        self.assertTrue(any('preclude' in s for s in out['warnings']))

    def test_no_matched_data(self):
        a = {'A': dict(x=record(1, complete=False))}
        b = {'B': dict(x=dict(spec=a['A']['x']['spec'], missing=True))}
        out = compare(a, b, bootstrap=15)
        for k in GROUPS:
            self.assertIsNone(out['groups'][k]['complete']['rmse_diff_m']['point'])
            self.assertIsNone(out['groups'][k]['candidate']['rmse_m'])
        self.assertIsNone(out['travel']['matched']['time_growth']['point'])
        json.dumps(out, allow_nan=False)

    def test_geometry_and_rolling_dock_flagged_separately(self):
        a = {'fixed': dict(x=record(1), y=record(2))}
        b = copy.deepcopy(a)
        b['fixed']['x']['legs'][0]['geometry_sha256'] = 'other'
        b['fixed']['y']['legs'][2]['stop_at_end'] = False
        out = compare(a, b, bootstrap=40)
        self.assertEqual(out['design']['matched_pairs'], 0)
        self.assertEqual(out['design']['complete_pairs'], 2)
        self.assertEqual(out['groups']['empty_forward']['geometry_mismatch'], [['fixed', 'x']])
        self.assertEqual(out['groups']['loaded_forward']['permission_mismatch'], [['fixed', 'y']])
        self.assertIsNone(out['full_test_upper95'])
        self.assertEqual(out['groups']['empty_forward']['matched']['pairs'], 1)
        self.assertEqual(out['groups']['empty_reverse']['matched']['pairs'], 2)
        self.assertIsNone(out['travel']['matched']['time_growth']['upper95'])

    def test_conditional_intervals_cannot_become_full_test_bounds(self):
        a = {'A': dict(x=record(1), y=record(2), z=record(3))}
        b = copy.deepcopy(a)
        for role in ('legacy', 'pilot', 'dev'):
            b['A']['z']['role'] = role
            report = compare(a, b, bootstrap=40)
            self.assertIsNone(report['full_test_upper95'])
            self.assertEqual(report['groups']['loaded_reverse']['complete']['rmse_diff_m']['upper95'], 0.)
        b['A']['z'] = record(3, complete=False)
        report = compare(a, b, bootstrap=40)
        self.assertIsNone(report['full_test_upper95'])
        self.assertEqual(report['design']['complete_pairs'], 2)

    def test_reject_invalid_crossing_and_duplicate_actors(self):
        a = {'A': dict(x=record(1), y=record(2))}
        with self.assertRaises(ValueError):
            compare(a, {'B': dict(x=record(1))})
        with self.assertRaises(ValueError):
            compare(a, {'A': dict(x=record(1), y=record(3))})
        with self.assertRaises(ValueError):
            compare(a, {'A': a['A'], 'C': a['A']})
        with self.assertRaises(ValueError):
            compare(a, a, cluster={'x': 'one'})
        with self.assertRaises(ValueError):
            compare(a, a, cluster={'x': 'one', 'y': 'two', 'z': 'omitted'})
        bad = copy.deepcopy(a)
        bad['A']['x']['final'] = 'Fault'
        with self.assertRaises(ValueError):
            compare(a, bad)

    def test_fixed_base_and_crossed_cluster_bootstrap(self):
        fixed = {'fixed': {k: record(i, actor=None) for i, k in enumerate('xyz', 1)}}
        arm = {str(j): {k: record(i, actor='net'+str(j), weight=.8+i*.1, error=(j+i)*.01,
                                  sec=2.+i*.1+j) for i, k in enumerate('xyz', 1)} for j in (1, 2)}
        out = compare(fixed, arm, cluster={'x': 'one', 'y': 'one', 'z': 'two'}, seed=91, bootstrap=197)
        rng = np.random.default_rng(91)
        s = rng.multinomial(2, [.5, .5], size=197)
        c = rng.multinomial(2, [.5, .5], size=197)
        deltas, times = [], []
        for train, clusters in zip(s, c):
            records = [arm[str(i)][k]['groups']['empty_forward'] for i in np.repeat([1, 2], train)
                       for k in list('xy')*clusters[0]+list('z')*clusters[1]]
            deltas.append(math.sqrt(sum(x['integral_m3'] for x in records)/
                                    sum(x['weight_m'] for x in records))-.02)
            times.append(sum(x['travel_seconds'] for x in records)/(2.*len(records))-1.)
        r = out['groups']['empty_forward']
        self.assertEqual((r['base']['assigned'], r['candidate']['assigned']), (3, 6))
        self.assertAlmostEqual(r['complete']['rmse_diff_m']['upper95'], np.quantile(deltas, .95))
        self.assertAlmostEqual(out['travel']['complete']['time_growth']['upper95'], np.quantile(times, .95))
        self.assertAlmostEqual(out['full_test_upper95']['time_growth'], np.quantile(times, .95))
        np.testing.assert_allclose(r['matched']['rmse_diff_m']['ci95'], np.quantile(deltas, [.025, .975]))


if __name__ == '__main__':
    unittest.main()
