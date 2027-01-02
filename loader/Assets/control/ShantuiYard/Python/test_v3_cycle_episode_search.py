import unittest

import numpy as np

from v3_cycle_episode_panel import assignments, known, schedule, selection
from v3_cycle_episode_search import (RADIUS, EPOCHS, coefficients, objective,
                                     optimize, advantages, update)
from v3_cycle_mass_panel import layout


def example(i, kg=800., ok=True):
    return dict(passed=ok, exit_ok=True, seconds=102., spec=dict(medium='sand',seed=i,
                sample=None,goal=None,disable=''),physical={'pass':ok},kg=kg,scope='full')


class PairedExploration(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(398)
        self.directions = self.rng.normal(size=(8,2))
        self.z = np.stack((self.directions,-self.directions),axis=1)

    def test_new_draws_have_matched_geometry_and_random_sign_order(self):
        p = layout()
        seeds = ['417','521','643']
        p['known'] = {s:assignments(int(s),j) for j,s in enumerate(seeds)}
        order = schedule(seeds,p['dev'],p['test'])
        self.assertEqual(len(set(order['pilot'])),48)
        self.assertEqual(len(order['dev']),24)
        self.assertEqual(len(order['test']),54)
        distinct = set()
        for a,b in zip(order['pilot'][::2],order['pilot'][1::2]):
            trial = known(p,a)[a]
            self.assertEqual(trial,known(p,b)[b])
            self.assertEqual({a[-1],b[-1]}, {'N','P'})
            self.assertIn(trial['medium'],('sand','rock'))
            self.assertIsNone(trial['sample'])
            self.assertIsNone(trial['goal'])
            distinct.add(trial['seed'])
        self.assertEqual(len(distinct),24)
        self.assertEqual({v[-1] for v in order['pilot'][::2]}, {'N','P'})

    def test_holdout_selection_requires_whole_pair(self):
        p = layout()
        p['seeds'] = ['417','521','643']
        p['order'] = schedule(p['seeds'],p['dev'],p['test'])
        other = {'seeds':['417','643']}
        scores = {s:dict(passed=8) for s in p['seeds']}
        scores['643']['passed'] = 6
        selected, seq = selection(p,other,scores)
        self.assertEqual(selected,['417'])
        self.assertEqual({s for s,k in seq},{'417'})
        self.assertEqual(len(seq),18)
        scores['417']['passed'] = 6
        self.assertEqual(selection(p,other,scores),([],[]))

    def test_fold_in_is_exact_at_zero_and_preserves_direction(self):
        w = self.rng.standard_normal(192)
        base = dict(goal_weight=self.rng.normal(scale=.01,size=192).astype(np.float32),
                    goal_bias=np.array([2.41],np.float32))
        fit = dict(coefficients=w,intercept=711.)
        anchor = coefficients(base,fit,740.,[0.,0.])
        self.assertEqual(set(anchor),set(base))
        for k in base:
            self.assertEqual(anchor[k].tobytes(),base[k].tobytes())
        x = self.rng.standard_normal(192)
        a = coefficients(base,fit,740.,[.71,-.42])
        expected = .60*.71-.005*.42*(740.-(x@w+711.))
        actual = x@(a['goal_weight']-base['goal_weight'])+float(a['goal_bias'][0]-base['goal_bias'][0])
        self.assertAlmostEqual(actual,expected,places=6)

    def test_baseline_excludes_both_antithetic_draws(self):
        kg = self.rng.uniform(700.,900.,size=(8,2))
        sec = self.rng.uniform(83.,103.,size=(8,2))
        x = advantages(kg,sec,9.)[1]
        kg[5] = [500.,930.]
        sec[5,1] = 55.
        y = advantages(kg,sec,9.)[1]
        self.assertEqual(x[5],y[5])
        self.assertNotEqual(x[0],y[0])
        sec[5,0] = 155.
        with self.assertRaises(ValueError):
            advantages(kg,sec,9.)

    def test_clipped_analytic_gradient_uses_marginal_density(self):
        mu = np.array([.31,-.18])
        signals = self.rng.standard_normal((8,2))
        value,gradient,clips = objective(self.z,signals,mu)
        self.assertGreater(clips,0)
        self.assertLess(clips,16)
        terms = []
        for j in range(8):
            for k in (0,1):
                old = np.sum(self.z[j,k]**2)
                new = np.sum((self.z[j,k]-mu)**2)
                ratio = np.exp(.5*(old-new))
                terms.append(min(ratio*signals[j,k],np.clip(ratio,.8,1.2)*signals[j,k]))
        self.assertAlmostEqual(value,float(np.mean(terms)))
        numerical = []
        for delta in 1.e-6*np.eye(2):
            f = lambda u:objective(self.z,signals,u)[0]
            numerical.append((f(mu+delta)-f(mu-delta))/2.e-6)
        np.testing.assert_allclose(gradient,numerical,atol=1.e-8)

    def test_matching_outcomes_yield_zero_update(self):
        good = np.arange(8.)[:,None]*np.ones(2)
        q,trace = optimize(self.z,good)
        np.testing.assert_array_equal(q,np.zeros(2))
        self.assertEqual(len(trace),EPOCHS+1)
        bad = self.z.copy()
        bad[3,1] += .1
        with self.assertRaises(ValueError):
            optimize(bad,good)

    def test_improvement_bound_and_sign_symmetry(self):
        rewards = 5.*self.z[:,:,0]
        x, records = optimize(self.z,rewards)
        self.assertTrue(any(t['active_clips'] > 0 for t in records))
        self.assertGreater(records[-1]['objective'],records[0]['objective'])
        self.assertTrue(all(t['kl'] <= .125+1.e-10 for t in records))
        self.assertLessEqual(np.linalg.norm(x),RADIUS+1.e-10)
        reverse,_ = optimize(self.z[:,::-1],rewards[:,::-1])
        np.testing.assert_allclose(x,reverse,atol=1.e-9)

    def test_failures_and_held_out_rejection(self):
        pos = [example(i) for i in range(8)]
        neg = [example(i,1000.,False) for i in range(8)]
        for v in neg:
            v['exit_ok'] = False
        info = update(self.directions,pos,neg,8.)
        self.assertEqual(info['passed'],8)
        self.assertEqual(info['kg'][0],[800.,0.])
        self.assertEqual(info['charged_s'][0],[102.,155.])
        for v in (pos,neg):
            v[4]['spec']['medium'] = 'wet'
        with self.assertRaises(ValueError):
            update(self.directions,pos,neg,8.)


if __name__ == '__main__':
    unittest.main()
