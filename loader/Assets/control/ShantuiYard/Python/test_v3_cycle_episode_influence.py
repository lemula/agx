import copy
import unittest

import numpy as np

from v3_cycle_episode_influence import analyze, compare, refit
from v3_cycle_episode_search import advantages, optimize


class SignedPairs(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(476)
        self.x = rng.standard_normal((8, 2))
        self.m = rng.uniform(680., 900., (8, 2))
        self.t = rng.uniform(90., 126., (8, 2))

    def evidence(self):
        utility, base, adv = advantages(self.m, self.t, 7.25)
        mu, trace = optimize(np.stack([self.x, -self.x], axis=1), adv)
        return dict(kg=self.m.tolist(), charged_s=self.t.tolist(), price_kg_s=7.25,
                    trajectory=trace, means=mu.tolist())

    def test_original_reproduced_and_each_pair_removed(self):
        self.m[2, 0], self.t[2, 0] = 0., 155.
        u = self.evidence()
        result = analyze(self.x, u)
        self.assertEqual(result['only_one_pass'], 1)
        self.assertEqual(result['defined_angles'], 8)
        self.assertAlmostEqual(sum(r['fraction'] for r in result['rows']), 1.)
        for r in result['rows']:
            i = r['pair']
            self.assertEqual(r['passes'], 1 if i == 2 else 2)
            np.testing.assert_allclose(np.add(r['mass'], r['time']), r['contribution'])
            self.assertLessEqual(np.linalg.norm(r['without']), .5 + 1.e-12)
            rest = [j for j in range(8) if j != i]
            np.testing.assert_allclose(r['without'], refit(self.x[rest], (self.m - 7.25*self.t)[rest]))

    def test_relabeling_signs_does_not_change_results(self):
        a = analyze(self.x, self.evidence())
        self.x *= -1.
        self.m, self.t = self.m[:, ::-1], self.t[:, ::-1]
        b = analyze(self.x, self.evidence())
        compare(a, b)

    def test_no_gradient_is_not_agreement(self):
        self.t.fill(100.)
        self.m.fill(745.)
        r = analyze(self.x, self.evidence())
        self.assertEqual(r['defined_angles'], 0)
        self.assertIsNone(r['worst_angle_deg'])
        self.assertIsNone(r['largest_fraction'])
        self.assertEqual(r['sign_flips'], [0, 0])

    def test_single_failure_drives_initial_gradient(self):
        self.t.fill(100.)
        self.m.fill(745.)
        self.t[7, 1], self.m[7, 1] = 155., 0.
        r = analyze(self.x, self.evidence())
        self.assertAlmostEqual(r['rows'][7]['fraction'], 1.)
        self.assertEqual(r['rows'][7]['without'], [0., 0.])
        self.assertIsNone(r['rows'][7]['angle_deg'])

    def test_protect_accounting_and_numerical_receipt(self):
        u = self.evidence()
        for key, value in [('kg', 0.), ('charged_s', 155.), ('kg', float('nan'))]:
            changed = copy.deepcopy(u)
            changed[key][2][1] = value
            with self.assertRaises(ValueError):
                analyze(self.x, changed)
        u['means'][0] += .00001
        with self.assertRaises(ValueError):
            analyze(self.x, u)
        with self.assertRaises(ValueError):
            compare({'value': 1.}, {'value': True})
        with self.assertRaises(ValueError):
            refit(self.x[:6], self.m[:6])


if __name__ == '__main__':
    unittest.main()
