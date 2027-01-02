import copy
import unittest

import numpy as np

from v3_cycle_episode_search import update
from v3_cycle_exit_credit import alternative, outcomes, selection


def example(i, sign=0):
    medium = ('sand', 'rock')[i % 2]
    return dict(passed=True, exit_ok=True, spec=dict(seed=i, medium=medium, sample=None,
                goal=None, disable=''), scope='full', kg=757.+sign*i, seconds=86.+i,
                physical={'pass':True,'kg':757.+sign*i,'errors':{}},
                ticks=100*(86+i), drive={'combined_outside':2})


class CreditSensitivity(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(27406)
        self.z = rng.standard_normal((8, 2))
        self.pos = [example(i, 1) for i in range(8)]
        self.neg = [example(i, -1) for i in range(8)]
        self.physical = update(self.z, self.pos, self.neg, 8.729536)
        self.pos[6]['passed'] = self.pos[6]['exit_ok'] = False
        self.strict = update(self.z, self.pos, self.neg, 8.729536)

    def test_only_one_training_utility_differs(self):
        strict = copy.deepcopy(self.strict)
        r = alternative(strict, self.z, (6, 0), self.pos[6]['kg'], self.pos[6]['seconds'])
        self.assertEqual(strict, self.strict)
        for label, original in [('strict', self.strict), ('receipt', self.physical)]:
            self.assertTrue(all(original[k] == v for k, v in r['fits'][label].items()))
        self.assertGreater(r['angle_deg'], 0.)

    def test_forbid_changing_passed_cost_or_numerical_history(self):
        for idx, m, t in [((6,1), 760., 95.), ((6,0), 0., 95.), ((6,0), 765., 155.),
                          ((6,0), float('nan'), 94.)]:
            with self.assertRaises(ValueError):
                alternative(self.strict, self.z, idx, m, t)
        self.strict['means'][1] += 1.e-15
        with self.assertRaises(ValueError):
            alternative(self.strict, self.z, (6,0), 760., 95.)

    def test_gate_keeps_original_comparison(self):
        self.assertTrue(selection(['521'], '521', 7))
        self.assertFalse(selection(['417'], '521', 8))
        self.assertFalse(selection(['521'], '521', 6))
        with self.assertRaises(ValueError):
            selection(['521'], '521', 9)

    def test_test_shutdown_charged_to_new_arm(self):
        rows, clusters = {}, {}
        for j in range(6):
            for medium in ('wet', 'lime', 'dirt'):
                key = str(j)+medium
                rows[key] = example(j)
                rows[key]['spec']['medium'] = medium
                clusters[key] = j
        groups = dict(strict=rows, receipt=copy.deepcopy(rows))
        self.assertEqual(outcomes(groups, clusters)['paired']['ci95'], [0., 0.])
        groups['receipt']['2wet'].update(exit_ok=False, passed=False)
        q = outcomes(groups, clusters)
        self.assertEqual(q['paired']['transitions']['10'], 1)
        self.assertEqual(q['metrics']['receipt']['abnormal'], 1)
        self.assertEqual(q['metrics']['receipt']['seconds']-q['metrics']['strict']['seconds'], 155.-88.)
        self.assertLess(q['paired']['point_tph'], 0.)
        self.assertEqual(q['paired']['ci95'][1], 0.)
        with self.assertRaises(ValueError):
            outcomes(groups, dict(clusters, other=0))
        groups['receipt'].pop('2wet')
        with self.assertRaises(ValueError):
            outcomes(groups)


if __name__ == '__main__':
    unittest.main()
