import unittest

import numpy as np

from v3_cycle_design import allocation as design
from v3_cycle_repeat import LABELS, allocation, first, stats


class RepeatTests(unittest.TestCase):
    def test_one_repeat_per_unseen_cell_per_actor(self):
        plan = design()
        assignment = allocation(plan)
        seq = assignment['sequence']
        self.assertEqual(len(seq), 48)
        self.assertEqual(seq, allocation(plan)['sequence'])
        self.assertEqual(set(assignment['planned']), set(plan['groups']['unseen']))
        self.assertEqual(sorted(seq), sorted([k,a] for k in plan['groups']['unseen'] for a in LABELS))
        for k in range(0, len(seq), 2):
            self.assertEqual(seq[k][0], seq[k+1][0])
            self.assertNotEqual(seq[k][1], seq[k+1][1])

    def test_equal_prefix_different_lengths(self):
        a = np.arange(6.).reshape(3,2)
        b = a[:-1].copy()
        self.assertEqual(first(a,b,5), dict(first_different=None, first_missing=10, identical=False))
        self.assertTrue(first(a,a,1)['identical'])
        b[1,1] += .000001
        self.assertEqual(first(a,b,5)['first_different'], 5)
        self.assertEqual(first(a,b,1)['first_different'], 1)

    def test_receipt_missing_and_no_process_credit(self):
        yes = dict(identical=True)
        r = dict(exact_raw=True, timelines={'cmd':yes, 'action':yes},
                 measured_delta_kg=None, scored_outcome_changed=True)
        v = stats({'a':r})
        self.assertEqual(v['flips'], 1)
        self.assertIsNone(v['mean_abs_kg'])
        v = stats({'a':r, 'b':dict(r, measured_delta_kg=-3.)})
        self.assertEqual((v['n'],v['measured_pairs'],v['mean_abs_kg']), (2,1,3.))


if __name__ == '__main__':
    unittest.main()
