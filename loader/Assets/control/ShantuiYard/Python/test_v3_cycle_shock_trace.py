import copy
import unittest

import numpy as np

from v3_cycle_shock_trace import chronology


class ShockChronology(unittest.TestCase):
    def setUp(self):
        self.a = dict(scene=('S',), identity=('fit','a',-1), grid=np.ones(9),
                      force=np.zeros((130, 3)), pose=np.ones((130, 5)), cmd=np.ones((129, 4)),
                      action=np.ones((26, 4)), obs=np.ones((26, 160)))
        self.b = copy.deepcopy(self.a)
        self.b['identity'] = ('fit', 'b', -1)
        self.b['action'][2, 0] = .4
        self.b['cmd'][12, 0] = .8
        self.b['pose'][14:, 1] = .96
        self.mass = [dict(weigh_tick=6, estimate_kg=700., minimum_bucket_kg=747.,
                          payload_kg=788.) for _ in range(2)]

    def evaluate(self, peak=25):
        return chronology(self.a, self.b, self.mass, peak)

    def test_measured_after_receipt_before_peak(self):
        r = self.evaluate()
        self.assertEqual(r['start'], 13)
        self.assertEqual(r['observed'], 14)
        self.assertTrue(r['response'])
        self.assertFalse(self.evaluate(14)['response'])
        self.assertFalse(self.evaluate(12)['before_peak'])
        self.assertIsNone(self.evaluate(13)['max_drop_mps'])
        self.assertIsNone(self.evaluate(None)['observed'])

    def test_receipt_time_precedes_motion(self):
        self.b['pose'][12, 1] = .95
        self.assertFalse(self.evaluate()['isolated'])
        self.b['pose'][12, 1] = 1.
        self.b['force'][4, 0] = .005
        self.assertFalse(self.evaluate()['isolated'])

    def test_equal_weight_and_receipt_axis(self):
        self.mass[1]['payload_kg'] += .001
        self.assertFalse(self.evaluate()['isolated'])
        self.mass[1] = self.mass[0].copy()
        self.b['cmd'][12, 1] += .0001
        self.assertFalse(self.evaluate()['isolated'])
        self.b['cmd'][12] = self.a['cmd'][12]
        self.b['cmd'][15, 0] = .8
        self.assertFalse(self.evaluate()['isolated'])

    def test_delayed_and_subthreshold_response(self):
        self.b['pose'][13:, 1] = .992
        self.b['pose'][113, 1] = .8
        self.assertFalse(self.evaluate(121)['response'])
        self.b['pose'][112, 1] = .98
        self.assertEqual(self.evaluate(121)['observed'], 112)

    def test_reversal_and_identical_controls(self):
        for a in (self.a, self.b):
            a['action'][:, 0] *= -1.
            a['pose'][:, 1] *= -1.
            a['cmd'][:, 0] *= -1.
        self.assertTrue(self.evaluate()['response'])
        self.b = copy.deepcopy(self.a)
        r = self.evaluate()
        self.assertFalse(r['isolated'])
        self.assertIsNone(r['accepted_mps'])


if __name__ == '__main__':
    unittest.main()
