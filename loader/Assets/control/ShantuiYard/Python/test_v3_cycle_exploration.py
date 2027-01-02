import copy
import unittest

import numpy as np

from v3_cycle_exploration import sampled_shift
from v3_cycle_factor import first_shift


class ExplorationTest(unittest.TestCase):
    def setUp(self):
        self.a = dict(identity=('cal', 'policy1', 127), scene=('source', 115),
                      obs=np.zeros((4,160)), cmd=np.zeros((20,4)),
                      action=np.zeros((4,4)), grid=np.ones(9))
        self.b = copy.deepcopy(self.a)
        self.b['identity'] = ('cal','policy2',127)
        self.b['action'][1,0] = .04
        self.b['cmd'][6,0] = .01

    def test_sampled_match_does_not_relax_mean_arm(self):
        x = sampled_shift(self.a,self.b,sample=127)
        self.assertEqual((x['speed_first'],x['action_tick'],x['command_tick']),(True,5,6))
        with self.assertRaises(ValueError):
            first_shift(self.a,self.b)

    def test_later_difference_allowed_but_current_observation_matters(self):
        self.b['obs'][2,0] = 1.
        self.assertTrue(sampled_shift(self.a,self.b,sample=127)['matched'])
        self.b['obs'][1,0] = 1.
        self.assertFalse(sampled_shift(self.a,self.b,sample=127)['matched'])

    def test_requires_positive_exact_same_noise_and_same_scene(self):
        for sample in (-1,0,9,None):
            with self.assertRaises(ValueError):
                sampled_shift(self.a,self.b,sample=sample)
        self.b['scene'] = ('source', 116)
        with self.assertRaises(ValueError):
            sampled_shift(self.a,self.b,sample=127)

    def test_other_axis_earlier_receipt_or_missing_receipt(self):
        self.b['action'][1,3] = .1
        self.assertFalse(sampled_shift(self.a,self.b,sample=127)['speed_first'])
        self.b['action'][1,3] = 0.
        self.b['cmd'][4,1] = .01
        self.assertFalse(sampled_shift(self.a,self.b,sample=127)['matched'])
        self.b['cmd'][:] = 0.
        self.assertFalse(sampled_shift(self.a,self.b,sample=127)['speed_first'])
