from copy import deepcopy
from unittest import TestCase

import numpy as np

from v3_cycle_conditional_trace import qualify


class ConditionalReceiptTests(TestCase):
    def setUp(self):
        self.x = dict(obs=np.zeros((7,160)),action=np.zeros((7,4)),
                      cmd=np.zeros((35,4)),force=np.zeros((36,1)),pose=np.zeros((36,5)),
                      grid=[1.,1.],identity=('a','b',-1),scene='g4')
        self.x['obs'][2:,119] = 1.
        self.y = deepcopy(self.x)
        self.y['action'][3,1] = .005
        self.y['cmd'][16,1] = .001
        self.base = dict(weigh=8,estimate=699.,minimum=725.,mean=793.)

    def good(self):
        return qualify(self.x,self.y,self.base,self.base)['strict']

    def test_receipt_within_hold_interval(self):
        self.assertTrue(self.good())
        self.y['cmd'][16,1] = 0.
        self.y['cmd'][20,1] = .001
        self.assertFalse(self.good())

    def test_speed_difference_is_not_steering(self):
        self.y['cmd'][16,:2] = [.002,0.]
        self.assertFalse(self.good())
        self.y['force'][4,0] = 1.1
        self.assertFalse(self.good())

    def test_native_change_at_decision_is_not_equivalent(self):
        self.y['pose'][15,2] = 1.e-12
        self.assertFalse(self.good())
        self.y['pose'][15,2] = 0.
        self.y['force'][15,0] = 9.
        self.assertFalse(self.good())
        self.y['force'][15,0] = 0.
        self.y['force'][16,0] = 9.
        self.assertTrue(self.good())

    def test_requires_loaded_observation_and_equal_mass(self):
        r = qualify(self.x,self.y,self.base,dict(self.base,minimum=708.))
        self.assertFalse(r['strict'])
        for data in (self.x,self.y):
            data['obs'][3,119] = 0.
        self.assertFalse(self.good())
