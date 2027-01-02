import unittest

import numpy as np

from v3_cycle_cruise import decompose, fully_active, longest
from shantui_yard.v3_cycle_actor import head
from shantui_yard.v3_rl_actor import INITIAL, TURN
from shantui_yard.v3_observation import SCALES, NAMES


class CruiseTest(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((8,160))
        self.x[:,[69,70,71,75,119,126]] = 1.
        self.x[:,68] = .35
        self.rise = np.zeros(8)
        self.score = np.zeros(8)
        self.params = dict(slowdown=np.array([.25,.32]), log_gain=np.log(INITIAL.astype(float)),
                           log_turn=np.log(TURN.astype(float)), work_log=np.zeros(12),
                           equilibrium_mm=np.zeros(2))

    def values(self):
        return decompose(self.x,self.score,self.rise,self.params)

    def test_uses_measured_speed_and_valid_receipt_scale(self):
        self.assertEqual((NAMES[76], SCALES[76], SCALES[122]), ('speed_mps',1.5,2.))
        self.x[:,122] = .16
        self.x[:,126] = 0.
        self.assertLessEqual(np.max(self.values()['proposed']),.09)
        self.x[:,126] = 1.
        self.assertGreater(np.min(self.values()['proposed']),.32)

    def test_denominator_is_even_and_masked_preview(self):
        self.x[:,12] = .4
        self.assertTrue(np.all(self.values()['divisor']==1.))
        self.x[:,15] = 1.
        a = self.values()
        self.x[:,12] *= -1.
        b = self.values()
        np.testing.assert_allclose(a['divisor'],b['divisor'])
        np.testing.assert_allclose(a['terms'],-b['terms'])
        self.assertTrue(np.all(a['divisor']>10.))
        np.testing.assert_allclose(a['divisor']*a['target'],a['reduced'])

    def test_latent_mean_parity_including_curve_shock_and_distance(self):
        rng = np.random.default_rng(4123)
        for _ in range(10):
            self.x[:,[4,12,28,64,65,67,68,122]] = rng.uniform(-.48,.6,(8,8))
            self.x[:,15] = rng.integers(0,2,8)
            self.x[:,70] = rng.uniform(.61,1.,8)
            self.rise = rng.uniform(0.,1.,8)
            scores = rng.normal(size=(8,4))
            self.score = scores[:,0]
            reference = head(self.x,scores,np.ones(8),self.rise,self.params)
            np.testing.assert_allclose(self.values()['proposed'],2.*np.tanh(reference[:,0]),atol=1.e-12)

    def test_reject_no_weight_partial_head_reverse_and_bad_shock(self):
        for j in [69,70,71,75,119]:
            self.x[0,j] = 0.
            self.assertFalse(fully_active(self.x)[0])
            with self.assertRaises(ValueError):
                self.values()
            self.x[0,j] = 1.
        self.rise[1] = 1.1
        with self.assertRaises(ValueError):
            self.values()

    def test_disjoint_runs(self):
        ticks = np.array([5,10,15,20,35,40,45,50])
        self.assertEqual(longest(ticks,ticks>0),4)
        self.assertEqual(longest(ticks,ticks<0),0)
        self.assertEqual(longest(ticks,~np.isin(ticks,[10,40])),2)
