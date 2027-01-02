import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec('torch'):
    import torch
    from v3_cycle_horizon import HYPER, counterfactual, normalized
    from v3_cycle_horizon_panel import gate


@unittest.skipUnless(importlib.util.find_spec('torch'), 'offline Torch not installed')
class Horizon(unittest.TestCase):
    def test_separate_advantages_same_labels(self):
        y = np.zeros((1501, 2))
        y[-1, 0] = 1.
        a, b, labels = counterfactual(y, np.zeros_like(y), .99)
        self.assertAlmostEqual(a[0], .995**1500, places=13)
        np.testing.assert_array_equal(b, np.ones(len(y)))
        np.testing.assert_array_equal(b, labels[:, 0])
        self.assertAlmostEqual(HYPER['gae'], .995)

    def test_value_cancellation(self):
        rng = np.random.default_rng(34)
        y = rng.normal(size=(2301, 2))
        v = rng.normal(size=y.shape)
        _, b, target = counterfactual(y, v, .89)
        np.testing.assert_allclose(b, (target-v) @ np.array([1., -.89]), atol=1.e-11)
        newer = v.copy()
        newer[1:] += 3.
        a2, b2, target2 = counterfactual(y, newer, .89)
        self.assertAlmostEqual(b2[0], b[0], places=10)
        np.testing.assert_array_equal(target, target2)
        self.assertGreater(np.linalg.norm(a2-b2), .1)

    def test_mask_ignores_inactive_decisions(self):
        e = dict(mask=torch.tensor([[1, 0, 0, 0], [0, 0, 0, 0]]))
        a, moments = normalized([e, e], [np.array([-1., 50.]), np.array([1., 50.])])
        self.assertEqual(moments, [0., 1.])
        self.assertEqual(a[0][0], -1.)
        self.assertRaises(ValueError, normalized, [e], [np.array([0., 1.])])
        self.assertRaises(ValueError, normalized, [e], [])

    def test_original_gate(self):
        sample = lambda n: {j:dict(course_pass=j < n) for j in range(8)}
        self.assertTrue(gate(sample(7), .8)['advance'])
        self.assertFalse(gate(sample(6), .8)['advance'])
        self.assertRaises(ValueError, gate, sample(8), .75)
        self.assertRaises(ValueError, gate, {1:dict(course_pass=True)}, .8)
