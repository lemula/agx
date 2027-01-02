import unittest
import numpy as np

from v3_cycle_mass_head import (ALPHA, D_INITIAL, endpoints, goal_value, paired_features,
                                regression_report, ridge, shift_match, windows)


class Trunk:
    def reset(self):
        self.hidden = np.zeros(3)

    def scores(self, x):
        self.hidden = .5*self.hidden+x[:3]


class MassReadoutTest(unittest.TestCase):
    def test_causal_replay_resets_and_ignores_post_withdrawal(self):
        x = np.zeros((49, 160))
        x[:, 0] = np.arange(49)
        x[15:44, 120] = 1.
        models = [Trunk(), Trunk()]
        a, advance, pre = paired_features(x, models, 51, 197)
        self.assertEqual(a.shape, (2, 25, 3))
        self.assertEqual(pre.shape, (2, 3))
        x[40:, :3] += 1.
        other, _, baseline = paired_features(x, models, 51, 197)
        np.testing.assert_array_equal(a, other)
        np.testing.assert_array_equal(pre, baseline)
        x[29, 0] += 2.
        changed, _, _ = paired_features(x, models, 51, 197)
        np.testing.assert_array_equal(changed[:, :14], a[:, :14])
        self.assertEqual(changed[0, 14, 0]-a[0, 14, 0], 2.)
        self.assertEqual(len(advance), 25)

    def test_weight_disclosure_and_gap_fail_closed(self):
        for k in (118, 119, 120):
            x = np.zeros((49, 160))
            x[15:44, 120] = 1.
            x[23, k] = 1.-x[23, k]
            with self.assertRaises(ValueError):
                paired_features(x, [Trunk()], 51, 197)

    def test_equal_per_cycle_not_per_decision(self):
        x = np.array([[1., 2.], [2., 4.], [2., 3.], [5., 6.]])
        y = np.array([600., 700., 850.])
        keep = np.array([True, True, True])
        w, b = ridge(x, y, np.array([0, 1, 1, 2]), keep)
        copies = np.array([8, 1, 1, 2])
        v, c = ridge(np.repeat(x, copies, axis=0), y, np.repeat([0, 1, 1, 2], copies), keep)
        np.testing.assert_allclose(w, v)
        self.assertAlmostEqual(b, c)

    def test_group_fold_isolation(self):
        batches = np.repeat(np.arange(3, 9), 2)
        y = np.arange(12.)+700.
        height = np.arange(12.)*.002+.95
        length = np.full(12, 25)
        x = np.random.default_rng(21).normal(size=(300, 4))
        advance = np.tile(np.linspace(0., 1., 25), 12)
        def calc(y):
            return regression_report(x, y, length, advance, batches, x[::25], height)[2]
        base = calc(y)
        y[:2] += 1000.
        later = calc(y)
        for key in ('predicted_060', 'predicted_last', 'reference', 'pre_contact', 'height_only'):
            np.testing.assert_array_equal(base[key][:2], later[key][:2])

    def test_shift_match_and_separate_timing_windows(self):
        length = np.array([24, 40, 27])
        x = np.linspace(2., 3., length.sum())
        target = goal_value(x+np.cos(x)+.75)
        correction = shift_match(x, target, length)
        current = windows(target, length)
        uniform = windows(goal_value(x+correction), length)
        self.assertAlmostEqual(uniform['tail'].mean(), current['tail'].mean(), places=12)
        self.assertGreater(abs(uniform['tail']-current['tail']).max(), .0001)
        for j, seq in enumerate(np.split(target, np.cumsum(length)[:-1])):
            vals = []
            prev = D_INITIAL
            for y in seq:
                prev = (1.-ALPHA)*prev+ALPHA*y
                vals.append(prev)
            for key, v in [('half', vals[10]), ('second', vals[20]), ('tail', np.mean(vals[-10:]))]:
                self.assertAlmostEqual(v, current[key][j])
            self.assertAlmostEqual(prev, endpoints(target, length, D_INITIAL)[j])

    def test_constant_bias_recovered(self):
        x = np.linspace(.1, 3., 51)
        self.assertAlmostEqual(shift_match(x, goal_value(x+.37), np.array([23,28])), .37, places=10)
        with self.assertRaises(ValueError):
            windows(x, np.array([20,31]))


if __name__ == '__main__':
    unittest.main()
