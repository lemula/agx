import unittest

import numpy as np

from v3_cycle_return_drift import candidates, coverage, grade, terminal
from shantui_yard.v3_observation import NAMES, SCALES


class ReturnDriftTest(unittest.TestCase):
    def samples(self):
        x = np.zeros((14, 160))
        x[:, [75, 115, 126, 150, 152]] = 1.
        x[:, 69] = -1.
        x[:, 112] = np.arange(len(x))*.001/30.
        return x

    def test_shadow_channels_and_causality(self):
        indexes = [68, 69, 75, 76, 77, 122, 126, 150, 152]
        self.assertEqual([NAMES[i] for i in indexes], ['remaining_m', 'gear', 'path_valid',
                         'speed_mps', 'wheel_mps', 'exec_lag_1_speed', 'exec_lag_1_valid',
                         'localization_valid', 'velocity_valid'])
        np.testing.assert_allclose(SCALES[indexes], [30, 1, 1, 1.5, 1.5, 2, 1, 1, 1])
        x = self.samples()
        idx, d = candidates(x)
        np.testing.assert_array_equal(idx, np.arange(6, 14))
        np.testing.assert_allclose(d, 6.)
        later = x.copy()
        later[7:, 112:114] = .1
        self.assertEqual(candidates(later)[1][0], d[0])
        self.assertEqual(len(candidates(x[:6])[0]), 0)

    def test_invalid_sample_breaks_the_entire_window(self):
        for axis in (75, 69, 126, 150, 152):
            x = self.samples()
            x[6, axis] = 0.
            np.testing.assert_array_equal(candidates(x)[0], [13])

    def test_wheel_command_and_estimate_are_separate_vetoes(self):
        for axis in (76, 77, 122):
            for sign in (1., -1.):
                x = self.samples()
                x[6, axis] = sign*.0051/SCALES[axis]
                np.testing.assert_array_equal(candidates(x)[0], [13])
        x = self.samples()
        x[:, 68] = .0012/30.
        self.assertEqual(len(candidates(x)[1]), 0)

    def test_empty_and_discordant_windows(self):
        self.assertEqual(grade([]), {'windows': 0})
        a = grade([(30, 5., 4.), (35, 4., 5.), (45, 6., 7.)])
        self.assertEqual((a['above'], a['physical'], a['both']), (2, 2, 1))
        self.assertEqual((a['first_signal'], a['first_physical'], a['error_mm']), (30, 35, 1.))
        with self.assertRaises(ValueError):
            grade([(35, 2., 4.), (35, 3., 2.)])

    def test_distance_and_hinge_causes_are_distinct(self):
        frame = dict(cmd=dict(reason='Travel overshoot or excessive hinge', hold=True),
                     tick=450, stage_pre='ReturnPark', obs=dict(x=.20, y=0., gamma=.1, speed=0.),
                     path_pre=dict(goal=[0., 0.], length=1., s=1.))
        truth = dict(tick='450', x='.19', y='0')
        exe = dict(tick='450', speed='-.1', wheel_speed='0.', accepted='0')
        d = terminal(frame, truth, exe)
        self.assertTrue(d['beyond'] and not d['hinge'])
        self.assertAlmostEqual(d['truth_mm'], 190.)
        frame['obs'].update(x=.04, gamma=-.415)
        d = terminal(frame, truth, exe)
        self.assertTrue(d['hinge'] and not d['beyond'])
        frame['cmd']['reason'] = 'Unrelated'
        self.assertIsNone(terminal(frame, truth, exe))

    def test_sensor_rejection_only_allows_one_missing_terminal_observation(self):
        r = dict(passed=False, physical=dict(final='Fault'), reason='sensor frame rejected')
        self.assertFalse(coverage(15, 15, [0, 5, 10], r))
        self.assertTrue(coverage(15, 16, [0, 5, 10, 15], r))
        for n, ticks in [(14, [0, 5, 10]), (15, [0, 5, 10, 15]), (16, [0, 5, 10])]:
            with self.assertRaises(ValueError):
                coverage(15, n, ticks, r)
        with self.assertRaises(ValueError):
            coverage(15, 15, [0, 5, 10], dict(r, passed=True))


if __name__ == '__main__':
    unittest.main()
