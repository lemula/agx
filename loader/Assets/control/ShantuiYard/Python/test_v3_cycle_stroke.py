import unittest

import numpy as np

from v3_cycle_stroke import deviation, stats


class LoadedPosture(unittest.TestCase):
    def sample(self):
        return deviation(np.arange(8, 13), np.array([.069, .069, .067, .067, .069]),
                         np.array([.071, .070, .070, .070, .071]), .070,
                         np.array([False, True, True, False, False]))

    def test_previous_not_current_and_first_peak(self):
        w = self.sample()
        self.assertEqual(w['tick'], 10)
        self.assertAlmostEqual(w['signed_mm'], -3.)
        self.assertAlmostEqual(w['command_at_peak_mm'], 0.)
        self.assertAlmostEqual(w['following_at_peak_mm'], -3.)
        self.assertAlmostEqual(w['command_max_mm'], 1.)
        self.assertEqual(w['longest_over_ticks'], 2)
        self.assertTrue(w['peak_limited'])
        self.assertEqual(w['over_command_ticks'], 0)

    def test_cross_term_is_not_dropped(self):
        case = dict(steps=5, passed=False, lift=self.sample(), actor='a', template='x')
        v = stats([case, dict(steps=0, passed=False)], 'lift')
        self.assertEqual((v['n'], v['observed'], v['over']), (2, 1, 1))
        self.assertLess(v['twice_cross_mm2'], 0.)
        self.assertAlmostEqual(v['actual_rmse_mm']**2, v['command_rmse_mm']**2+
                               v['following_rmse_mm']**2+v['twice_cross_mm2'])

    def test_empty_group_has_no_zero_peak(self):
        r = stats([dict(steps=0, passed=False)], 'curl')
        self.assertEqual(r['observed'], 0)
        self.assertNotIn('max_peak', r)

    def test_limit_after_peak(self):
        d = deviation(np.arange(1, 4), np.array([0., .001, .001]),
                      np.zeros(3), .0025, np.array([False, False, True]))
        self.assertIsNone(d['since_limit_ticks'])
        self.assertEqual(d['limited_ticks'], 1)

    def test_gaps_and_nan(self):
        w = np.ones(3)
        self.assertRaises(ValueError, deviation, np.array([4, 6, 7]), w, w, 0., w.astype(bool))
        self.assertRaises(ValueError, deviation, np.arange(1, 4), w, w*float('nan'), 0., w.astype(bool))
