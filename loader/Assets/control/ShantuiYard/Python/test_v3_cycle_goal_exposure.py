import unittest

from v3_cycle_goal_exposure import MODES, compare, stop_window


class GoalExposure(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(seed='417', key=k, mode=m, passed=True, ticks=20 if k=='a' else 80,
                     locked=0, upper_only=0, lower_only=3, overlap=0, lower_locked=0,
                     corrected=3, steering=3, motor=0, corrections=[[4,7]], steering_runs=[[4,7]],
                     stages={'EnterDock':3}, steering_stages={'EnterDock':3})
                     for m in MODES for k in ('a','b')]

    def test_common_support_and_pooled_denominators(self):
        self.rows[0]['passed'] = False
        x = compare(self.rows, ['417'], ['a','b'])
        self.assertEqual((x['n'], x['common']), (2, 1))
        for m in MODES:
            self.assertEqual(x['assigned'][m]['per10k'], 600.)
            self.assertEqual(x['successes'][m]['per10k'], 375.)
            self.assertEqual(x['successes'][m]['worst_subject'], ['417','b'])

    def test_empty_support_is_not_zero(self):
        self.rows[-2]['passed'] = self.rows[-1]['passed'] = False
        x = compare(self.rows, ['417'], ['a','b'])
        self.assertIsNone(x['successes'])
        self.assertEqual(x['assigned']['updated']['passed'], 0)
        self.assertIsNone(compare([], [], ['a'])['assigned'])

    def test_no_duplicate_or_omitted_arms(self):
        for row in (self.rows[:-1], self.rows+self.rows[:1], self.rows[1:]+self.rows[-1:]):
            with self.assertRaises(ValueError):
                compare(row, ['417'], ['a','b'])


class DischargeWindow(unittest.TestCase):
    def setUp(self):
        self.rows = [dict(tick=k, obs=dict(speed=.001, x=8.69, y=-7.8, yaw=.002)) for k in range(35)]
        self.exe = [dict(speed=.001, wheel_speed=.001) for _ in self.rows]

    def test_two_missing_native_samples_are_a_failure(self):
        self.exe[4]['speed'] = .0282
        self.exe[5]['speed'] = .025
        out = stop_window(self.rows, self.exe, 29)
        self.assertTrue(out['observation_ok'])
        self.assertFalse(out['stop_ok'])
        self.assertEqual(out['failed_ticks'], [4,5])
        self.assertEqual(out['extra_samples'], 2)
        self.assertEqual(out['next_stop_offset'], 2)

    def test_native_window_uses_last_26_samples_only(self):
        self.exe[3]['wheel_speed'] = .035
        self.assertTrue(stop_window(self.rows, self.exe, 29)['stop_ok'])
        self.exe[29]['wheel_speed'] = -.035
        out = stop_window(self.rows, self.exe, 29)
        self.assertEqual(out['extra_samples'], 26)
        self.assertIsNone(out['next_stop_offset'])

    def test_drift_and_truncation_retained(self):
        self.rows[0]['obs']['y'] += .006
        out = stop_window(self.rows, self.exe, 29)
        self.assertFalse(out['observation_ok'])
        self.assertTrue(out['native_ok'])
        with self.assertRaises(ValueError):
            stop_window(self.rows, self.exe, 28)
        self.exe[29]['speed'] = float('nan')
        with self.assertRaises(ValueError):
            stop_window(self.rows, self.exe, 29)


if __name__ == '__main__':
    unittest.main()
