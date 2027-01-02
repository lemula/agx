"""A motion spike and an out-of-range proposal have different diagnostics."""
import unittest

import numpy as np

from v3_cycle_discharge import quantify, CURL_FORCE


class Discharge(unittest.TestCase):
    def test_stroke_slew_and_tracking_have_no_intersection(self):
        r = quantify(np.arange(8520, 8523), np.array([-.139844,-.14719,-.156028822]),
                     np.array([-.139795,-.139805,-.139815435]), np.array([24768.,CURL_FORCE,27607.]),
                     np.array([True, True, False]))
        self.assertAlmostEqual(r['max_abs_error_mm'], 16.213387)
        self.assertAlmostEqual(r['max_gap_mm'], 1.063387)
        self.assertEqual(r['first_conflict_tick'], 8522)
        self.assertEqual(r['conflict_accepted'], 0)
        self.assertEqual(r['below_command_range'], 1)
        self.assertEqual(r['force_limit_steps'], 1)
        self.assertTrue(r['limit_previous_20ms'] and r['terminal_hold'])

    def test_measurement_alone_does_not_establish_a_conflict(self):
        r = quantify(np.arange(3), np.full(3, -.152), np.full(3, -.14), np.zeros(3), np.ones(3, bool))
        self.assertEqual(r['below_command_range'], 3)
        self.assertEqual(r['infeasible_steps'], 0)
        self.assertIsNone(r['first_conflict_tick'])
        self.assertFalse(r['terminal_hold'])

    def test_missing_frame_or_early_hold_is_not_an_observation(self):
        for ticks,ack in [(np.array([1,3]),[True,True]), (np.arange(2),[False,True])]:
            with self.assertRaises(ValueError):
                quantify(ticks,np.zeros(2),np.zeros(2),np.zeros(2),np.array(ack))


if __name__=='__main__':
    unittest.main()
