import unittest

import numpy as np

from v3_cycle_saturation import timing, triggers, overview


class SaturationTimingTest(unittest.TestCase):
    def test_causal_pulse_persistence_and_bend(self):
        x = np.zeros((26,160),np.float32)
        x[:,[69,119,152,154]] = 1.
        x[:,4] = .9
        x[3,92:94] = .014
        x[3,77] = .20
        x[7,69] = -1.
        saved = np.zeros(26)
        saved[3:23] = 1.
        signal, gate = triggers(x,saved)
        self.assertEqual(np.flatnonzero(signal).tolist(),[3])
        self.assertEqual(np.flatnonzero(gate).tolist(),[k for k in range(3,23) if k!=7])
        np.testing.assert_array_equal(triggers(x[:22],saved[:22])[1],gate[:22])
        with self.assertRaises(ValueError):
            triggers(x,np.roll(saved,1))

    def test_matching_timestamps_excludes_same_tick(self):
        ticks = np.arange(500,625,5)
        gate = np.zeros(len(ticks))
        gate[-1] = 1.
        self.assertIsNone(timing(ticks,gate,620)['first_nearby'])
        gate[3] = .8
        self.assertIsNone(timing(ticks,gate,620)['first_nearby'])
        gate[4] = .4
        r = timing(ticks,gate,620)
        self.assertEqual((r['lead_ticks'],r['pre_peak']),(100,.4))
        self.assertEqual(timing(ticks,gate,621)['lead_ticks'],1)

    def test_no_force_limit_and_no_opportunity_are_distinct(self):
        t = np.array([90,95,100])
        r = timing(t,np.ones(3),None)
        self.assertIsNone(r['lead_ticks'])
        self.assertIsNone(r['pre_peak'])
        self.assertEqual(r['active'],3)
        q = timing(t,np.ones(3),90)
        self.assertIsNone(q['lead_ticks'])
        self.assertEqual(q['pre_peak'],0.)

    def test_missing_observations_are_not_zero_peaks(self):
        empty = dict(force=dict(steps=0),complete=False)
        q = dict(force=dict(steps=10,both=0,max_abs_mm=.60),complete=True,
                 features=dict(active=4,eligible=6))
        self.assertIsNone(overview([empty])['peak'])
        result = overview([empty,q])
        self.assertEqual((result['n'],result['observed'],result['active_without_limit']),(2,1,1))

    def test_misaligned_decisions_fail(self):
        for x in [[11,16],[10,20]]:
            with self.assertRaises(ValueError):
                timing(np.array(x),np.ones(2),20)
