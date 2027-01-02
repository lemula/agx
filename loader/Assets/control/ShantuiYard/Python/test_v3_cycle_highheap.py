"""Regression of post-hoc high-pile controls and the equal-coverage comparison."""
import unittest

import numpy as np

from v3_cycle_courses import draws
from v3_cycle_design import cases
from v3_cycle_highheap import ARMS, PARENTS, order, settings, summarize


class HighHeap(unittest.TestCase):
    def test_no_implicit_changes_to_parent_or_other_channels(self):
        parent = dict(slowdown=np.asarray([.28, 0.], np.float32),
                      log_turn=np.arange(5, dtype=np.float32),
                      goal_weight=np.arange(192, dtype=np.float32))
        before = {k:v.copy() for k, v in parent.items()}
        speed = settings(parent, 'blend')
        joint = settings(parent, 'joint-high')
        for name, w in parent.items():
            np.testing.assert_array_equal(w, before[name])
            self.assertEqual(w.dtype, joint[name].dtype)
        np.testing.assert_array_equal(speed['log_turn'], parent['log_turn'])
        np.testing.assert_array_equal(joint['slowdown'], np.array([.25, .32], np.float32))
        np.testing.assert_array_equal(speed['slowdown'], joint['slowdown'])
        np.testing.assert_array_equal(joint['goal_weight'], parent['goal_weight'])
        self.assertAlmostEqual(float(np.exp(joint['log_turn'][2])), .05)
        self.assertEqual(np.flatnonzero(joint['log_turn'] != parent['log_turn']).tolist(), [2])
        with self.assertRaises(ValueError):
            settings(joint, 'blend')
        with self.assertRaises(ValueError):
            settings(parent, 'different')

    def test_material_separation_and_fixed_permutation(self):
        tasks = {f's{s}n{i:02}':{k:v for k, v in draws(i, s, True).items() if v['height'] > 1.05}
                 for s, i in PARENTS}
        tasks['g4'] = {k:v for k, v in cases().items() if k.startswith('g4')}
        for arm in ARMS[1:]:
            known = order(tasks, 'known', arm)
            final = order(tasks, 'sealed', arm)
            self.assertEqual(len({(k,n) for k,n in known}), 20)
            self.assertEqual({tasks[k][n]['medium'] for k,n in known}, {'sand','rock'})
            self.assertTrue(all(k == 'g4' for k, n in final))
            self.assertCountEqual([n for k,n in final], tasks['g4'])
            self.assertEqual(order(tasks, 'sealed', arm), final)
        self.assertNotEqual(order(tasks, 'known', 'blend'), order(tasks, 'known', 'joint-high'))

    def test_distance_matched_and_failures_in_full_denominator(self):
        def leg(complete=True):
            return dict(complete=complete, both=3,
                        loaded=dict(weight_m=2., integral_m3=.0002 if complete else 1.),
                        row=dict(passed=complete, ticks=10000, seconds=100., kg=800.,
                                 physical=dict(lift_mm=1.2), drive=dict(
                                     stage_steps=dict(ExitBay=125, EnterDock=350, Raise=1),
                                     motor_limit_any=0, combined_outside=22, drive_guard=4)))
        ok = {k:leg() for k in ARMS}
        bad = dict(ok, original=leg(False))
        results = summarize([('a', 'e01', ok), ('b', 'e01', bad)])
        self.assertEqual(results['original']['passed'], 1)
        self.assertEqual(results['joint-high']['passed'], 2)
        self.assertEqual(results['original']['simultaneous'], 6)
        self.assertAlmostEqual(results['original']['qeff_tph'], 3.6*800/255)
        for k in ARMS:
            self.assertEqual(results[k]['matched'], 1)
            self.assertAlmostEqual(results[k]['loaded_mm'], 10.)
        no_complete = summarize([('a', 'e01', bad)])
        self.assertIsNone(no_complete['blend']['loaded_mm'])
        with self.assertRaises(ValueError):
            summarize([('a', 'e01', ok), ('a', 'e01', bad)])


if __name__ == '__main__':
    unittest.main()
