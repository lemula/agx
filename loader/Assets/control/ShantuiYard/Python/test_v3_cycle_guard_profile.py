from unittest import TestCase

import numpy as np

from v3_cycle_guard_profile import profile, totals


def example(changed, lower, steer, locked=()):
    def flag(indices):
        return np.isin(np.arange(9), indices)
    return profile(['EnterDock']*3+['Dock']*6, flag(locked), flag(changed), flag(lower), flag(steer),
                   np.array([.38]*6+[-.38]*3), np.array([.15]*9))


class GuardClockTests(TestCase):
    def test_union_excludes_locked_ticks(self):
        r = example([0, 1, 3, 4], [0, 2, 3, 4, 5], [0, 2, 3, 4], [0, 4])
        self.assertEqual([r[x] for x in ('upper_only','lower_only','overlap','lower_locked')], [1, 2, 1, 2])
        self.assertEqual(r['corrections'], [[1, 4], [5, 6]])
        self.assertEqual(r['stages'], {'EnterDock': 2, 'Dock': 2})
        self.assertEqual(r['steering_stages'], {'EnterDock': 1, 'Dock': 1})
        self.assertEqual(r['steering_runs'], [[2, 4]])
        self.assertEqual(r['longest']['start_stage'], 'EnterDock')
        self.assertEqual(r['longest']['end_stage'], 'Dock')

    def test_first_tie_and_outward_requests(self):
        r = example([], [1, 2, 6, 7], [1, 2, 6, 7])
        self.assertEqual(r['longest']['start'], 1)
        self.assertEqual(r['longest']['outward'], 2)
        self.assertEqual(example([], [5, 6, 7], [5, 6, 7])['longest']['outward'], 1)

    def test_disjoint_trials_and_other_limits(self):
        a = example([0, 8], [0, 7, 8], [0, 7, 8])
        b = example([0], [0, 1, 2, 3], [])
        self.assertIsNone(b['longest'])
        s = totals([dict(a,motor=0),dict(b,motor=1)])
        self.assertEqual(s['worst_steering'], 2)
        self.assertEqual(s['worst_correction'], 4)
        self.assertEqual(s['trials_with_steering'], 1)
        self.assertEqual(s['steering'], 3)
        self.assertEqual(s['corrected'], 7)
        self.assertEqual(s['motor'], 1)

    def test_missing_drive_events_rejected(self):
        with self.assertRaises(ValueError):
            example([0], [0], [1])
        with self.assertRaises(ValueError):
            profile(['EnterDock'], np.array([0]), *(np.array([True]),)*3,
                    np.array([.1]), np.array([.2]))
