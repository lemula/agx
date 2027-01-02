"""No Unity calls. Validate the supplemental allocation, paired onset and strict accounting."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from v3_cycle_design import allocation
from v3_cycle_factor import LABELS, first_shift, metrics, verify_lesion, allocation as design
from v3_cycle_force import LIFT_FORCE, measure
from v3_cycle_mechanism import MAIN, interventions
from v3_cycle_run import digest, write


class Factor(unittest.TestCase):
    def test_trigger_count_and_lag_at_a_measured_stroke_drop(self):
        t = np.arange(10, 16)
        motion = np.array([.07, .07, .069, .065, .067, .07])
        force = np.zeros((6, 3))
        force[1:4, :2] = [LIFT_FORCE-.8, -LIFT_FORCE]
        force[4, 0] = LIFT_FORCE
        out = measure(t, motion, np.full(6, .07), force, np.ones(6))
        self.assertEqual(out['first_both'], 11)
        self.assertEqual(out['both'], 3)
        self.assertEqual(out['either'], 4)
        self.assertEqual(out['maximum_continuous_both'], 3)
        self.assertEqual(out['over_two_steps'], 2)
        self.assertTrue(out['both_at_peak'])
        self.assertAlmostEqual(out['following_error_mm'], -5.)
        self.assertEqual(out['previous_command_mm'], 0.)
        t[-1] += 1
        with self.assertRaises(ValueError):
            measure(t, motion, np.full(6, .07), force, np.ones(6))

    def test_extra_physics_only_fills_missing_off_cells(self):
        panel = allocation()
        negative = interventions(panel)['no_preview']
        p = dict(main=MAIN, sequence=[dict(arm='no_preview', assignment=negative)])
        study = design(panel, p)
        self.assertEqual(len(study['assignment']), 10)
        self.assertEqual(set(row['arm'] for row in study['jobs']), set(LABELS)-{MAIN})
        for row in study['jobs']:
            self.assertCountEqual(row['trials'], negative)
            self.assertTrue(all(name.startswith('g4') for name in row['trials']))

    def test_other_tensor_changes_are_not_allowed(self):
        with TemporaryDirectory() as tmp:
            src, dest, meta = (Path(tmp)/k for k in ('on.npz', 'off.npz', 'metadata.json'))
            np.savez(src, a=[1.], slowdown=np.array([.28, 0.], np.float32))
            np.savez(dest, a=[2.], slowdown=np.zeros(2, np.float32))
            write(meta, dict(parent=digest(src), result=digest(dest),
                             changed=['slowdown'], intervention='no_preview'))
            with self.assertRaises(ValueError):
                verify_lesion(src, dest, meta, digest(src))

    def test_preexisting_state_difference_loses_causal_label(self):
        def sample(k):
            return dict(scene='s', identity=('nominal', k, -1), action=np.zeros((6, 4)),
                        cmd=np.zeros((30, 4)), obs=np.zeros((6, 160)), grid=np.zeros(9))
        a, b = sample(1), sample(2)
        a['action'][4, 0] = .1
        self.assertFalse(first_shift(a, b)['speed_first'])
        b['cmd'][21, 0] = .1
        self.assertTrue(first_shift(a, b)['speed_first'])
        b['obs'][4, 10] = .4
        self.assertFalse(first_shift(a, b)['speed_first'])
        b['obs'][4, 10] = 0.
        a['action'][4, 3] = .2
        self.assertFalse(first_shift(a, b)['speed_first'])

    def test_no_time_savings_from_short_failures(self):
        drive = dict(motor_limit_any=0, combined_outside=2,
                     stage_steps=dict(ExitBay=100, EnterDock=200, Raise=1))
        ok = dict(passed=True, drive=drive, ticks=10000, seconds=100., kg=900.,
                  physical=dict(lift_mm=.9))
        bad = dict(ok, passed=False, seconds=12., ticks=1200, kg=None, physical=dict(lift_mm=None),
                   drive=dict(drive, stage_steps=dict(ExitBay=50)))
        out = metrics([ok, bad])
        self.assertEqual(out['complete'], 1)
        self.assertEqual(out['measured'], 1)
        self.assertEqual(out['mean_haul_s'], 3.)
        self.assertAlmostEqual(out['qeff_tph'], 3.6*900./255.)


if __name__ == '__main__':
    unittest.main()
