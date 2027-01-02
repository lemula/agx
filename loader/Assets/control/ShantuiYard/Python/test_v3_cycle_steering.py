import unittest

import numpy as np

from v3_cycle_steering import describe


class SteeringTest(unittest.TestCase):
    def setUp(self):
        self.stage = ['ExitBay']*3+['EnterDock']*6
        self.x = np.tile([-.4, -.03, .61, 1.22, .85], (9, 1))
        self.mask = np.zeros((3, 9), bool)

    def evaluate(self):
        return describe(self.stage, self.x, *self.mask)

    def test_unaffected(self):
        result = self.evaluate()
        self.assertIsNone(result['worst'])
        self.assertEqual(result['longest_steps'], 0)
        self.assertEqual(result['gamma_peak_rad'], .4)

    def test_contiguous_across_flags_and_phases(self):
        self.mask[0, [2, 4, 8]] = True
        self.mask[1, [3, 5]] = True
        self.mask[2, 4] = True
        self.x[1, 3] += .017
        self.x[2, 3] += .08
        result = self.evaluate()
        self.assertEqual(result['corrected_steps'], 5)
        self.assertEqual(result['longest_steps'], 4)
        self.assertEqual(result['runs'], 2)
        self.assertEqual(result['by_stage'], {'ExitBay': 1, 'EnterDock': 4})
        worst = result['worst']
        self.assertEqual((worst['first'], worst['last'], worst['outward_steps']), (2, 5, 4))
        self.assertAlmostEqual(worst['pre_lip_span_mm'], 17.)
        self.assertAlmostEqual(worst['requested_abs_rad'], .0012)

    def test_first_tie_and_no_lookahead(self):
        self.mask[0, [0, 1, 3, 4]] = True
        worst = self.evaluate()['worst']
        self.assertEqual(worst['last'], 1)
        self.assertIsNone(worst['pre_heel_span_mm'])

    def test_no_truncation(self):
        self.mask = self.mask[:, :-1]
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_nonfinite(self):
        self.x[2, 2] = np.inf
        with self.assertRaises(ValueError):
            self.evaluate()


if __name__ == '__main__':
    unittest.main()
