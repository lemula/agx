import unittest

import numpy as np

from v3_cycle_clearance import describe, envelope, screen
from shantui_yard.v3_cycle_ramp import CycleRamp
from shantui_yard.v3_observation import NAMES, SCALES


class ClearanceTest(unittest.TestCase):
    def state(self):
        x = np.zeros((1, 160))
        x[0, [75, 126, 154]] = 1.
        x[0, 69:71] = [-1., .45/1.5]
        x[0, 78] = -.0678085/.415
        x[0, 123] = -.060285/.30
        return x

    def test_observation_layout(self):
        axes = [69,70,75,78,123,126,154]
        self.assertEqual([NAMES[a] for a in axes],
                         ['gear','speed_limit_mps','path_valid','hinge_rad','exec_lag_1_rate',
                          'exec_lag_1_valid','mechanism_valid'])
        np.testing.assert_allclose(SCALES[axes], [1.,1.5,1.,.415,.30,1.,1.])

    def test_rates_match_real_adapter_including_local_limits(self):
        for initial in (-.08, -.035, 0., .08):
            for request in (-1., -.25, 0., .2, 1.):
                rates, path = envelope(np.array([.01]), np.array([initial]), np.array([request]))
                adapter = CycleRamp()
                applied = np.array([0., initial, .07, .095])
                actual = []
                for j in range(5):
                    proposal = np.array([0.,request,0.,0.]) if j == 0 else None
                    applied, _ = adapter.step(j, applied, proposal, -1, .45, (.07,.095))
                    actual.append(applied[1])
                np.testing.assert_allclose(rates[0], actual, atol=1.e-9)
                np.testing.assert_allclose(path[0], .01+.01*np.cumsum(actual), atol=1.e-9)

    def test_changing_one_proposal_preserves_previous_receipt(self):
        x = self.state()
        _, path, mean, centered = screen(x, np.array([-.05728/.30]), np.arctanh([-.058702/.30]))
        self.assertTrue(np.all(abs(path[0, :3]) < .07))
        self.assertLess(path[0, 3], -.07)
        self.assertLess(mean[0, 3], -.07)
        self.assertTrue(np.all(abs(centered) < .07))
        self.assertLess(centered[0, 0], -.0678085)

    def test_no_crossing_at_exact_limit(self):
        rates, path = envelope(np.array([.07]), np.array([0.]), np.array([0.]))
        self.assertFalse(np.any(abs(path) > .07))
        self.assertTrue(np.all(rates == 0.))

    def test_invalid_action_and_wrong_context(self):
        with self.assertRaises(ValueError):
            envelope(np.array([.07]),np.array([.2]),np.array([0.]))
        for j in (69, 70, 75, 126, 154):
            x = self.state()
            x[0, j] = 0.
            with self.assertRaises(ValueError):
                screen(x, np.array([0.]), np.array([0.]))

    def test_non_hinge_corridor_stop(self):
        row = dict(tick=57, cmd=dict(hold=True), obs=dict(y=1.19,yaw=.03,gamma=.02),
                   supervisor=dict(dock_y=1.))
        receipt = dict(accepted='0',gamma='.02')
        self.assertFalse(describe(row, receipt)['hinge'])
        row['obs']['y'] = 1.1
        with self.assertRaises(ValueError):
            describe(row, receipt)


if __name__ == '__main__':
    unittest.main()
