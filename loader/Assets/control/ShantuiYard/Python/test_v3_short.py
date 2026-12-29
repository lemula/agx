"""The empty-aisle tests are isolated from all dispatch and training records."""
import importlib.util
import os
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from v3_collect import design
from v3_short_check import CASES, SECTIONS, Ramp, section, spec, training_pair, weights
from shantui_yard.v3_pilot import Pilot
from shantui_yard.v3_short import ShortMotion


class AdapterTests(unittest.TestCase):
    def test_physical_ramp_has_correct_action_units(self):
        for sign in (1, -1):
            p = np.array([0., 0., .07, .095])
            adapter = Ramp(sign, False)
            origin = p.copy()
            for k in range(5):
                a = [sign*.036, -.21, -.5, .6] if k == 0 else None
                p, report = adapter.step(k, p, a, 2., p[2:])
                np.testing.assert_allclose(p, origin+np.array([sign*.072, -.063, -.0021, .00345])*(k+1)/5.)
                self.assertFalse(report['changed'])

    def test_signed_proposal_and_speed_limit(self):
        for gear in (1, -1):
            p = np.array([.036*gear, 0., .07, .095])
            ramp = Ramp(gear, False)
            for k in range(5):
                p, status = ramp.step(k, p, [-gear, 1., 0., 0.] if k == 0 else None, .6, p[2:])
                self.assertTrue(status['opposite'] and status['slew'])
                self.assertGreaterEqual(p[0]*gear, -1.e-9)
            self.assertAlmostEqual(p[0], 0.)
            self.assertAlmostEqual(p[1], .07)

    def test_short_parking_sensitivity_is_opt_in(self):
        p = [.04, 0., .07, .095]
        for mode in ('bc', 'refit', 'zone', 'refit-zone'):
            ramp = Ramp.for_mode(1, mode)
            a, status = ramp.step(0, p, [.02, 0., 0., 0.], .02, p[2:])
            self.assertEqual(status['parking'], mode.endswith('zone'))
            self.assertAlmostEqual(a[0], .032 if mode.endswith('zone') else .04)

    def test_limits_do_not_add_motion_or_steer_to_center(self):
        for gear in (-1, 1):
            for gamma in (.006, -.006):
                p = [0., 0., .0715, .0935]
                for proposal in ([0., 0., 0., 0.], [gear*.045, gamma*15, 1., -1.]):
                    ramp = Ramp.for_mode(gear, 'refit-straight')
                    a, mask = ramp.step(20, p, proposal, .01, p[2:], gamma)
                    np.testing.assert_allclose(a, p)
                    self.assertEqual(mask['changed'], proposal[0] != 0.)
                    self.assertEqual(mask['hinge_limit'], proposal[0] != 0.)
                ramp = Ramp.for_mode(gear, 'refit-straight')
                a, _ = ramp.step(20, p, [gear*.045, -gamma*15, -1., 1.], 2., p[2:], gamma)
                self.assertGreater(a[0]*gear, 0.)
                self.assertLess(a[1]*gamma, 0.)
                self.assertLess(a[2], p[2])
                self.assertGreater(a[3], p[3])

    def test_expired_receipts_or_missing_proposals_stop(self):
        p = [0., 0., .07, .095]
        a = [.025, .1, 0., 0.]
        for k, proposal, last in ((2, None, p), (1, a, p), (1, None, p), (5, None, p)):
            ramp = Ramp(1, False)
            ramp.step(0, p, a, 1., p[2:])
            with self.assertRaises(ValueError):
                ramp.step(k, last, proposal, 1., p[2:])
        with self.assertRaises(ValueError):
            Ramp(0, False)
        with self.assertRaises(ValueError):
            Ramp.for_mode(1, 'refit-straight').step(0, p, a, .2, p[2:])

    def test_bad_numbers_direction_and_lead_fail_closed(self):
        p = [0., 0., .07, .095]
        a = [.025, .1, 0., 0.]
        for arg in [(p, [1.01, 0., 0., 0.], .5, p[2:]), (p, a, np.inf, p[2:]),
                    (p, [np.nan]*4, .5, p[2:]), (p, a, .5, [np.nan, .1]),
                    ([-.01, 0., .07, .095], a, .5, p[2:])]:
            with self.assertRaises(ValueError):
                Ramp(1, False).step(0, *arg)
        with self.assertRaises(RuntimeError):
            Ramp(1, False).step(0, p, a, .5, [0., .095])

    def test_real_publisher_and_wrong_fixture_cannot_enable_short_mode(self):
        def controller(sim):
            return SimpleNamespace(sim=sim, mission=SimpleNamespace(steps=[{}]))
        env = dict(YARD_V3_EMPTY='short', YARD_V3_SHORT='b2', YARD_TRAFFIC='0',
                   YARD_V3_NOMINAL='nominal.json', YARD_V3_BC='actor.npz', YARD_SPAWN='-10,-12.8,0')
        with patch.dict(os.environ, env, clear=True):
            with self.assertRaises(ValueError):
                Pilot(controller(False), 'off')
            with self.assertRaises(ValueError):
                Pilot(controller(True), 'rules')
        for change in ({'YARD_V3_BC': ''}, {'YARD_TRAFFIC': '1'}, {'YARD_V3_NOMINAL': ''},
                       {'YARD_V3_EMPTY': 'e01'}, {'YARD_V3_SHORT': 'p01a'}, {'YARD_V3_BALLAST_KG': '20'},
                       {'YARD_SPAWN': '1,2,3'}):
            with patch.dict(os.environ, {**env, **change}, clear=True), self.assertRaises(ValueError):
                Pilot(controller(True), 'off')

    def test_one_update_per_receipt(self):
        holder = object.__new__(ShortMotion)
        holder.pending, holder.base = None, None
        with self.assertRaises(RuntimeError):
            holder.update(SimpleNamespace(tick=0), None)
        with self.assertRaises(ValueError):
            holder.observe(0, None, None, None)
        holder.observe(0, None, None, np.zeros(4))
        with self.assertRaises(ValueError):
            holder.observe(0, None, None, np.zeros(4))

    def test_distances_seeds_and_model_separation(self):
        from pathlib import Path
        root = Path('.')
        self.assertFalse(set(design()).intersection(CASES))
        self.assertEqual(sum(len(spec(i)) for i in range(len(SECTIONS))), len(CASES))
        groups = ['a', 't', 'u', 'm']
        for first in groups:
            for second in groups:
                if first == second:
                    continue
                for col in (0, 1):
                    self.assertFalse({v[col] for k, v in CASES.items() if k[0] == first}.intersection(
                        v[col] for k, v in CASES.items() if k[0] == second))
        for group in ('tbzrwscgj', 'uvhkl', 'mnp'):
            for i in range(1, 7):
                self.assertEqual(len({CASES[f'{p}{i}'][:2] for p in group}), 1)
        for name in CASES:
            self.assertIn(name, spec(section(name)))
            if not name.startswith('a'):
                with self.assertRaises(ValueError):
                    training_pair(root, name)
        self.assertEqual(weights(root, 'r1'), weights(root, 'j1'))
        self.assertEqual(weights(root, 'h1'), weights(root, 's1'))
        self.assertNotEqual(weights(root, 'r1'), weights(root, 's1'))

    @unittest.skipUnless(importlib.util.find_spec('torch'), 'offline PyTorch')
    def test_training_perturbation_preserves_context_and_raw_source(self):
        import torch
        from v3_short_fit import perturb
        x = torch.zeros(2, 20, 160)
        y = torch.zeros(2, 20, 4)
        mask = torch.zeros_like(y, dtype=torch.bool)
        mask[:, 10:] = True
        new_x, new_y, m = perturb(x, y, mask)
        self.assertTrue(torch.equal(new_x[:, :10], x[:, :10]))
        self.assertTrue(torch.equal(new_y[:, :10], y[:, :10]))
        self.assertTrue(torch.equal(new_x[..., :72], x[..., :72]))
        self.assertTrue(torch.equal(new_x[..., 144:], x[..., 144:]))
        self.assertFalse(x.any() or y.any())
        self.assertTrue(torch.equal(m, mask))
        self.assertGreater(float(new_y.abs().sum()), 0.)
