import importlib.util
import unittest

import numpy as np

if importlib.util.find_spec('torch'):
    import torch
    from v3_cycle_credit import (AXES, blocks, components, local, pool_skill, prediction,
                                 summary, terminal_weights)
    from v3_cycle_objective import advantages
    from v3_cycle_torch import density


@unittest.skipUnless(importlib.util.find_spec('torch'), 'offline Torch not installed')
class Credit(unittest.TestCase):
    def test_terminal_slope_for_each_critic(self):
        rng = np.random.default_rng(421)
        reward = rng.normal(size=(541, 2))
        extra = reward.copy()
        extra[-1, 0] += .3
        for dim in (1, 2):
            value = rng.normal(size=(541, dim))
            a, _ = advantages(reward, value, .7)
            b, _ = advantages(extra, value, .7)
            np.testing.assert_allclose((b-a)/.3, terminal_weights(len(a)), atol=1.e-12)
        self.assertEqual(terminal_weights(1).tolist(), [1.])
        self.assertRaises(ValueError, terminal_weights, 0)

    def test_kl_inactive_axis(self):
        x = torch.zeros(3, 4)
        mask = torch.tensor([[1., 0., 1., 0.], [0., 0., 0., 0.], [1., 1., 1., 1.]])
        b = dict(mu=x, log_std=x, mask=mask)
        torch.testing.assert_close(components(x+1., x, b), mask*.5)
        torch.testing.assert_close(components(x, x, b), torch.zeros_like(mask))

    def test_exceeds_band_vs_limited_surrogate(self):
        x = torch.zeros(1, 5, 4)
        mask = torch.ones_like(x)
        ratio = torch.tensor([[1.5, .55, 1.5, .55, 1.]])
        b = dict(mu=x, log_std=x, mask=mask, z=x, observation=x, rise=x,
                 logp=density(x, x, x, mask)-ratio.log(),
                 active=torch.ones(1, 5, dtype=torch.bool), valid=torch.ones(1, 5, dtype=torch.bool),
                 adv=torch.tensor([[1., -1., -1., 1., 1.]]))
        model = lambda data, rise: (x, x, mask, None)
        rec = dict(kl=0., active=5, clip_fraction=torch.tensor(.8).item())
        kl, limited, touched = local(model, b, rec)
        self.assertEqual(kl.sum(), 0.)
        self.assertEqual(touched.tolist(), [[True, True, True, True, False]])
        self.assertEqual(limited.tolist(), [[True, True, False, False, False]])
        self.assertRaises(ValueError, local, model, b, dict(rec, active=4))

    def row(self, phases, zero=False):
        actor = dict(mask=torch.tensor([[1., 0., 0., 0.], [0., 0., 0., 0.],
                                        [1., 1., 1., 1.], [1., 1., 1., 1.]]),
                     adv=torch.tensor([1., 7., 1., -1.]), observation=torch.zeros(4, 160))
        actor['observation'][1:3, 120] = 1.
        kl = actor['mask'].numpy()*(0. if zero else .5)
        flags = np.zeros(4, bool)
        report = dict(decisions=3, passed=False, spec=dict(medium='sand'), ticks=15)
        return blocks('e01', np.asarray(phases), actor, kl, flags, flags, report, np.ones((4, 2)))

    def test_phase_vs_overlays(self):
        r = self.row(['dig', 'dig', 'recover', 'recover'])
        self.assertEqual(r['first_contact']['tick'], 10)
        s = summary([r, r])
        self.assertEqual(s['all']['active'], 6)
        self.assertEqual(s['contact']['active'], 2)
        self.assertEqual(s['boundary']['executed'], 0)
        self.assertEqual(s['all']['proposed'], 8)
        self.assertEqual(s['all']['adv_square'], 6.)
        self.assertEqual(s['boundary']['terminal_sum_mean'], 1.)
        self.assertAlmostEqual(sum(s['all'][k] for k in AXES), s['all']['kl_sum'])
        self.assertAlmostEqual(s['dig']['kl_sum_fraction'], 1./9.)
        self.assertIsNone(s['park']['terminal_sum_mean'])

    def test_unknown_event_and_zero_kl(self):
        self.assertRaises(ValueError, self.row, ['fake', 'park', 'clear', 'dock'])
        s = summary([self.row(['dig', 'dig', 'recover', 'recover'], True)])
        self.assertIsNone(s['dig']['kl_sum_fraction'])
        self.assertEqual(s['dig']['kl_sum_mean'], 0.)
        self.assertRaises(ValueError, summary, [])

    def test_conversion_of_net_value(self):
        b = dict(observation=None, budget=None, labels=torch.tensor([[[2., 1.]]]))
        v = prediction(lambda x, y: torch.tensor([[[1., 1.]]]), b, .25)
        np.testing.assert_allclose(v[0, 0], [.75, 1.75])
        b['labels'] = torch.tensor([[[1.75]]])
        w = prediction(lambda x, y: torch.tensor([[[.75]]]), b, .25)
        np.testing.assert_array_equal(w, v)

    def test_first_contact_reference_per_batch(self):
        example = lambda p, y: dict(first_contact=dict(prediction=p, realized=y))
        u = dict(episodes=[example(1., 1.), example(3., 3.), dict(first_contact=None)])
        v = dict(episodes=[example(9., 9.), example(11., 11.)])
        q = pool_skill([u, v])
        self.assertEqual((q['n'], q['batches']), (4, 2))
        self.assertEqual(q['relative_skill'], 1.)
        self.assertEqual(q['centered_correlation'], 1.)
        self.assertEqual(q['reference_rmse'], 2.)
        w = dict(episodes=[example(0., 1.), example(0., 1.)])
        self.assertIsNone(pool_skill([w])['relative_skill'])
        self.assertIsNone(pool_skill([dict(episodes=[example(0., 1.)])]))
