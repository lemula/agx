"""Numerical and causality tests of the recurrent controller. No live dependencies."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

if importlib.util.find_spec('torch'):
    import torch
    from v3_cycle_torch import Policy, Value, filtered, density, load_actor, export
    from v3_cycle_ppo import batch, policy_terms, train_step
    from v3_cycle_reproduce import comparable, same_state
    from v3_cycle_sensitivity import cleared, mask_residual, measure
    from shantui_yard.v3_cycle_actor import ALPHA, D_INITIAL, CycleActor, distribution
    from shantui_yard.v3_rl_actor import TURN


def states(n):
    rng = np.random.default_rng(1987)
    a = rng.normal(0., .08, (n, 160)).astype(np.float32)
    a[:, 71] = 1.
    a[:, 69:71] = 1., .8
    a[:, 75] = 1.
    a[:3, 75] = 0.
    a[:3, 69:71] = 0.
    a[:, [119, 120, 121]] = 0.
    a[:, [126, 131]] = 1.
    a[5:12, 120] = 1.
    a[5:12, 71] = 0.
    a[5:12, 97] = np.linspace(0., .95, 7)
    a[12:, 119] = 1.
    a[12:, 4] = .72
    return a


@unittest.skipUnless(importlib.util.find_spec('torch'), 'offline Torch not installed')
class NumericalTests(unittest.TestCase):
    def test_residual_masks_and_absent_contact(self):
        x = torch.ones(1, 7, 160)
        y = mask_residual(x)
        self.assertTrue(torch.all(x == 1.))
        self.assertTrue(torch.all(y[..., 138:150] == 0.))
        self.assertEqual(int(y.sum()), 7*148)
        x[..., 119] = 0.
        self.assertIsNone(cleared(None, x, None, None))
        empty = np.zeros(7, bool)
        out = measure(np.zeros((7, 4)), np.ones(7), empty, empty)
        self.assertEqual(out['decisions'], 0)
        self.assertIsNone(out['mean_abs'])
        self.assertIsNone(out['goal_abs_m'])

    def test_optimizer_identity_includes_dtype_moments_and_group_order(self):
        source = {'weights': [torch.tensor([3.]), {'step': 2, 'lr': 1e-4}]}
        self.assertTrue(same_state(source, {'weights': [torch.tensor([3.]), {'step': 2, 'lr': 1e-4}]}))
        self.assertFalse(same_state(source, {'weights': [torch.tensor([3]), {'step': 2, 'lr': 1e-4}]}))
        self.assertFalse(same_state(source, {'weights': [torch.tensor([3.]), {'step': 2, 'lr': 0.}]}))
        self.assertFalse(same_state(source, {'weights': list(reversed(source['weights']))}))
        self.assertFalse(same_state(source, {'weights': [torch.tensor([3.000001]), {'step': 2, 'lr': 1e-4}]}))

    def test_legacy_accounting_is_only_compatible_with_zero_boundary_actions(self):
        old = dict(accounting={'ticks': 1201}, elapsed_s=1., actor='a')
        new = dict(accounting={'ticks': 1201, 'rejected_boundary_proposals': 0}, elapsed_s=2., actor='a')
        self.assertEqual(comparable(old), comparable(new))
        self.assertNotIn('rejected_boundary_proposals', old['accounting'])
        new['accounting']['rejected_boundary_proposals'] = 1
        self.assertNotEqual(comparable(old), comparable(new))

    def setUp(self):
        torch.manual_seed(912)
        torch.set_num_threads(1)
        model = Policy()
        with torch.no_grad():
            model.log_turn.copy_(torch.from_numpy(np.log(TURN)))
            model.slowdown[0] = .28
            model.goal_weight.normal_(0., .02)
            model.goal_bias.fill_(2.5)
            model.cycle_sigma.copy_(torch.tensor([.00125, .004, .013, .012]).log())
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.file = Path(self.temp.name)/'actor.npz'
        self.nominal = 'a'*64
        export(model, self.file, self.nominal)
        self.model = load_actor(self.file, self.nominal)

    def test_recurrent_parity_and_hidden_reset(self):
        for noise in (None, 24):
            net = CycleActor(self.file, self.nominal, noise)
            a = states(35)
            ref = []
            for x in a:
                action = net.step(x)
                ref.append((net.mu.copy(), net.z.copy(), net.mask, net.logp, net.rise, net.goal, action))
            mu, z, mask, lp, rise, goal, actions = map(np.asarray, zip(*ref))
            with torch.no_grad():
                m, s, active, target = self.model(torch.tensor(a[None]), torch.tensor(rise[None]))
                p = density(torch.tensor(z[None]), m, s, active)
            np.testing.assert_allclose(m[0], mu, atol=3.e-6)
            np.testing.assert_allclose(p[0], lp, atol=.002)
            np.testing.assert_array_equal(active[0], mask)
            np.testing.assert_allclose(target[0], goal, atol=2.e-6)
            np.testing.assert_array_equal(actions, np.tanh(z))
            if noise is None:
                net.reset()
                np.testing.assert_array_equal(net.step(a[0]), actions[0])

    def test_filter_exact_memory_and_gradients(self):
        t = torch.linspace(.7, 1.24, 60, dtype=torch.double, requires_grad=True)
        mask = torch.ones(60, dtype=torch.double)
        mask[11:18] = 0.
        expected = []
        prev = D_INITIAL
        for y, available in zip(t.detach().numpy(), mask):
            prev = (1.-ALPHA)*prev+ALPHA*y if available else D_INITIAL
            expected.append(prev)
        output = filtered(t, mask)
        np.testing.assert_allclose(output.detach(), expected, atol=1.e-14)
        output[25].backward()
        self.assertTrue(torch.all(t.grad[:18]==0) and torch.all(t.grad[26:]==0))
        self.assertAlmostEqual(t.grad[19].item(), ALPHA*(1.-ALPHA)**6)

    def test_no_future_or_padding_leak(self):
        a = torch.from_numpy(states(35))
        r = torch.zeros(1, len(a))
        with torch.no_grad():
            u = self.model(a[None], r)
            a[14:] = 0.
            v = self.model(a[None], r)
        for left, right in zip(u, v):
            self.assertTrue(torch.equal(left[:, :14], right[:, :14]))

    def test_only_initial_goal_intervention(self):
        low = CycleActor(self.file, self.nominal, goal_lock=.97)
        high = CycleActor(self.file, self.nominal, goal_lock=1.22)
        a = states(35)
        y = np.array([low.step(x)-high.step(x) for x in a])
        self.assertTrue((y[:5] == 0.).all() and (y[12:] == 0.).all())
        self.assertGreater(abs(y[5:12]).max(), .005)
        for idx in (1., .5):
            with self.assertRaises(ValueError):
                CycleActor(self.file, self.nominal, goal_lock=.2*idx)

    def test_masked_density_gradient(self):
        x = torch.tensor(states(15))
        s, mask = distribution(x, self.model.cycle_sigma, torch)
        m = torch.zeros((len(x), 4), requires_grad=True)
        density(torch.ones_like(m), m, s, mask).sum().backward()
        self.assertTrue(torch.all(m.grad[:3, :2]==0))
        self.assertTrue(torch.all(m.grad[3:]!=0) and torch.all(m.grad[:, 2:]!=0))

    def test_equal_initial_scalar_prediction(self):
        x = torch.tensor(states(30)[None])
        time = torch.linspace(1., .4, 30)[None]
        torch.manual_seed(421)
        dual = Value()
        torch.manual_seed(421)
        single = Value(single=True, matching_price=1.144)
        v = dual(x, time)
        torch.testing.assert_close(single(x, time)[..., 0], v[..., 0]-1.144*v[..., 1],
                                   atol=1.e-6, rtol=0.)

    def test_whole_sequence_minibatch(self):
        values = []
        for n in (19, 26):
            x = torch.tensor(states(n))
            rise = torch.zeros(n)
            with torch.no_grad():
                mu, logsd, mask, target = self.model(x[None], rise[None])
                z = mu+logsd.exp()*mask*torch.randn_like(mu)
                lp = density(z, mu, logsd, mask)
            values.append(dict(observation=x, rise=rise, goals=target[0, :, None].repeat(1, 2),
                               mu=mu[0], z=z[0], log_std=logsd[0],
                               logp=lp[0], mask=mask[0], adv=torch.randn(n)))
        b = batch(values)
        self.assertEqual(b['active'].sum().item(), 45)
        loss, meta = policy_terms(self.model, b)
        self.assertLess(meta['kl'], 1.e-7)
        opt = torch.optim.Adam(self.model.parameters(), lr=.0001)
        old = {k: v.clone() for k, v in self.model.named_parameters()}
        train_step('actor', self.model, opt, loss)
        for k in ('goal_weight', 'gru.weight_hh_l0', 'head.4.weight', 'cycle_sigma', 'work_log'):
            self.assertFalse(torch.equal(old[k], self.model.state_dict()[k]), k)
        self.assertTrue(torch.equal(old['slowdown'], self.model.slowdown))


if __name__ == '__main__':
    unittest.main()
