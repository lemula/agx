"""Optional CPU-only policy tests. The ROS bridge itself never imports PyTorch."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np

from v3_validate import paired_probe


class PairProbeTests(unittest.TestCase):
    def test_identical_first_load_prefix_scores_chance(self):
        x = np.repeat(np.arange(15).reshape(5, 1, 3), 2, 1)
        y = [[1, -1], [-1, 1], [1, -1], [-1, 1], [1, -1]]
        for r in paired_probe(x, y).values():
            self.assertEqual(r['balanced_accuracy'], .5)
        with self.assertRaises(ValueError):
            paired_probe(x, [[1, 1]]*5)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'offline training dependency')
class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(1)

    def test_splits_are_paired_and_disjoint(self):
        from v3_bc import SPLITS, names
        seen = set()
        for pairs in SPLITS.values():
            trials = names(pairs)
            self.assertFalse(seen.intersection(trials))
            seen.update(trials)
            for name in trials:
                self.assertTrue({name[:3]+'a', name[:3]+'b'}.issubset(trials))
        self.assertEqual(seen, set(names(range(1, 11))))

    def test_full_sequence_matches_serial_causally(self):
        import torch
        from v3_bc import Actor, Policy, export
        torch.manual_seed(7)
        model = Policy().eval()
        x = torch.randn(1, 81, 160).clamp(-1, 1)
        x[:, :, [126, 131]] = 1.
        with torch.no_grad():
            expected = model(x).numpy()[0]
            newer = x.clone()
            newer[0, 70:] *= -1.
            torch.testing.assert_close(model(x)[:, :70], model(newer)[:, :70])
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/'actor.npz'
            export(model, path, 'aaa')
            with self.assertRaises(ValueError):
                Actor(path, 'bbb')
            actor = Actor(path, 'aaa')
            serial = np.asarray([actor.step(a) for a in x.numpy()[0]])
            self.assertEqual(serial.dtype, np.float32)
            self.assertLessEqual(abs(serial).max(), 1.)
            np.testing.assert_allclose(serial, expected, atol=2.e-6, rtol=0)
            actor.reset()
            np.testing.assert_array_equal(actor.step(x[0, 0].numpy()), serial[0])
            for bad in (np.zeros(159), np.full(160, np.nan), np.full(160, 5.1)):
                with self.assertRaises(ValueError):
                    actor.step(bad)

    def test_masked_channels_have_no_gradient(self):
        import torch
        from v3_bc import Policy, train_loss
        x = torch.zeros(2, 12, 160)
        pred = torch.ones(2, 12, 4, requires_grad=True)
        mask = torch.ones_like(pred, dtype=torch.bool)
        mask[..., 2] = False
        mask[:, -2:] = False
        loss = train_loss(pred, torch.zeros_like(pred), mask, x, Policy().step)
        loss.backward()
        self.assertGreater(loss.item(), 0.)
        self.assertEqual(pred.grad[~mask].abs().max(), 0.)
        self.assertTrue((pred.grad[mask] != 0.).all())

    def test_only_residual_values_are_removed(self):
        import torch
        from v3_bc import Policy
        from v3_ablate import protocol, evaluate
        x = torch.zeros((1, 10, 160))
        torch.manual_seed(11)
        net = Policy().eval()
        with torch.no_grad():
            net.enc[2][0].weight[:, 16:22].zero_()
            original = net(x)
            x[:, :, protocol()['mask']] = 5.
            torch.testing.assert_close(net(x), original, atol=0., rtol=0.)
            x[:, :, protocol()['keep']] = 1.
            self.assertFalse(torch.equal(net(x), original))
        x[0, :5, 120] = 1.
        y = np.zeros((10, 4))
        m = np.ones((10, 4), bool)
        pred = y.copy()
        pred[6:] = .01
        self.assertEqual(evaluate(x[0].numpy(), y, m, pred, True)['score'], 0.)
        self.assertGreater(evaluate(x[0].numpy(), y, m, pred, False)['score'], 0.)

    def test_reset_masks_are_not_features(self):
        from v3_bc import read_buckets
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            x = np.zeros((10, 160), np.float32)
            y = np.zeros((10, 4), np.float32)
            reset = np.zeros(10, bool)
            reset[[0, 6]] = True
            for start in (True, False):
                reset[0] = start
                np.savez(root/'p00a.policy.npz', observation=x, target=y, tick=5*np.arange(10),
                         mask=np.ones_like(y, bool), reset=reset, next_observation=np.nan)
                if start:
                    b = read_buckets(root, ['p00a'])
                    self.assertEqual([tuple(i.x.shape) for i in b], [(6, 160), (4, 160)])
                else:
                    with self.assertRaises(ValueError):
                        read_buckets(root, ['p00a'])

    def test_offline_screen_has_no_new_direction_authority(self):
        from v3_check_bc import screen
        x = np.zeros((3, 160), dtype=np.float32)
        x[:, 126] = 1.
        x[:, 69] = [1, -1, 0]
        x[:, 75] = [1, 1, 0]
        x[:, 124:126] = [1., .115/.15]
        act = np.ones((3, 4))
        bounded, changed = screen(x, act)
        np.testing.assert_allclose(bounded[:, 0], [.045, 0., 0.])
        self.assertTrue((abs(bounded[:, 2:]) < 1.e-5).all())
        self.assertTrue(changed.all())
        x[0, 125] = 1.
        with self.assertRaises(ValueError):
            screen(x, act)

    def test_stop_zone_requires_both_permission_and_deceleration_budget(self):
        from v3_check_bc import end_stop
        x = np.zeros((6, 160), np.float32)
        x[:, [71, 75, 126]] = 1.
        x[:, 68] = .024/30.
        x[:, 122] = -.08/2.
        for i, index in enumerate((71, 75, 126)):
            x[i, index] = 0.
        x[3, 122] = -.11/2.
        x[4, 68] = .026/30.
        np.testing.assert_array_equal(end_stop(x), [False]*5+[True])
