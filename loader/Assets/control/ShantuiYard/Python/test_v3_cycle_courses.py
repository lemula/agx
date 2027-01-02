"""Curriculum, objective and fault-denominator invariants without Unity."""
import copy
import json
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from v3_cycle_archive import collect, pack, open_prefix, files, preserve_launch_failure
from v3_cycle_batch import check_train, training_steps
from v3_cycle_courses import CURRICULUM, SEEDS, draws
from v3_cycle_recovery import teardown
from v3_cycle_objective import LIMIT, MASS, ledger, reward, advantages, next_price, initial_price
from v3_cycle_run import digest, trial, freeze
from shantui_yard.v3_cycle_ramp import CycleRamp


def record(n=17, ok=True, scope='full'):
    return dict(decisions=(n+4)//5, ticks=n, passed=ok, course_pass=ok, kg=MASS*.5 if ok else None,
                scope=scope, drive=dict(combined_outside=3),
                physical=dict(cut_pass=True, tipped=True, minimum_bucket_kg=630.))


class ObjectiveTests(unittest.TestCase):
    def test_partial_final_interval(self):
        r = ledger(record())
        np.testing.assert_allclose(r[:, 1]*LIMIT, [5., 5., 5., 2.])
        np.testing.assert_array_equal(r[:, 0], [0., 0., 0., .5])

    def test_no_failed_delivery_or_double_time(self):
        for n in (1, 4, 5, 6, 1001, LIMIT):
            data = record(n, False)
            data['kg'] = 700.  # receipt obtained but failed to park
            np.testing.assert_allclose(ledger(data).sum(0), [0., 1.])
        for result in (record(LIMIT, True), dict(record(), kg=None), dict(record(), decisions=5)):
            with self.assertRaises(ValueError):
                ledger(result)

    def test_weigh_is_not_delivery(self):
        r = dict(record(3217, False, 'cut'), course_pass=True)
        x = np.zeros((r['decisions'], 160))
        base, trained = reward(r, x, 'L2', 0.)
        np.testing.assert_allclose(base.sum(0), [0., 1.])
        np.testing.assert_allclose(trained.sum(0), [630./MASS, 3217./LIMIT])

    def test_no_shaping_in_last_stage(self):
        r = record()
        x = np.ones((4, 160))
        for phase, scale in (('L2', 0.), ('L3', 0.), ('L5', .0001)):
            with self.assertRaises(ValueError):
                reward(r, x, phase, scale)
        base, trained = reward(r, x, 'L5', 0.)
        np.testing.assert_array_equal(base, trained)
        self.assertLess(reward(r, x, 'L4', 1.)[1][:3, 0].sum(), 0.)

    def test_gae_and_discount(self):
        r = ledger(record(13))
        v = np.array([[.3, .2], [.1, .2], [.0, .3]])
        a, labels = advantages(r, v, .8, 1.)
        np.testing.assert_allclose(labels, [[.5, 13/LIMIT], [.5, 8/LIMIT], [.5, 3/LIMIT]])
        np.testing.assert_allclose(a, (labels-v)@[1., -.8])
        a2, _ = advantages(r, v, .8)
        a1, scalar = advantages(r, v@np.array([[1.], [-.8]]), .8)
        np.testing.assert_allclose(a1, a2)
        np.testing.assert_allclose(scalar[:, 0], labels@[1., -.8])

    def test_price_does_not_see_curriculum_shaping(self):
        p = initial_price(dict(duration_p95_s=102.945, timeout_s=155, scale_kg=1350., seconds=155.))
        self.assertEqual(p, 1.)
        for k in ('adaptive', 'single', 'fixed', 'frozen'):
            self.assertEqual(next_price(p, 'L2', k, [0., 1.]), 1.)
        self.assertEqual(next_price(p, 'L5', 'fixed', [2., 1.]), 1.)
        self.assertAlmostEqual(next_price(p, 'L5', 'adaptive', [2., 1.]), 1.2)

    def test_rejection_action_and_zero_elapsed_time(self):
        r = dict(record(15, False), exit_ok=True)
        r['physical']['final'] = 'Fault'
        self.assertEqual(training_steps(r, np.arange(4)*5), 4)
        self.assertEqual(training_steps(r, np.arange(3)*5), 3)
        a, b = reward(r, np.ones((4, 160)), 'L5', 0.)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(a[:, 1]*LIMIT, [5, 5, 5, LIMIT-15])
        self.assertAlmostEqual(b[:, 0].sum(), 0.)
        r['physical']['final'] = 'Complete'
        self.assertEqual(training_steps(r, np.arange(4)*5), 3)
        r['exit_ok'] = False
        with self.assertRaises(ValueError):
            training_steps(r, np.arange(4)*5)

    def test_no_material_leakage(self):
        for name in ('wet', 'lime', 'dirt'):
            with self.assertRaisesRegex(ValueError, 'Reserved'):
                freeze(None, None, None, {'a': trial('S', name, .99, 123)}, 'dev')
        for kwargs in (dict(sample=0), dict(goal=.1), dict(disable='teacher'), dict(spawn=(-5., 0., 0.))):
            with self.assertRaises(ValueError):
                trial('S', 'sand', 1., 345, **kwargs)

    def test_complete_unique_draws(self):
        samples, sensors = set(), set()
        for seed in SEEDS:
            for i in range(1, len(CURRICULUM)+1):
                allocation = draws(i, seed)
                check_train(dict(trials=allocation, role='train', teacher=False))
                for x in allocation.values():
                    self.assertNotIn(x['sample'], samples)
                    samples.add(x['sample'])
                    sensors.add(x['seed'])
                dev = draws(i, seed, True)
                self.assertEqual(dev, draws(i, SEEDS[0], True))
                self.assertTrue(all(t['seed'] not in sensors and t['sample'] is None for t in dev.values()))
        for changes in (dict(medium='dirt'), dict(goal=1.), dict(disable='all'), dict(sample=None)):
            bad = copy.deepcopy(allocation)
            bad['e01'].update(changes)
            with self.assertRaises(ValueError):
                check_train(dict(trials=bad, role='train', teacher=False))


class RampTests(unittest.TestCase):
    def test_handshake_and_timing(self):
        ramp = CycleRamp()
        ack = np.zeros(4)
        for k in range(15):
            gear = 1 if k < 5 else -1
            proposal = ([0., 0., .1, 0.] if not k else [-.02, 0., 0., 0.]) if k%5 == 0 else None
            ack, info = ramp.step(k, ack, proposal, gear, 1., ack[2:])
            self.assertEqual(info['lock'], 5 <= k < 10)
            self.assertEqual(ack[0] < 0., k >= 10)
        with self.assertRaises(ValueError):
            ramp.step(15, np.zeros(4), [0.]*4, -1, 1., ack[2:])

    def test_no_override_of_servo_limit(self):
        r = CycleRamp()
        ack = np.zeros(4)
        with self.assertRaises(RuntimeError):
            r.step(0, ack, [0.]*4, 0, 0., (.02, 0.))

    def test_negative_control(self):
        for index, label in enumerate(CycleRamp.masks):
            r = CycleRamp(label)
            a, _ = r.step(0, [0.]*4, [.02]*4, 1, 1., (0., 0.))
            self.assertEqual(a[index], 0.)
            self.assertEqual(np.count_nonzero(a), 3)


class EvidenceTests(unittest.TestCase):
    def test_resume_before_or_after_archive_creation_never_repeats_motion(self):
        for mode in ('complete', 'unindexed', 'corrupt', 'partial'):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                root = Path(tmp)
                name = 'e04'
                work = root/'.acquiring'/name
                work.mkdir(parents=True)
                protocol = dict(teacher=False, trials={name:dict(program='R')})
                for folder in (root, work):
                    (folder/'protocol.json').write_text(json.dumps(protocol))
                    (folder/'plan_R.json').write_text('{}')
                for k in files(name):
                    (work/k).write_text(k)
                (work/'e04.run.json').write_text(json.dumps(dict(name=name,
                    protocol_sha256=digest(root/'protocol.json'))))
                if mode in ('unindexed', 'corrupt'):
                    pack(work, root, name)
                    (root/'e04.index.json').unlink()
                if mode == 'corrupt':
                    (work/'e04.log').write_text('not the original')
                if mode == 'partial':
                    (work/'e04.obs.jsonl').unlink()
                with patch('v3_cycle_archive.execute') as start, patch(
                        'v3_cycle_archive.shutil.disk_usage') as usage:
                    usage.return_value.free = 10*1024**3
                    if mode in ('corrupt', 'partial'):
                        with self.assertRaises((RuntimeError, ValueError)):
                            collect(root, None, None, None, 71, name, protocol, None)
                        self.assertTrue(work.exists())
                        self.assertFalse((root/'e04.index.json').exists())
                    else:
                        collect(root, None, None, None, 71, name, protocol, None)
                        self.assertFalse(work.exists())
                        with open_prefix(root, name) as prefix:
                            self.assertEqual((prefix.parent/'e04.log').read_text(), 'e04.log')
                    start.assert_not_called()

    def test_exit_fault_scope(self):
        log = b'\nEditorApplication.quitting: cleanup\n##utp:{"type":"MemoryLeaks"}\ncorrupted double-linked list'
        self.assertTrue(teardown(dict(unity=-6, exit_ok=False), log))
        for code in (0, 1, -9, -15):
            self.assertFalse(teardown(dict(unity=code, exit_ok=False), log))
        self.assertFalse(teardown(dict(unity=-6, exit_ok=False), log.split(b'##')[0]))
        self.assertFalse(teardown(dict(unity=-6, exit_ok=False), b'corrupted double-linked list'))
        self.assertFalse(teardown(dict(unity=-6, exit_ok=True), log))

    def test_archive_round_trip_and_digest(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            src = root/'src'
            src.mkdir()
            for name in files('s1'):
                (src/name).write_bytes(name.encode())
            (root/'protocol.json').write_text(json.dumps(dict(teacher=False, trials={'s1': dict(program='R')})))
            (root/'plan_R.json').write_text('{}')
            pack(src, root, 's1')
            with open_prefix(root, 's1') as prefix:
                self.assertEqual(prefix.with_suffix('.csv').read_text(), 's1.csv')
            with (root/'s1.tar.xz').open('ab') as stream:
                stream.write(b'changed')
            with self.assertRaises(ValueError), open_prefix(root, 's1'):
                pass
            for name in ('', '../other', 'a/b'):
                with self.assertRaises(ValueError):
                    files(name)

    def test_never_retry_a_motion_failure(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            work = root/'attempt'
            work.mkdir()
            (work/'a.run.json').write_text('{"unity": -6}')
            (work/'a.log').write_bytes(b'ToFileDescriptor')
            (work/'a.csv').write_text('tick,position\n')
            self.assertFalse(preserve_launch_failure(work, root, 'a'))
            self.assertTrue((work/'a.csv').is_file())


if __name__ == '__main__':
    unittest.main()
