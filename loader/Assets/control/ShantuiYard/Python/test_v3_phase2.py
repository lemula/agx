"""Causality, feature semantics and simulation-only boundaries for V3."""
import copy
import json
from math import pi
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
import sys

import numpy as np

from v3_collect import design, plan
from v3_calibrate import Run, choose_penalty, fit
from v3_ballast import PROGRAMS, ledger, read_empty, stations
from v3_dataset import pre_control
from v3_trace import OBS, windows
from v3_fields import labels

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_yard'))
from shantui_yard.v3_dynamics import History, INPUTS, Nominal, ridge
from shantui_yard.v3_geometry import LegCursor, Face, local, lip_xy, path_vector
from shantui_yard.v3_observation import Encoder, NAMES, GROUPS, normalize, schema, slip
from shantui_yard.v3_empty import experiments, program
from shantui_yard.v3_shadow import Shadow
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'ROS2/src/shantui_planning'))
from shantui_yard.v3_pilot import Pilot
sys.path.pop(0)
sys.path.pop(0)


def frame(k, stage='Prepare', **state):
    obs = dict(x=0., y=0., yaw=0., gamma=0., speed=.3, wheel_speed=.4,
               lift=.07, curl=.095, left_n=22500., right_n=22500., curl_n=3000.,
               lip_height=1.2, heel_height=.85, reach=5.0, split=0., enabled=True,
               clear=True, stop=False, valid=True, free_height=.9, profile=None, scan=None,
               face_tick=None, stamp=dict(sec=k//100, nanosec=k%100*10**7))
    obs.update(state)
    return dict(tick=k, stage_pre=stage, cycle_pre=1, obs=obs, path_pre=None,
                supervisor=dict(lane=0., dock_y=-7.8, entry=None, arrival_yaw_rate=.031,
                                hopper_verified=False, teacher='test'),
                sensor_ticks=dict(scan=k-k%10, imu=k, free_height=k), cmd=dict(speed=-1.))


def empty_model():
    return Nominal(np.zeros((len(INPUTS), 6)), np.zeros(6), np.ones(6), 1e-5)


def leg(rev=1, forward=True, n=8):
    return dict(forward=forward, speed_limit=1., length=n, revision=rev, s=0.,
                waiting=False, stop_at_end=True, geometry=dict(
                    arc=list(range(n+1)), poses=[[i if forward else -i, 0., 0., 0.] for i in range(n+1)]))


def col(x, name):
    return x.si[NAMES.index(name)]


class PathTests(unittest.TestCase):
    def test_expired_measurement_never_moves_cursor_or_face(self):
        enc = Encoder(empty_model())
        a = frame(0, 'ToBay', x=.49, valid=False)
        a['path_pre'] = leg()
        self.assertFalse(col(enc.step(a), 'path_valid'))
        self.assertIsNone(enc.path.cursor)
        b = frame(1, 'ToBay')
        b['path_pre'] = leg()
        del b['path_pre']['geometry']
        self.assertTrue(col(enc.step(b, [0.]*4), 'path_valid'))
        self.assertEqual(enc.path.cursor, 0.)
        c = frame(2, 'Scan', valid=False, profile=[dict(x=0., toe_y=6., slope=.7, height=2.)]*4,
                  face_tick=2, scan=[1.]*5)
        enc.step(c, [0.]*4)
        self.assertFalse(col(enc.step(frame(3, 'Probe'), [0.]*4), 'face_valid'))

    def test_reverse_preserves_body_heading_and_zero_pads(self):
        m = frame(0)['obs']
        guide = LegCursor().project(m, leg(forward=False, n=2))
        values, task = path_vector(m, guide)
        points = values.reshape(8, 8)
        np.testing.assert_allclose(points[:5, 0], [0, -.2, -.5, -1., -2.])
        self.assertTrue((points[:5, 3] == 1).all())
        self.assertTrue((points[:5, 6] == -1).all())
        self.assertFalse(points[5:].any())
        self.assertEqual(task[5], -1)

    def test_ego_invariance(self):
        m = frame(0, x=7., y=3., yaw=pi/2)['obs']
        np.testing.assert_allclose(local(m, 6., 5.), (2., 1.))
        np.testing.assert_allclose(lip_xy(m), (6.95, 8.))
        for y in [-.2, .2]:
            m = frame(0, y=y)['obs']
            _, task = path_vector(m, LegCursor().project(m, leg()))
            self.assertAlmostEqual(task[0], y)

    def test_yaw_unwrap_and_cursor_jump(self):
        path = leg(forward=False, n=2)
        path['geometry']['poses'][0][2] = pi-.1
        path['geometry']['poses'][1][2] = -pi+.1
        c = LegCursor()
        poses = c.project(frame(0)['obs'], path)[0]
        self.assertAlmostEqual(poses[2, 2], pi)
        del path['geometry']
        self.assertIsNone(c.project(frame(1, x=1.9)['obs'], path))
        with self.assertRaises(ValueError):
            c.project(frame(2)['obs'], dict(path, revision=2))
        self.assertEqual(c.project(frame(3)['obs'], leg(2))[2], 1)

    def test_waiting_cannot_leak_the_next_leg(self):
        e = Encoder(empty_model())
        a = frame(0, 'ToBay')
        a['path_pre'] = dict(leg(), waiting=True)
        row = e.step(a)
        self.assertFalse(row.si[:64].any())
        self.assertEqual(col(row, 'path_valid'), 0)
        b = frame(1, 'ToBay')
        b['path_pre'] = dict(leg(2, False))
        row = e.step(b, [0.]*4, True)
        self.assertEqual(col(row, 'gear'), -1)
        self.assertEqual(col(row, 'guard_changed'), 1)
        self.assertFalse(row.valid.any())

    def test_fresh_face_and_expiry(self):
        f = Face()
        m = frame(5, 'Scan', profile=[dict(x=i*.2, toe_y=6., slope=.7, height=2.)
                                      for i in range(-5, 6)], face_tick=5, scan=[1., 1., -1., 1., 1.])['obs']
        v, valid, _ = f.update(5, m, 'Scan', 0.)
        self.assertTrue(valid)
        self.assertEqual(list(v[4:6]), [0., 0.])
        with self.assertRaises(ValueError):
            f.update(6, m, 'Scan', 0.)
        m.update(x=.5, profile=None, scan=None)
        self.assertAlmostEqual(f.update(7, m, 'Probe', 0.)[0][0], .5)
        self.assertFalse(f.update(806, m, 'Probe', 0.)[1])


class EncoderTests(unittest.TestCase):
    def test_direction_constrained_fit(self):
        states = np.zeros((11, len(OBS)))
        for gear in (1, -1):
            sent = np.zeros((10, 4))
            sent[:, 0] = gear*np.array([.01, .02, .03, .03, .025, .007, 0., 0., 0., 0.])
            args = (states, sent, np.ones(11, bool), np.ones(11), np.zeros(10, bool))
            self.assertLess(gear*windows(*args)['target'][-1, 0], 0.)
            self.assertNotIn('stop_projection', windows(*args))
            out = windows(*args, direction=np.full(11, gear))
            self.assertEqual(out['target'][-1, 0], 0.)
            self.assertTrue(out['stop_projection'][-1])
            self.assertTrue(out['mask'][-1].all())
            sent[-1, 0] = -.001*gear
            out = windows(*args, direction=np.full(11, gear))
            np.testing.assert_array_equal(out['mask'][-1], [False, True, True, True])

    def test_receipt_alignment_and_causal_shadow(self):
        with tempfile.TemporaryDirectory() as folder:
            model = empty_model()
            p = Path(folder)/'model.json'
            p.write_text(json.dumps(model.to_dict()))
            shadow = Shadow(str(Path(folder)/'a'), p)
            expected = []
            e = Encoder(model)
            with self.assertRaises(ValueError):
                shadow.capture(frame(0), [-1]+[0.]*4)
            for k in range(16):
                if k:
                    for bad in (None, [k]+[0.]*4, [k-1, 1.]):
                        with self.assertRaises(ValueError):
                            shadow.capture(frame(k), bad)
                v = [.03*k, .01, .002, -.02] if k else None
                shadow.capture(frame(k), [k-1]+v if k else None)
                shadow.feedback(SimpleNamespace(waiting=(k == 9), reason=''))
                expected.append(e.step(pre_control(frame(k)), v, k == 10).actor)
            shadow.close()
            with np.load(shadow.path, allow_pickle=False) as a:
                np.testing.assert_array_equal(a['tick'], [0, 5, 10, 15])
                np.testing.assert_array_equal(a['observation'], expected[::5])
                self.assertEqual(len(a['elapsed_ms']), 16)
            with self.assertRaises(FileExistsError):
                Shadow(str(Path(folder)/'a'), p)

    def test_fields_and_masks(self):
        self.assertEqual([v[1]-v[0] for v in GROUPS.values()], [64, 12, 24, 22, 16, 12, 10])
        self.assertEqual(len(set(NAMES)), 160)
        self.assertEqual(len(schema()['fields']), 160)
        self.assertEqual(len(labels()), 160)
        self.assertEqual(labels()[142], ('空载响应偏差', '举升合力标准化残差', '1'))
        self.assertEqual(labels()[159][-1], 's')
        state = Encoder(empty_model()).step(pre_control(frame(0)))
        self.assertEqual(state.actor.dtype, np.float32)
        self.assertEqual(state.actor.shape, (160,))
        self.assertFalse(state.si[122:150].any())
        self.assertAlmostEqual(col(state, 'slip'), .25)
        self.assertEqual(slip(-.02, -.08), (0., 0.))
        self.assertAlmostEqual(slip(-.15, -.2)[0], .25)
        self.assertEqual(col(state, 'weight_valid'), 0)
        with self.assertRaises(ValueError):
            normalize(np.full(160, np.nan))

    def test_past_only_and_guard_mask(self):
        e = Encoder(empty_model())
        states = []
        for k in range(10):
            a = None if k == 0 else (.01*k, .02, .03, .04)
            states.append(e.step(frame(k), a, k == 8))
        self.assertFalse(states[5].valid.any())
        self.assertTrue(states[6].valid.all())
        self.assertFalse(states[9].valid.any())
        np.testing.assert_allclose(states[8].si[122:137:5], [.08, .07, .06])
        self.assertEqual(states[8].si[137], 1.)
        self.assertFalse(states[8].si[138:150].any())
        self.assertGreater(states[6].residual[4], states[6].si[142])
        self.assertLess(states[6].si[142], 5.)

    def test_truth_and_current_label_independence(self):
        a, b = Encoder(empty_model()), Encoder(empty_model())
        for k in range(5):
            r = frame(k)
            r2 = copy.deepcopy(r)
            r2['cmd']['speed'] = np.nan
            r2.update(seed=123, truth={'x': 1.e99}, material='stone', remaining_time=10.)
            r2['obs'].update(h03_kg=-1.e6, face_source='S01', hopper_id='H03', hopper_kg=9999.)
            previous = None if k == 0 else [.2, .002, .04, -.01]
            np.testing.assert_array_equal(a.step(pre_control(r), previous).actor,
                                          b.step(pre_control(r2), previous).actor)

    def test_old_measurements_are_invalid(self):
        e = Encoder(empty_model())
        for k in range(5):
            e.step(frame(k), (.1, 0., .02, 0.) if k else None)
        r = frame(5)
        r['obs']['stamp']['nanosec'] = 40000000
        x = e.step(r, [.1, 0., .02, 0.])
        self.assertFalse(x.valid.any())
        self.assertEqual(col(x, 'left_n'), 0.)
        self.assertAlmostEqual(col(x, 'mechanism_age_s'), .01)
        self.assertEqual(col(x, 'velocity_valid'), 0.)
        with self.assertRaises(ValueError):
            e.step(frame(7))
        r = frame(6)
        r['sensor_ticks']['imu'] = 7
        with self.assertRaises(ValueError):
            e.step(r)

    def test_contact_force_dwell_and_retreat(self):
        e = Encoder(empty_model())
        for k in range(180):
            m = frame(k, 'Lower', lift=-.048, curl=-.035, speed=0., wheel_speed=0.)
            if k == 60:
                m['stage_pre'] = 'Scan'
                m['obs']['scan'] = [.5]*5
            if k > 60:
                m['stage_pre'] = 'Probe'
                m['obs'].update(speed=1., wheel_speed=1., left_n=40000., right_n=40000.)
            if k >= 120:
                m['stage_pre'] = 'Breakout'
                m['obs'].update(speed=0., wheel_speed=0., lift=.04, curl=.09)
            s = e.step(m, [0.]*4 if k else None)
            if k == 115:
                self.assertFalse(col(s, 'contact'))
            if k == 119:
                self.assertTrue(col(s, 'contact'))
            if k == 122:
                self.assertFalse(col(s, 'reverse_permitted'))
            if k == 123:
                self.assertTrue(col(s, 'reverse_permitted'))
                self.assertFalse(col(s, 'contact'))

    def test_weight_delayed_and_reset_by_cycle(self):
        e = Encoder(empty_model())
        for k in range(148):
            state = e.step(frame(k, 'Weigh', speed=0., wheel_speed=0., left_n=51000., right_n=51000.),
                           [0.]*4 if k else None)
            self.assertEqual(col(state, 'weight_valid'), float(k >= 147))
        self.assertGreater(col(state, 'weighed_kg'), 600.)
        row = frame(148, 'Start')
        row['cycle_pre'] = 2
        state = e.step(row, [0.]*4)
        self.assertEqual(col(state, 'weight_valid'), 0.)
        self.assertEqual(col(state, 'weighed_kg'), 0.)

    def test_tip_requires_authorization_and_settle(self):
        e = Encoder(empty_model())
        for k in range(180):
            if k < 148:
                m = frame(k, 'Weigh', speed=0., wheel_speed=0., left_n=51000., right_n=51000.)
            else:
                m = frame(k, 'Dock', x=8.70, y=-7.80, speed=0., wheel_speed=0.,
                          lift=.4, curl=.095, lip_height=2.65, heel_height=2.10)
                m['supervisor']['hopper_verified'] = k < 179
            obs = e.step(m, [0.]*4 if k else None)
            self.assertEqual(bool(col(obs, 'tip_permitted')), k in (177, 178))


class EmptyTests(unittest.TestCase):
    def test_ballast_can_never_join_empty_calibration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            file = root/'e11.ballast.csv'
            file.write_text('tick,initial_kg,extra_kg,readback_kg\n0,380,200,580\n11,380,200,580\n')
            self.assertEqual(ledger(file, 200, 10), 380.)
            with self.assertRaises(ValueError):
                ledger(file, 400, 10)
            with self.assertRaises(ValueError):
                ledger(file, 200, 15)
            with self.assertRaisesRegex(ValueError, 'cannot mix'):
                read_empty(root, 'e11')
            file.rename(root/'e00.ballast.csv')
            with self.assertRaisesRegex(ValueError, 'held-out'):
                read_empty(root, 'e00', ballast_check=True)

    def test_four_sustained_postures_are_disjoint(self):
        for trial in PROGRAMS:
            cmd = np.asarray(program(experiments()[trial][1]))
            holds = stations(cmd)
            self.assertEqual(len(np.unique(np.hstack(list(holds.values())))), 100)
            self.assertEqual(holds['carry'][-1], len(cmd)-1)
            for indices in holds.values():
                np.testing.assert_allclose(cmd[indices, :2], 0., atol=1.e-7)
                np.testing.assert_allclose(np.diff(cmd[indices], axis=0), 0., atol=1.e-7)
        with self.assertRaises(ValueError):
            stations(np.zeros((100, 4)))

    def test_hinge_backward_slope_and_invalidation(self):
        h = History()
        for k in range(19):
            m = frame(k, gamma=.2+.0017*k)['obs']
            result = h.push(k, m, [0.]*4 if k else None, mechanism_ok=k != 9)
            self.assertEqual(bool(result.measured[1]), 5 <= k < 9 or k >= 15)
            self.assertAlmostEqual(result.y[1], .17 if result.measured[1] else 0.)
            self.assertEqual(bool(result.valid.all()), 6 <= k < 9 or k >= 16)

    def test_fit_recovery_validation_and_serialization(self):
        rng = np.random.default_rng(122)
        x = rng.normal(size=(300, len(INPUTS)))
        y = x@rng.normal(size=(len(INPUTS), 6)) + 3.
        w, b = ridge(x, y, 1e-8)
        self.assertLess(np.abs(y - (x@w+b)).max(), 1e-5)
        run = lambda key, group: Run(key, group, x, y, np.arange(len(y)), len(y))
        with self.assertRaises(ValueError):
            choose_penalty([run('a', 'fit'), run('b', 'fit'), run('c', 'test')])
        with self.assertRaises(ValueError):
            fit([run('a', 'fit')], [run('a', 'scale'), run('b', 'scale')])
        with tempfile.TemporaryDirectory() as temp:
            p = Path(temp)/'model.json'
            p.write_text(json.dumps(empty_model().to_dict()))
            frozen = Nominal.load(p)
            self.assertFalse(frozen.weights.flags.writeable)
            p.write_text(json.dumps(dict(frozen.to_dict(), hz=20)))
            with self.assertRaises(ValueError):
                Nominal.load(p)

    def test_predictor_uses_lagged_state_only(self):
        h1, h2 = History(), History()
        for k in range(8):
            obs = frame(k)['obs']
            a = (k*.1, .01, .05, -.02) if k else None
            u = h1.push(k, obs, a)
            v = h2.push(k, dict(obs, left_n=1.e5) if k == 7 else obs, a)
        np.testing.assert_array_equal(u.x, v.x)
        self.assertNotEqual(u.y[4], v.y[4])
        np.testing.assert_allclose(u.x[[6, 10, 14]], [.7, .6, .5])
        self.assertFalse(h1.push(8, obs, [-.2, 0., .05, -.02]).valid.any())
        self.assertFalse(h2.push(10, obs, a).valid.any())

    def test_calibration_design(self):
        cases = experiments()
        self.assertEqual([sum(t[0] == role for t in cases.values())
                          for role in ('fit', 'scale', 'test', 'delay')], [8, 3, 3, 4])
        for i in range(14):
            a = np.array(program(i))
            self.assertTrue((abs(np.diff(a, axis=0)).max(axis=0) <= [.018, .014, .00084, .00115]).all())
            self.assertTrue(a[:, 0].min() < 0 < a[:, 0].max())
        with self.assertRaises(ValueError):
            Pilot(SimpleNamespace(sim=False), 'off')

    def test_template_pairing(self):
        trials = design()
        for i in range(1, 11):
            x, y = trials[f'p{i:02}a'], trials[f'p{i:02}b']
            self.assertEqual(x, dict(y, fixture='standard'))
            self.assertEqual(y['fixture'], 'cross')
            self.assertTrue(plan(x['program'])['steps'])
