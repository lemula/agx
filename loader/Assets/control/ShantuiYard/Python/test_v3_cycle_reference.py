"""B0 ledger and physical-window regressions. No simulator or saved run required."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import v3_cycle_reference as ref
from v3_cycle_run import freeze


class ReferenceLedger(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.nominal = self.root/'nominal.json'
        self.nominal.write_text('{}')
        self.spec = ref.trial('S', 'sand', 1.03, 9876)
        self.p = self.root/'batch/r01'
        freeze(self.p.parent, None, self.nominal, {'r01': self.spec}, 'pilot', teacher=True)
        self.protocol = self.p.parent/'protocol.json'
        self.design = json.loads(self.protocol.read_text())
        self.refresh()

    def refresh(self):
        self.protocol.write_text(json.dumps(self.design))
        ref._file(self.p, 'run.json').write_text(json.dumps(dict(
            name='r01', protocol_sha256=ref.digest(self.protocol), unity=1)))

    def test_controller_identity_and_protocol_binding(self):
        self.assertEqual(ref._evidence(self.p, self.nominal)[:2], (self.spec, 1))
        for key, changed in [('actor', 'policy'), ('teacher', False), ('max_ticks', 15501),
                             ('scope', 'cut'), ('rate_hz', 100)]:
            with self.subTest(key=key), patch.dict(self.design, {key: changed}):
                self.refresh()
                with self.assertRaises(ValueError):
                    ref._evidence(self.p, self.nominal)
        with patch.dict(self.design['trials']['r01'], sample=44):
            self.refresh()
            with self.assertRaises(ValueError):
                ref._evidence(self.p, self.nominal)
        self.refresh()
        self.protocol.write_text(self.protocol.read_text()+'\n')
        with self.assertRaisesRegex(ValueError, 'run or model'):
            ref._evidence(self.p, self.nominal)
        self.refresh()
        ref._file(self.p, 'drive.csv').write_text('unexpected')
        with self.assertRaises(ValueError):
            ref._evidence(self.p, self.nominal)

    def test_fault_constructor_can_clear_only_the_last_solve_count(self):
        step = ref.plan('S')['steps'][0]
        truth = [dict(source='S02', receiver='H03', sensor_seed=9876, start_x=-10.,
                      start_y=-12.8, start_yaw=0., solves=i, stage='ToBay') for i in range(4)]
        truth[-1].update(stage='Fault', solves=0.)
        ref._assignment(step, self.spec, truth)
        for row, change in [(truth[2], dict(solves=0)), (truth[-1], dict(stage='Complete')),
                            (truth[1], dict(sensor_seed=9877)), (truth[0], dict(start_y=-12.7)),
                            (truth[1], dict(receiver='H04')), (truth[1], dict(solves=.5))]:
            with self.subTest(change=change), patch.dict(row, change), self.assertRaises(ValueError):
                ref._assignment(step, self.spec, truth)

    def test_shadow_receives_only_previous_action_and_checks_every_clock(self):
        rows = [dict(supervisor={'teacher': ref.TEACHER}, cmd=dict(waiting=i == 1, reason=''))
                for i in range(6)]
        exe = [dict.fromkeys((a+'_cmd' for a in ref.ACT), j+1.) for j in range(5)]
        calls = []

        def step(row, previous, changed):
            calls.append((previous, changed))
            return SimpleNamespace(actor=np.zeros(160, np.float32))

        encoder = SimpleNamespace(step=step, work=SimpleNamespace(contact_tick=None, weigh_tick=None))
        x = np.zeros((2, 160), np.float32)
        fields = dict(tick=[0, 5], observation=x, elapsed_ms=np.ones(6), nominal_sha256=ref.digest(self.nominal))

        def process():
            np.savez(ref._file(self.p, 'shadow.npz'), **fields)
            return ref._shadow(self.p, self.nominal, rows, exe)

        with patch.object(ref.Nominal, 'load', return_value=None), patch.object(
                ref, 'Encoder', return_value=encoder), patch.object(ref, 'pre_control', side_effect=lambda row: row):
            self.assertEqual(process()[1]['vectors'], 2)
            self.assertEqual(calls[0], (None, False))
            self.assertEqual(calls[2], ([2.]*4, True))
            self.assertEqual(calls[5], ([5.]*4, False))
            with patch.dict(fields, tick=[0, 4]), self.assertRaises(ValueError):
                process()
            with patch.dict(fields, action=np.zeros((2, 4))), self.assertRaises(ValueError):
                process()
            with patch.dict(rows[2], travel={}), self.assertRaises(ValueError):
                process()
            x[1, 138] = 5.e-7
            process()
            x[1, 110] = 5.e-7
            with self.assertRaisesRegex(ValueError, 'replay mismatch'):
                process()


class PhysicalChecks(unittest.TestCase):
    def test_measured_gain_survives_a_failed_return_but_requires_both_stable_windows(self):
        step = ref.plan('S')['steps'][0]
        rows = [dict(stage_pre='Dock', obs=dict(hopper_kg=140.))]
        for _ in range(100):
            rows.append(dict(stage_pre='Verify', obs=dict(speed=0., lift=.07, curl=.095, hopper_kg=960.)))
        truth = [dict(tick=0, stage='Tip', h03_kg=140., h03_inside=141.)]
        for k in range(5, 101, 5):
            truth.append(dict(tick=k, stage='Verify', speed=0., lift=.07, curl=.095, h03_kg=960.,
                              h03_inside=960., carried_kg=1., bucket_kg=0.))
        truth.append(dict(tick=101, stage='Fault', h03_kg=961.))
        measured = ref._inventory(step, rows, truth)
        self.assertEqual(measured['kg'], 820.)
        self.assertEqual(measured['particles_kg'], 819.)
        self.assertEqual(measured['last_scale_gain_kg'], 821.)
        self.assertIsNone(ref._inventory(step, rows[:-1], truth)['kg'])
        with patch.dict(rows[35]['obs'], hopper_kg=985.):
            self.assertIsNone(ref._inventory(step, rows, truth)['kg'])
        with patch.dict(truth[5], h03_kg=985.):
            self.assertIsNone(ref._inventory(step, rows, truth)['kg'])

    def test_independent_projection_and_low_carry_include_no_lpv_stop_gate(self):
        rows, exe, truth = [], [], []
        for k in range(15):
            path = dict(revision=1)
            if not k:
                path['geometry'] = dict(arc=[0., 1.], poses=[[0., 0., 0., 0.], [1., 0., 0., 0.]])
            rows.append(dict(stage_pre='EnterDock', path_pre=path))
            exe.append(dict(lift=.071 if k < 10 else .14, curl=.112))
            if not k % 5:
                truth.append(dict(tick=k, x=.02*k, y=.03, yaw=0., gamma=0., lip_x=5., lip_z=.03))
        x = np.zeros((3, 160), np.float32)
        x[:, 68] = np.array([5.3, 5., 4.9])/30.
        metrics = ref._travel(rows, exe+[{}], truth, x)
        self.assertAlmostEqual(metrics['truth_lateral_rmse_m']['haul'], .03)
        self.assertEqual(metrics['carry_steps'], 10)
        self.assertAlmostEqual(metrics['lift_mm'], 1.)
        self.assertIsNone(metrics['empty_lift_mm'])

    def test_off_grid_dock_transition_replaces_previous_leg_distance(self):
        path = dict(revision=2, s=0., length=10., forward=True, speed_limit=1., stop_at_end=False, geometry=dict(
            arc=[0., 10.], poses=[[0., 0., 0., 0.], [10., 0., 0., 0.]]))
        rows = [dict(stage_pre='Prepare') for _ in range(3)]
        rows += [dict(stage_pre='EnterDock', obs=dict(x=0., y=0., speed=0.),
                      path_pre=path if k == 3 else {'revision':2}) for k in range(3, 10)]
        exe = [dict(lift=.073 if k == 4 else .070, curl=.112) for k in range(10)]
        x = np.zeros((2, 160), np.float32)
        x[1, 68] = 9./30.
        with patch.object(ref, 'spatial_errors', return_value=[]):
            stats = ref._travel(rows, exe+[{}], [], x)
        self.assertEqual(stats['carry_steps'], 7)
        self.assertEqual(stats['lift_tick'], 4)
        self.assertAlmostEqual(stats['lift_mm'], 3.)

    def test_deadline_requires_strictly_less_than_155_seconds_and_original_dispatch(self):
        # Isolate the time gate. The real LPV result remains a separate requirement.
        metadata = dict(contact_tick=2032, weigh_tick=3093, estimate_kg=802.)
        stats = dict(truth_lateral_rmse_m=dict.fromkeys(ref.TRANSIT, .02),
                     lift_mm=.02, curl_mm=.01, empty_lift_mm=.03, empty_curl_mm=.04,
                     carry_steps=1100, empty_carry_steps=1200)
        inventory = dict(tipped=True, kg=955., receipt_gain_kg=955.)
        dispatch = dict(task_completed=True, transit=dict(final_hold_s=.5))
        truth = [dict(stage='Seal', estimate_kg=802., solves=603)]
        row = dict(stage_pre='Parking', obs=dict(enabled=True, valid=True, clear=True, stop=False))
        q = dict(hits=0., emergency=0., traffic_hits=0., left_n=24000., right_n=22000.,
                 curl_n=12000., gamma=0., split=0., stage='Complete')

        def score(n):
            return ref._physical({}, [row]*(n+1), [q]*(n+1), truth, 'trace', 'target', None, metadata)

        with patch.object(ref.dispatch, 'audit', return_value=dispatch) as audit, patch.object(
                ref, '_travel', return_value=stats), patch.object(ref, '_inventory', return_value=inventory):
            self.assertTrue(score(15499)['pass'])
            audit.assert_called_once_with('trace', 'target')
            late = score(15500)
            self.assertFalse(late['pass'])
            self.assertEqual(late['kg'], 955.)
            self.assertIn('Cycle timeout', late['reason'])
            with patch.dict(dispatch, task_completed=False, errors=['Missing LPV-MPC solves']):
                self.assertIn('Missing LPV-MPC solves', score(15499)['reason'])
            with patch.dict(q, hits=1):
                self.assertFalse(score(15499)['pass'])


if __name__ == '__main__':
    unittest.main()
