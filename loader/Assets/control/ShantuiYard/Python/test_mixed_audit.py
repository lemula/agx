"""Exercise mixed-run acceptance independently of ROS and Unity."""
import base64
import json
from math import pi
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from check_avoidance import read
from check_mixed import audit, check_crossings, check_task, gate, replay, traffic


class MixedTask(unittest.TestCase):
    def setUp(self):
        cycles = []
        for n, (x, yaw) in enumerate([(-12.3, 90.), (.05, 90.), (-14.85, 89.9), (-2.55, 90.5)]):
            source, hopper = ('S01','H04') if n%2 == 0 else ('S02','H03')
            entry = dict(gate_x=x, target_xz=[x,2.2], target_yaw_deg=yaw)
            cycles.append(dict(cycle=n+1, source=source, hopper=hopper, entry=entry))
        self.report = dict(passed=True, cycles=cycles, delivered=4, final_stage='Full',
                           remaining=4, capacity_stop={'receiver':'H03'},
                           transit=dict(entry_distance_m=10., actual_start_xzyaw=(4.,-15.5,.45)))

    def test_both_materials_and_offsets(self):
        check_task(self.report)
        self.assertEqual([gate(c) for c in self.report['cycles']], [-12.25,.05,-14.80,-2.55])

    def test_reject_skipped_drive_or_no_capacity_stop(self):
        for fields in (dict(final_stage='Complete'), dict(capacity_stop=None),
                       dict(remaining=0),
                       dict(transit=dict(entry_distance_m=0., actual_start_xzyaw=(4.,-15.,.4))),
                       dict(transit=dict(entry_distance_m=10., actual_start_xzyaw=(-12.25,-5.58,pi/2)))):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                check_task(dict(self.report, **fields))

    def test_reject_grouped_or_fixed_entries(self):
        a,b,c,d = self.report['cycles']
        with self.assertRaisesRegex(ValueError, 'alternate'):
            check_task(dict(self.report, cycles=[a,c,b,d]))
        c['entry']['target_yaw_deg'] = a['entry']['target_yaw_deg']
        with self.assertRaisesRegex(ValueError, 'variation'):
            check_task(self.report)

    def test_dispatch_failure_precedes_extra_checks(self):
        failed = dict(passed=False, errors=['Wrong hopper'])
        with patch('check_mixed.dispatch', return_value=failed):
            self.assertEqual(audit('missing.csv','unknown.json'), failed)

    def test_both_first_visits_must_avoid_opposite_crossings(self):
        cycles = self.report['cycles']
        east = dict(cycle=1, stage='ExitBay', tracked_dx_m=1.2, nominal_replay_gap_m=.01)
        west = dict(east, cycle=2, tracked_dx_m=-.8)
        check_crossings([east, west], cycles)
        for changed in [[], [dict(west, cycle=4)], [dict(west, tracked_dx_m=1.)],
                        [dict(west, nominal_replay_gap_m=.4)], [dict(west, stage='ExitDock')]]:
            with self.subTest(changed=changed), self.assertRaisesRegex(ValueError, 'S02'):
                check_crossings([east, *changed], cycles)

    def test_lidar_replay_rejects_stale_packet_or_wrong_angle(self):
        # Planar 0.66 slope sampled across the bucket and both shoulders.
        cloud = np.array([[7.1+s, .05-x/5., .66*s] for x in range(-18,19)
                          for s in np.arange(.1,2.,.04)], dtype='<f4')
        packet = dict(reach=5., cloud=base64.b64encode(cloud.tobytes()).decode())
        cycle = self.report['cycles'][1]
        cycle['lane_x'] = .05
        rows = [dict(cycle=2, stage=stage, tick=t, est_x=.05, est_y=-4.9, est_yaw=pi/2,
                     entry_x=.05, entry_y=2.2, entry_yaw=pi/2, entry_curl=-.035, face_slope=.66)
                for t,stage in [(31,'Approach'),(130,'Seal'),(135,'Seal')]]
        with TemporaryDirectory() as directory:
            path = Path(directory)/'run.csv'
            for t in (31,131):
                out = path.with_name(f'run_frame_{t}.json')
                out.write_text(json.dumps(dict(packet,tick=t)))
            self.assertEqual(replay(path, rows, [cycle])[0]['post_tick'], 131)
            rows[0]['entry_yaw'] += .01
            with self.assertRaisesRegex(ValueError, 'raw lidar'):
                replay(path, rows, [cycle])
            rows[0]['entry_yaw'] -= .01
            out.write_text(json.dumps(dict(packet,tick=31)))
            with self.assertRaisesRegex(ValueError, 'Wrong cloud'):
                replay(path, rows, [cycle])


class DetourChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse the repository's AGX crossing as a geometry fixture only.
        # This earlier single-material trial cannot pass the mixed task audit.
        path = Path(__file__).resolve().parents[1]/'Reports/coordination_run1.csv'
        data = read(path)
        i = np.flatnonzero((data['cycle'] == 1) & np.isin(data['stage'], ('ExitBay','EnterDock')))
        cls.rows = [{k:v[j] for k,v in data.items()} for j in i]
        cls.cycles = [dict(cycle=1, source='S02', hopper='H03', entry={'gate_x':.05})]

    def test_geometry_and_recovery(self):
        series = []
        result = traffic(self.rows, self.cycles, series=series)
        self.assertEqual(len(series), 1)
        event = result['detours'][0]
        self.assertLess(event['nominal_replay_gap_m'], .20)
        self.assertGreater(event['min_gap_m'], .20)
        self.assertGreater(event['peak_offset_m'], .40)
        self.assertGreater(event['rejoined_travel_m'], .25)
        self.assertLess(event['first_detour_s'], event['rejoin_s'])

    def test_reject_collision_disabled_or_desynchronized_agx(self):
        for values in (dict(hits=1), dict(traffic_hits=1), dict(agx_active=0), dict(moving=0),
                       dict(agx_x=5.), dict(agx_x=.05, truth_x=.05, agx_y=-4., truth_y=-4.)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                traffic([dict(self.rows[0], **values), *self.rows[1:]], self.cycles)

    def test_reject_wait_only_missing_track_or_no_motion(self):
        for values in (dict(detour=0,waiting=1), dict(obs_r=0), dict(obs_vx=0.,obs_vy=0.),
                       dict(speed=0.), dict(solves=0.), dict(replans=0.)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                traffic([dict(r, **values) for r in self.rows], self.cycles)

    def test_reject_return_flag_without_recovery(self):
        changed = [dict(r, detour=1) if r['stage']=='EnterDock' else r for r in self.rows]
        with self.assertRaisesRegex(ValueError, 'sustained'):
            traffic(changed, self.cycles)

    def test_reject_unrelated_moving_target(self):
        rows = [dict(r, agx_y=r['agx_y']-12., truth_y=r['truth_y']-12., obs_y=r['obs_y']-12.)
                for r in self.rows]
        with self.assertRaisesRegex(ValueError, 'unmodified'):
            traffic(rows, self.cycles)


if __name__ == '__main__':
    unittest.main()
