"""Exercise the independent dispatch checks without ROS, Unity or recorded logs."""
from math import pi
import unittest

from check_dispatch import PARK, ROUTE_FIELDS, audit_bite, audit_stop, audit_transit


class TransitAudit(unittest.TestCase):
    def setUp(self):
        # Short collinear fixture exercises timestamps and geometry only.
        self.bay = dict(lane_x=-4., scan_y=-12.8, scan_yaw=0.)
        self.rows = []
        route = dict(zip(ROUTE_FIELDS, (-5., -12.8, 0.) + PARK))
        def add(stage, x, speed=0.):
            i = len(self.rows)
            self.rows.append(dict(route, tick=5*i, stage=stage, x=x, y=-12.8, yaw=0.,
                                  speed=speed, ref_x=x, ref_y=-12.8, solves=i//4,
                                  lift=.070, curl=.095))
        add('Prepare', -5.)
        for i in range(20):
            add('ToBay', -5.+i*.05, 1.)
        add('Start', -4.)
        for i in range(120):
            add('ReturnPark', -4.-i*.05, -1.)
        for _ in range(10):
            add('Parking', -10.)
        add('Complete', -10.)

    def test_transfers(self):
        result = audit_transit(self.rows, self.bay)
        self.assertEqual(result['entry_distance_m'], 1.)
        self.assertEqual(result['park_error_m'], 0.)
        self.assertEqual(result['final_hold_s'], .50)

    def test_reject_pose_jump(self):
        self.rows[5]['x'] += .5
        with self.assertRaisesRegex(ValueError, 'Discontinuous'):
            audit_transit(self.rows, self.bay)

    def test_reject_inconsistent_targets(self):
        for field in ('start_x', 'park_yaw'):
            changed = [dict(r, **{field: r[field] + .2}) for r in self.rows]
            with self.subTest(field=field), self.assertRaises(ValueError):
                audit_transit(changed, self.bay)

    def test_reject_missing_access_or_return(self):
        for stage in ('ToBay', 'ReturnPark'):
            changed = [dict(r, stage='Other') if r['stage']==stage else r for r in self.rows]
            with self.subTest(stage=stage), self.assertRaises(ValueError):
                audit_transit(changed, self.bay)

    def test_reject_moving_or_short_stop(self):
        for rows in (self.rows[:-10]+self.rows[-1:],
                     self.rows[:-2]+[dict(self.rows[-2],speed=.03), self.rows[-1]]):
            with self.assertRaisesRegex(ValueError, 'Unstable parking'):
                audit_transit(rows, self.bay)

    def test_already_parked_with_prefilled_receiver(self):
        route = dict(zip(ROUTE_FIELDS, PARK+PARK))
        rows = [dict(r,**route) for r in self.rows[-11:]]
        rows.insert(0,dict(rows[0],stage='Prepare',tick=0))
        rows[-1]['stage'] = 'Full'
        result = audit_transit(rows, self.bay, prefilled=True)
        self.assertIsNone(result['bay_arrival_s'])
        self.assertEqual(result['return_distance_m'], 0.)
        with self.assertRaisesRegex(ValueError, 'Missing first bay'):
            audit_transit(rows, self.bay)


def target():
    return dict(entry_x=-1.98, entry_y=2.8, entry_yaw=pi/2+.01, entry_curl=-.033,
                face_slope=.85, face_tick=300.)


class EntryAudit(unittest.TestCase):
    def setUp(self):
        self.part = {}
        for i, (stage, z) in enumerate([('Approach', -.20), ('Probe', 2.79),
                                        ('Cut', 3.), ('Fill', 3.8)]):
            sample = dict(target(), x=-1.90, y=z-4.9, yaw=pi/2, gamma=.009,
                          lip_x=-2.03, lip_z=z, toe_m=3., toe_y=2.8,
                          tick=300.+5*i, cloud_tick=300., curl=-.0331)
            self.part[stage] = [sample]

    def test_dynamic_gate_and_front_heading(self):
        entry = audit_bite(self.part, 'S02')
        self.assertAlmostEqual(entry['gate_x'], -1.901, places=4)
        self.assertLess(entry['yaw_error_deg'], .06)
        self.assertEqual(entry['lip_xz'], [-2.03, 2.79])
        self.assertEqual(entry['curl_error_mm'], .1)

    def test_reject_reused_or_switched_profile(self):
        self.part['Approach'][0]['face_tick'] -= 1
        with self.assertRaisesRegex(ValueError, 'Stale'):
            audit_bite(self.part, 'S02')
        self.part['Approach'][0]['face_tick'] += 1
        self.part['Cut'][0]['entry_yaw'] += .0001
        with self.assertRaisesRegex(ValueError, 'changed'):
            audit_bite(self.part, 'S02')

    def test_reject_missed_entry_or_wrong_bay(self):
        with self.assertRaisesRegex(ValueError, 'Implausible'):
            audit_bite(self.part, 'S01')
        for key, value in [('gamma', .09), ('lip_x', -1.7), ('curl', -.025)]:
            with self.subTest(key):
                sample = dict(self.part['Probe'][0], **{key: value})
                with self.assertRaisesRegex(ValueError, 'missed'):
                    audit_bite(dict(self.part, Probe=[sample]), 'S02')


class CapacityAudit(unittest.TestCase):
    def setUp(self):
        self.steps = [dict(hopper='H03')]*8
        self.rows = [dict(target(), stage=s, tick=12500+5*i, requested=8, delivered=4, cycle=4,
                          capacity_stop=int(i > 0), receiver='H03', h03_kg=3355., depth_m=.36)
                     for i, s in enumerate(('Verify', 'ReturnPark', 'Parking', 'Full'))]

    def test_four_of_eight_mass_or_depth(self):
        result = audit_stop(self.rows, self.steps)
        self.assertEqual(result['scale_kg'], 3355.)
        self.assertEqual(result['trigger_s'], 125.05)
        result = audit_stop([dict(r,h03_kg=3050.,depth_m=.25) for r in self.rows], self.steps)
        self.assertEqual(result['free_m'], .25)

    def test_reject_false_stop_and_missing_latch(self):
        for diff in [dict(h03_kg=3150., depth_m=.26), dict(capacity_stop=0),
                     dict(requested=4), dict(receiver='H04'), dict(h03_kg=4501.)]:
            changed = [self.rows[0],dict(self.rows[1], **diff),*self.rows[2:]]
            with self.subTest(diff), self.assertRaises(ValueError):
                audit_stop(changed, self.steps)
        with self.assertRaises(ValueError):
            audit_stop([dict(r,delivered=8) for r in self.rows], self.steps)

    def test_full_next_receiver_during_review(self):
        self.steps[4] = dict(hopper='H04')
        rows = [dict(r, h03_kg=1100., h04_kg=3300., capacity_id=4) for r in self.rows]
        rows[0]['stage'] = 'Review'
        result = audit_stop(rows,self.steps)
        self.assertEqual(result['receiver'], 'H04')
        self.assertIsNone(result['free_m'])
        rows[1]['h04_kg'] = 2100.
        with self.assertRaises(ValueError):
            audit_stop(rows,self.steps)

    def test_prefilled_receiver(self):
        rows = [dict(r,cycle=1,delivered=0,bucket_kg=0.) for r in self.rows]
        rows[0]['stage'] = 'Prepare'
        self.assertEqual(audit_stop(rows, self.steps)['receiver'], 'H03')
        self.assertEqual(audit_stop(rows[:1]+rows[2:], self.steps)['receiver'], 'H03')
        rows[0]['stage'] = 'Cut'
        with self.assertRaisesRegex(ValueError, 'Unexpected work'):
            audit_stop(rows, self.steps)

    def test_full_on_channel_change(self):
        self.steps[4] = dict(hopper='H04')
        rows = [dict(r,cycle=5,bucket_kg=0.,receiver='H04',h04_kg=3450.,capacity_stop=1)
                for r in self.rows]
        rows[0]['stage'] = 'Prepare'
        rows.insert(0,dict(rows[0],stage='Start',capacity_stop=0))
        self.assertEqual(audit_stop(rows, self.steps)['receiver'], 'H04')
        rows[1]['capacity_stop'] = 0
        with self.assertRaisesRegex(ValueError, 'handoff'):
            audit_stop(rows, self.steps)

    def test_receiver_full_after_initial_access(self):
        for access in [['Prepare'], ['Prepare','ToBay']]:
            stages = access + ['Start','Prepare','ReturnPark','Parking','Full']
            rows = [dict(self.rows[0],stage=s,cycle=1,bucket_kg=0.,delivered=0,
                         capacity_stop=int(i>len(access))) for i,s in enumerate(stages)]
            self.assertEqual(audit_stop(rows, self.steps)['cycle'], 1)
            rows.insert(-3, dict(rows[-3], stage='Lower'))
            with self.assertRaisesRegex(ValueError, 'Unexpected work'):
                audit_stop(rows, self.steps)


if __name__ == '__main__':
    unittest.main()
