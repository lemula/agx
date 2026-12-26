"""Exercise the independent transit checks without ROS, Unity or recorded logs."""
import unittest

from check_dispatch import PARK, ROUTE_FIELDS, audit_transit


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


if __name__ == '__main__':
    unittest.main()
