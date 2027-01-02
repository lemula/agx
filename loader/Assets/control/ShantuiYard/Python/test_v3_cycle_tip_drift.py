import unittest

import numpy as np

from v3_cycle_tip_drift import berth_displacement, compare_history, movement, speeds, violations
from shantui_yard.v3_geometry import local
from shantui_yard.v3_observation import NAMES


class TipDriftTest(unittest.TestCase):
    def setUp(self):
        self.m = dict(valid=True, enabled=True, clear=True, stop=False, speed=.0, wheel_speed=.0,
                      free_height=.07, lip_height=1.8, heel_height=1.8, x=8.69, y=-7.8, yaw=.01, gamma=.02)
        self.q = dict(tick=3600, obs=self.m, supervisor=dict(hopper_verified=True),
                      sensor_ticks=dict(scan=3585, imu=3600, free_height=1800))

    def encoded(self):
        self.assertEqual(tuple(NAMES[112:116]), ('mouth_x_m','mouth_y_m','mouth_sin','mouth_cos'))
        self.assertEqual(NAMES[150], 'localization_valid')
        x = np.zeros((15,160))
        x[:,150] = 1.
        for j,a in enumerate(np.linspace(-.2,.2,len(x))):
            m = dict(yaw=a,x=8.70,y=-7.8)
            x[j,112:114] = np.array(local(m,12.8,-7.8))/30.
            x[j,114:116] = [-np.sin(a),np.cos(a)]
        return x

    def test_rotation_only_and_invalid_history(self):
        x = self.encoded()
        x[7,150] = 0.
        i, v = berth_displacement(x)
        self.assertEqual(i.tolist(),[6,14])
        np.testing.assert_allclose(v,0.,atol=1.e-9)
        x[0,115] = .5
        with self.assertRaises(ValueError):
            berth_displacement(x)

    def test_history_timing_and_direction(self):
        x = np.tile(self.encoded()[7],(8,1))
        x[6:,112:114] -= np.array([.008,-.006])/30.
        i, v = berth_displacement(x)
        self.assertEqual(i.tolist(),[6,7])
        np.testing.assert_allclose(v,[[8.,-6.]]*2,atol=1.e-10)
        np.testing.assert_array_equal(v[:1],berth_displacement(x[:-1])[1])
        truth = np.zeros((8,2))
        truth[7,0] = .01
        result = compare_history(x,np.arange(100,140,5),truth)
        self.assertEqual((result['first_observed'],result['first_physical'],result['both']),(130,135,1))
        self.assertEqual(compare_history(x[:6],np.arange(0,30,5),truth[:6]),dict(windows=0))
        with self.assertRaises(ValueError):
            compare_history(x,np.arange(100,140,5)+1,truth)

    def test_latch_is_relative_to_berth(self):
        self.assertEqual(violations(self.q,-7.8),[])
        self.m.update(x=8.801)
        self.assertEqual(violations(self.q,-7.8),['x'])
        self.m.update(x=8.799, yaw=-.053, speed=-.0402)
        self.assertEqual(violations(self.q,-7.8),['speed','yaw'])

    def test_latch_uses_event_validity_and_occluded_age(self):
        self.q['sensor_ticks'].update(scan=3584,free_height=1799)
        self.q['supervisor']['hopper_verified'] = False
        self.m.update(heel_height=1.74)
        self.assertEqual(violations(self.q,-7.8),['scan','depth','hopper','rim'])

    def test_endpoints_distinct_from_maximum_sweep(self):
        data = [(150,8.69,-7.8,8.69,-7.8,-7.8), (155,8.81,-7.75,8.8,-7.75,-7.8),
                (157,8.69,-7.8,8.69,-7.8,-7.8)]
        q = movement(data)
        self.assertAlmostEqual(q['max_abs_x_mm'],110.)
        self.assertAlmostEqual(q['change_mm'],0.)
        self.assertAlmostEqual(q['max_change_mm'],130.)
        self.assertAlmostEqual(q['max_estimation_mm'],10.)
        with self.assertRaises(ValueError):
            movement([*data,data[-1]])

    def test_body_motion_with_stopped_wheels(self):
        v = np.array([-.025,.040,.041,.0401])
        est = np.array([0.,.024,.025,.0])
        q = speeds(v,est,np.zeros(4),np.zeros((4,2)))
        self.assertEqual(q['masked_25'],3)
        self.assertEqual(q['masked_40'],1)
        self.assertEqual(q['maximum_command_mps'],0.)
        self.assertEqual(q['peak_body_mps'],.041)
        with self.assertRaises(ValueError):
            speeds(v,est,np.ones(3),np.zeros((4,2)))
