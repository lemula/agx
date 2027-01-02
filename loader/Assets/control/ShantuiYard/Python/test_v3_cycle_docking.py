import copy
import unittest

from v3_cycle_docking import handover, readiness, span, summary


def dock(n=30):
    seq=[]
    truth={}
    measured={}
    for i in range(n):
        obs=dict(x=8.70,y=1.,yaw=.01,gamma=.01,speed=0.,wheel_speed=0.,lift=.4,curl=.095,
                 heel_height=2.,lip_height=2.,stop=False,enabled=True,valid=True,clear=True,
                 free_height=.45,hopper_kg=0.,hopper_id='H04')
        if i%5==0:
            measured[i]=float(i>=29)
            truth[i]=dict(x=8.70,y=1.,yaw=.01)
        seq.append(dict(obs=obs,cmd=dict(speed=0.,rate=.009,stage='Tip' if i==n-1 else 'Dock'),
                        stage_pre='Dock',tick=i,supervisor=dict(dock_y=1.,hopper_verified=True),
                        sensor_ticks=dict(imu=i,scan=i-i%10,free_height=0)))
    return seq,measured,truth,1.,'H04',610.


class DockingChecks(unittest.TestCase):
    def test_hold_on_rejection_is_not_a_valid_action(self):
        rows=[dict(stage_pre='ReturnPark',cmd=dict(speed=-.012364,rate=.001,
              stage='Parking' if i==4 else 'ReturnPark'))for i in range(5)]
        rows.append(dict(stage_pre='Parking',cmd=dict(speed=0.,rate=0.,stage='Fault')))
        stop=handover(rows,5)
        self.assertTrue(stop['infeasible'])
        self.assertFalse(stop['next_accepted'])
        self.assertAlmostEqual(stop['margin_mm_s'],-3.864)
        with self.assertRaises(ValueError):
            handover(rows,6)
        rows[4]['cmd'].update(speed=.0085,rate=.014)
        rows[5]['cmd']['stage']='Parking'
        self.assertFalse(handover(rows,6)['infeasible'])
        self.assertIsNone(handover(rows,4))

    def test_two_clocks_and_trigger(self):
        a=readiness(*dock())
        self.assertEqual(a['trigger'],1)
        self.assertEqual(a['observation_permits'],0)
        self.assertEqual(a['permit_edges'],1)
        self.assertEqual(a['slow_edges'],1)
        self.assertEqual(a['transition']['tick'],29)
        self.assertEqual(a['closest']['truth20_mrad'],0.)
        self.assertEqual(summary([a,None])['observed'],1)
        self.assertEqual(summary([None])['mean_sec'],None)

    def test_no_speed_reset_shortcut_and_no_missing_fire(self):
        for field,v in [('speed',.025),('x',8.726),('yaw',.0121),('x',8.706)]:
            args=dock()
            args[0][19]['obs'][field]=v
            with self.assertRaises(ValueError):
                readiness(*args)
            args[0][-1]['cmd']['stage']='Dock'
            out=readiness(*args)
            self.assertEqual(out['stable_edges'],0)
            self.assertEqual(out['trigger'],0)
        a=dock()
        a[0][-1]['cmd']['stage']='Dock'
        with self.assertRaises(ValueError):
            readiness(*a)

    def test_do_not_substitute_decimated_truth_or_carry_a_permission(self):
        a=dock(35)
        a[0][29]['cmd']['rate']=.0101
        a[0][33]['obs']['yaw']=.014
        a[0][-1]['cmd']['stage']='Dock'
        r=readiness(*a)
        self.assertEqual(r['permit_hold_xy'],1)
        self.assertEqual(r['permit_hold_yaw'],0)
        self.assertAlmostEqual(r['closest']['yaw_mrad'],4.)
        self.assertAlmostEqual(r['closest']['truth20_mrad'],0.)
        b=copy.deepcopy(a)
        b[1][30]=0.
        with self.assertRaises(ValueError):
            readiness(*b)
        b[0][27]['obs']['y']=1.11
        self.assertEqual(readiness(*b)['permit_edges'],0)

    def test_unwrap_and_time_discontinuity(self):
        d,yaw=span([[1.,1.,3.1415],[1.,1.,-3.1415]])
        self.assertLess(yaw,.0002)
        self.assertEqual(d,0.)
        args=dock()
        args[0].pop(11)
        with self.assertRaises(ValueError):
            readiness(*args)


if __name__=='__main__':
    unittest.main()
