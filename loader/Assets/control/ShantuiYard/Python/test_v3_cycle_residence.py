import unittest

from v3_cycle_residence import STAGES, GROUP, suffix, lower, steps, contrast


def receipt():
    return [dict(tick=i, accepted=str(int(i < len(STAGES))), stage=stage,
                 speed='0', rate_cmd='.007', speed_cmd='.001', lift='.070', curl='.095')
            for i,stage in enumerate((*STAGES[1:],'Parking','Complete'))]


def record(v):
    data = {k:1 for k in GROUP}
    data['settle'] = v
    return dict(grouped=data, lower=dict(to_pose=v-1,after_pose=1),ticks=sum(data.values()))


class Residence(unittest.TestCase):
    def test_final_suffix(self):
        self.assertEqual(suffix([]),0)
        self.assertEqual(suffix([1,1,1]),3)
        self.assertEqual(suffix([1,0,1,1]),2)
        self.assertEqual(suffix([1,1,0]),0)

    def test_no_final_pose(self):
        rows = [dict(receipt()[0],lift='.080',speed_cmd='.2')]
        v = lower(rows)
        self.assertEqual((v['to_pose'],v['after_pose'],v['pose_but_request']),(1,0,0))

    def test_denominator(self):
        a = receipt()[0]
        v = lower([a,dict(a,curl='.08'),dict(a,speed='-.025',speed_cmd='-.01'),a])
        self.assertEqual((v['after_pose'],v['after_slow'],v['pose_and_slow']),(2,1,1))
        self.assertEqual((v['pose_but_fast'],v['pose_but_request']),(1,1))

    def test_pre_state(self):
        r = receipt()
        r[STAGES.index('LowerClear')]['speed'] = '-.2'
        d = dict.fromkeys(STAGES,1)
        self.assertEqual(steps(r,d,len(STAGES))['start_speed'],.2)
        for altered in (r[:-1],r+[r[-1]],r[1:],r[:5]+r[6:]):
            with self.assertRaises(ValueError):
                steps(altered,d,len(STAGES))
        r[3]['stage']='Tip'
        with self.assertRaises(ValueError):
            steps(r,d,len(STAGES))

    def test_disjoint(self):
        with self.assertRaises(ValueError):
            contrast({'a':record(1)},{'x':{'b':record(1)}},['a','b'])

    def test_matched(self):
        d = contrast({'a':record(2),'c':record(4)},
                     {'x':{'a':record(8),'b':record(9)},'y':{'a':record(3),'c':record(1)}},
                     ['a','b','c'])
        self.assertEqual((d['assigned'],d['matched'],d['whole']['total']),(6,3,4))
        self.assertEqual(d['groups']['settle']['total'],4)
        self.assertEqual(d['whole']['median'],1)
