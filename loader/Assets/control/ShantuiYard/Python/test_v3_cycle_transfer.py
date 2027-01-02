import unittest
from v3_cycle_transfer import coverage, relative


def row(x,y,seed=1,k='S',medium='wet'):
    replay = None if y is None else dict(predicted_kg=dict(cross=y))
    return dict(seed=seed,cluster=k,medium=medium,estimate_kg=x,replay=replay)


def group(shift=0.):
    return [row(x,x+shift,medium=m)for x,m in zip((580.,600.,620.),('wet','lime','dirt'))]


class Transfer(unittest.TestCase):
    def test_thresholds_and_missing(self):
        s=coverage([row(600,599),row(580,600),row(590,599),row(None,0.),row(599,None)],'cross')
        self.assertEqual([s[k]for k in ('assigned','valid','below','detected','false_alarms')],[5,3,2,1,1])
        self.assertAlmostEqual(s['below_bias'],14.5)

    def test_not_score_for_missing(self):
        self.assertEqual(coverage([row(None,600.),row(580.,None)],'cross'),dict(assigned=2,valid=0))

    def test_within_pose_bias_cancels(self):
        r=relative(group(120.),'cross')
        self.assertEqual(r['correct'],3)
        self.assertEqual(r['centered_rmse'],0.)
        self.assertGreater(r['no_separation_rmse'],0.)

    def test_ties_not_correct(self):
        cases=group()
        for item in cases:item['replay']['predicted_kg']['cross']=560.
        r=relative(cases,'cross')
        self.assertEqual((r['ties'],r['correct']),(3,0))
        self.assertAlmostEqual(r['centered_rmse'],r['no_separation_rmse'])

    def test_seed_integrity_and_missing_window(self):
        cases=group()
        cases[-1]['replay']=None
        self.assertEqual(relative(cases,'cross')['valid'],0)
        for key,value in [('seed',2),('cluster','R'),('medium','wet')]:
            with self.assertRaises(ValueError):
                relative(cases[:2]+[dict(cases[2],**{key:value})],'cross')
