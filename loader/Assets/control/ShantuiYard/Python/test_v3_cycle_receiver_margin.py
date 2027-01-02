import unittest
from v3_cycle_receiver_margin import lateral, summary


def sample(t,x,y):
    return dict(tick=t,obs=dict(x=x,y=y))


class ReceiverMargins(unittest.TestCase):
    def test_longitudinal_clock_and_absence_of_grid_sample(self):
        s=[sample(0,8.4,0.), sample(1,8.7,.101), sample(2,8.701,-.102)]
        v=lateral(s,{},0.)
        self.assertAlmostEqual(v['best_margin_mm'],-1.)
        self.assertEqual(v['positions'],2)
        self.assertEqual(v['closest_tick'],1)
        self.assertEqual(v['sampled'],0)
        for key in ('nearest_obs20_mm','nearest_truth20_mm','worst_mismatch_mm'):
            self.assertIsNone(v[key])

    def test_real_clock_never_interpolated_from_truth(self):
        s=[sample(4,8.7,.072),sample(5,8.7,.077),sample(10,8.7,.081)]
        v=lateral(s,{5:{'y':.085},10:{'y':.08}},0.)
        self.assertEqual(v['closest_tick'],4)
        self.assertAlmostEqual(v['best_margin_mm'],28.)
        self.assertAlmostEqual(v['nearest_obs20_mm'],77.)
        self.assertAlmostEqual(v['nearest_truth20_mm'],80.)
        self.assertAlmostEqual(v['worst_mismatch_mm'],8.)

    def test_missing_dock_and_missing_position_are_not_successes(self):
        x=summary([dict(dock=None,expired=False,lateral=None),dict(dock={'trigger':0},expired=False,
                  lateral=lateral([sample(4,8.4,.04)],{},0.))])
        self.assertEqual([x[k]for k in ('n','dock','measurable','trigger')],[2,1,0,0])
        self.assertIsNone(x['median_margin_mm'])
        self.assertIsNone(x['worst_margin_mm'])

    def test_margin_zero_counts_inside(self):
        a=[dict(dock={'trigger':0},lateral=lateral([sample(2,8.7,v)],{},0.),expired=True)
           for v in (.1,.102)]
        x=summary(a)
        self.assertEqual(x['no_overlap'],1)
        self.assertAlmostEqual(x['median_margin_mm'],-1.)
        self.assertEqual(x['expired'],2)
