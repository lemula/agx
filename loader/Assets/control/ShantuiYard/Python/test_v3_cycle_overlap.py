"""Clip observational quadrature to the actual common arc, retaining unmatched legs."""
import unittest

import numpy as np

from v3_cycle_overlap import coordinates, band, paired, pool


def sample(s, error, permission=True, end=True, geometry='g'):
    s = np.asarray(s,float)
    e = np.full_like(s,error)
    return {'EnterDock/1':dict(data=(s,e,np.abs(np.diff(s))),
            leg=dict(group='loaded_forward', geometry_sha256=geometry,
                     truncated=not end, speed_limits=[.8], stop_at_end=permission))}


class SharedCoverage(unittest.TestCase):
    def test_projection_uses_direction_and_fractional_nearest_point(self):
        p = np.array([[2.,0.], [1.,0.], [1.,0.], [0.,0.]])
        xy = np.array([[2.5,.1], [1.4,-.1], [.2,.5], [-.1,0.]])
        s = coordinates(xy,p,np.array([0.,1.,1.,2.]))
        np.testing.assert_allclose(s,[0.,.6,1.8,2.])

    def test_reverse_projection_and_partial_interval(self):
        q = band(np.array([2.,0.]),np.array([2.,0.]),np.array([2.]),0.,1.)
        self.assertEqual(q['weight_m'],1.)
        self.assertEqual(q['integral_m3'],1.)
        r = band(np.array([0.,2.]),np.array([0.,2.]),np.array([2.]),1.,2.)
        self.assertEqual(r['weight_m'],1.)
        self.assertEqual(r['integral_m3'],3.)

    def test_stationary_projection_not_stationary_vehicle(self):
        s = np.array([0.,0.,1.,1.,2.,2.])
        ds = np.array([8.,0.,.25,0.,8.])
        out = band(s,np.full_like(s,.1),ds,.5,1.5)
        self.assertEqual(out['weight_m'],.25)
        self.assertAlmostEqual(out['integral_m3'],.0025)

    def test_truncation_stays_visible_and_stop_difference_separate(self):
        a = sample([0,1,2],.10)
        b = sample([.5,.7,1.2],.05,permission=False,end=False)
        r = paired(a,b)
        leg = r['EnterDock/1']
        self.assertEqual(leg['arc_m'],[.5,1.2])
        out = pool(r.values(), False)
        self.assertAlmostEqual(out['base']['distance_m'],.7)
        self.assertAlmostEqual(out['candidate']['rmse_mm'],50.)
        self.assertEqual(out['truncated'],1)
        self.assertIsNone(pool(r.values(), True)['base']['rmse_mm'])

    def test_no_relationship_imputed_after_a_missed_leg(self):
        a = sample([0.,.9],.02)
        for b, reason in [({},'missing'),(sample([1.,2.],.1),'disjoint'),
                          (sample([0.,.8],.1,geometry='else'),'different_path')]:
            rows=paired(a,b)
            self.assertEqual(rows['EnterDock/1']['status'],reason)
            self.assertEqual(pool(rows.values(),False)['legs'],0)


if __name__=='__main__':
    unittest.main()
