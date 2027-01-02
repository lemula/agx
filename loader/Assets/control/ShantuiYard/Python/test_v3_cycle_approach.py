import unittest

from v3_cycle_approach import causal_order, totals


class Approach(unittest.TestCase):
    def setUp(self):
        self.shift=dict(matched=True,axes=[1],command_tick=17,action_tick=15)
        self.obs=dict(first_loaded=100,first_bend=105,weigh=99,onset=23)

    def test_order_requires_early_steering_only(self):
        r=self.obs
        self.assertTrue(causal_order(self.shift,r,r)['ordered'])
        for k,v in [('axes',[0]),('axes',[0,1]),('matched',False),('command_tick',None),
                    ('command_tick',14),('command_tick',23)]:
            self.assertFalse(causal_order(dict(self.shift,**{k:v}),r,r)['ordered'])

    def test_ends_without_weight_flag(self):
        q=dict(self.obs,first_loaded=None,first_bend=None)
        self.assertTrue(causal_order(self.shift,q,self.obs)['ordered'])
        for k,v in [('first_loaded',98),('first_bend',97),('onset',16)]:
            self.assertFalse(causal_order(self.shift,self.obs,dict(q,**{k:v}))['ordered'])

    def test_mass_threshold_crossings(self):
        a=dict(self.obs,estimate=600.,mean=700.,minimum=645.,peak=1.,speed=.3,lip=[1.,2.,.5])
        b=dict(a,estimate=570.,minimum=599.,lip=[1.,2.,.49])
        c=dict(a,estimate=550.)
        t=totals([dict(base=x,joint=y,first=self.shift,**causal_order(self.shift,x,y))
                 for x,y in [(a,b),(c,a),(a,c)]])
        self.assertEqual((t['to_low'],t['to_high']),(2,1))
        self.assertEqual(t['count']['joint'],dict(low=2,under=1,both_low=1))
        self.assertEqual(t['fields']['estimate']['delta'],-10.)
        self.assertAlmostEqual(t['mean_lip_mm'],10./3.)
