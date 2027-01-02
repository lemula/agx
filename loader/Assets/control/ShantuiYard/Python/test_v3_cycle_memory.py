from collections import deque
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

import v3_cycle_memory as audit


def history():
    x = np.zeros((12,160),dtype=np.float32)
    x[1:4,120] = 1.
    x[4:6,121] = 1.
    x[6:10,119] = 1.
    return x


class MemoryTests(TestCase):
    def test_sampled_event_order(self):
        x = history()
        self.assertEqual(audit.markers(x),dict(reverse=4,weight=6))
        x[:,119] = 0.
        self.assertIsNone(audit.markers(x)['weight'])
        for j,k in ((3,119),(2,121),(7,120),(6,120)):
            old = x.copy()
            old[j,k] = 1.
            with self.assertRaises(ValueError):
                audit.markers(old)

    def test_state_only_copy_is_independent(self):
        actor = SimpleNamespace(hidden=np.ones(192),recent=deque([1,2,3],maxlen=3),
                                rises=deque([1,2,3],maxlen=20),goal=1.18,params={})
        b = audit.fork(actor)
        b.recent.append(4)
        b.rises.clear()
        b.hidden.fill(0.)
        self.assertEqual(list(actor.recent),[1,2,3])
        self.assertEqual(len(actor.rises),3)
        self.assertTrue(np.all(actor.hidden==1.))
        self.assertIs(actor.params,b.params)
        self.assertEqual(b.goal,actor.goal)

    def test_band_matches_any_numeric_change(self):
        x = np.zeros((5,4))
        x[2,:] = [1.e-18,-.3,0.,.7]
        h = np.array([4.,3.,2.,1.,0.])
        self.assertIsNone(audit.band(h,x,np.zeros(5,dtype=bool)))
        rec = audit.band(h,x,h<3.)
        self.assertEqual((rec['changed'],rec['after'],rec['n']),(1,2,3))
        self.assertEqual(rec['peak_action'],[1.e-18,.3,0.,.7])
        self.assertEqual(rec['state'],2.)

    def test_donor_changes_only_recurrent_numbers(self):
        class Toy:
            def __init__(self,h):
                self.hidden = np.array([h],np.float32)
                self.recent = deque(maxlen=3)
                self.rises = deque([.5],maxlen=20)

            def step(self,x):
                a = np.zeros(4,np.float32)
                self.hidden = self.hidden*.5
                a[2] = self.hidden[0]*self.rises[0]
                return a
        x = history()
        data = dict(x=x,u=np.zeros((12,4),np.float32),hidden=np.zeros((12,1),np.float32),
                    stages=np.array(['Reverse']*6+['ExitBay']*3+['Tip']*3),
                    event=audit.markers(x),saved={4:Toy(0.),6:Toy(0.)})
        donor = dict(event=dict(reverse=2),saved={2:Toy(1.)})
        donor['saved'][2].rises.clear()
        r = audit.compare(data,'donor_reverse',donor)
        self.assertAlmostEqual(r['windows']['early']['peak_action'][2],1.05)
        self.assertEqual(r['windows']['weigh']['after'],2)
        self.assertEqual(r['windows']['tip']['changed'],3)
        self.assertIsNone(r['coincident'])
        self.assertEqual(data['saved'][4].hidden[0],0.)
        self.assertEqual(donor['saved'][2].hidden[0],1.)
        with self.assertRaises(ValueError):
            audit.compare(data,'zero_reverse',donor)
        initial = audit.compare(data,'zero_weight')
        self.assertEqual(initial['coincident'],0)
        self.assertIsNone(initial['last_action'])
