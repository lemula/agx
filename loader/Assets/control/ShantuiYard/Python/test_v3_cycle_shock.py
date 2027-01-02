from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from v3_cycle_shock import ANCHOR, MODES, allocate, assignment, isolate
from v3_cycle_shock_report import change, gain_path
from v3_cycle_run import trial


class ShockPanel(unittest.TestCase):
    def setUp(self):
        self.anchor = trial('S','lime',1.097,15203106,spawn=[-10.103,-12.862,.013])

    def test_pairs_share_poses_and_seeds(self):
        spec = allocate(self.anchor)
        self.assertEqual(spec,allocate(self.anchor))
        order = spec['order']
        self.assertEqual(order[-1],['steady',ANCHOR])
        self.assertEqual(len(order),49)
        self.assertEqual(len({tuple(pair)for pair in order}),49)
        for i in range(0,48,4):
            block = order[i:i+4]
            self.assertEqual({a for a,k in block},set(MODES))
            self.assertEqual(len({k for a,k in block}),1)
        for a in MODES:
            self.assertEqual(set(assignment(spec,a)),{k for t,k in order if t==a})
        self.assertEqual(len({v['seed']for v in spec['local'].values()}),12)
        self.assertEqual(len({tuple(v['spawn'])for v in spec['local'].values()}),12)
        for v in spec['local'].values():
            delta = np.subtract(v['spawn'],self.anchor['spawn'])
            self.assertTrue(np.all(np.abs(delta)<=[.025,.025,.003]))
            self.assertEqual(v,dict(self.anchor,seed=v['seed'],spawn=v['spawn']))

    def test_anchor_is_not_interchangeable(self):
        for key,value in [('program','R'),('medium','dirt'),('height',1.),('seed',3)]:
            with self.assertRaises(ValueError):
                allocate(dict(self.anchor,**{key:value}))
        with self.assertRaises(ValueError):
            assignment(allocate(self.anchor),'new')

    def test_only_two_parameters(self):
        with TemporaryDirectory()as d:
            src=Path(d)/'base.npz'
            out=Path(d)/'steady.npz'
            np.savez(src,slowdown=np.array([.28,0.],np.float32),bias=np.array([.07]))
            isolate(src,out,True)
            isolate(src,out)
            with np.load(out,allow_pickle=False)as w:
                self.assertTrue(np.array_equal(w['slowdown'],[.25,0.]))
            np.savez(out,slowdown=np.array([.25,0.],np.float32),bias=np.array([.071]))
            with self.assertRaises(ValueError):
                isolate(src,out)

    def test_use_causal_window(self):
        x=np.zeros((35,160),np.float32)
        x[:,[4,69,119,152,154]]=1.
        x[3:,92:94]=.02
        x[3,77]=.08
        z=gain_path(x)
        self.assertTrue(np.array_equal(np.flatnonzero(z),np.arange(3,23)))
        x[:,119]=0
        self.assertTrue((gain_path(x)==0.).all())

    def test_missing_low_windows_never_zero_imputed(self):
        def sample(a,b):
            def row(t):
                return dict(complete_window=t is not None,passed=t is not None and t<=2.,
                            force=dict(peak_tick=199,max_abs_mm=t),haul=21.)
            return dict(modes={'steady':row(a),'shock':row(b)},
                        shifts={'steady_shock':dict(speed_first=False,matched=False)})
        values=[sample(3.,1.),sample(None,.1)]
        draws=np.array([[1,1],[0,1],[0,0]])
        report=change('steady','shock',values,draws)
        self.assertIsNone(report['peak_mm'])
        self.assertEqual(report['n'],2)
        self.assertEqual(report['complete_pairs'],1)
        self.assertEqual(report['paired_peak_mm'],-2.)
        self.assertEqual(report['pass_delta']['point'],1.)
        values[1]=sample(1.,1.)
        report=change('steady','shock',values,draws)
        self.assertEqual(report['peak_mm']['point'],-1.)
        self.assertEqual(report['same_peak'],1)
