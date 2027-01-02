from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from v3_cycle_design import allocation
from v3_cycle_stress import HELD_OUT, SEEDS, layout, new_tasks, return_only, trial


class HighHeapPanel(unittest.TestCase):
    def test_balanced_across_seed_station_and_material(self):
        rows = new_tasks()
        self.assertEqual(len(set(x['cluster'] for x in rows.values())),12)
        balance = Counter()
        poses = {}
        for k,x in rows.items():
            v = x['task']
            self.assertEqual(v,trial(v['program'],v['medium'],v['height'],v['seed'],spawn=v['spawn']))
            self.assertTrue(v['sample'] is None and not v['disable'] and v['goal'] is None)
            self.assertGreaterEqual(v['height'],1.065)
            self.assertGreater(abs(v['spawn'][0]+10.),.06)
            self.assertGreater(abs(v['spawn'][1]+12.8),.045)
            self.assertGreater(abs(v['spawn'][2]),.008)
            balance[v['program'],v['medium'],x['seed']] += 1
            pose = (v['seed'],v['height'],tuple(v['spawn']))
            self.assertEqual(poses.setdefault(x['cluster'],pose),pose)
            self.assertEqual(k[:3],x['cluster'])
        self.assertEqual(len(set(poses.values())),12)
        self.assertEqual(balance,{(r,m,s):2 for r in 'SR' for s in SEEDS for m in HELD_OUT})

    def test_no_recompute_or_missing_cell(self):
        x = layout(allocation())
        self.assertEqual(x,layout(allocation()))
        counts = Counter()
        for _,a in x['arms'].items():
            if a['reused']:
                self.assertFalse(a['factor'])
                counts[a['reused']] += 10
            else:
                self.assertEqual(a['factor'],x['previous'])
        self.assertEqual(counts,dict(main=30,interaction=30,blend=10))
        for p,n in [('factor',50),('poses',72)]:
            pairs = list(map(tuple,x['sequence'][p]))
            self.assertEqual(len(pairs),n)
            self.assertEqual(len(set(pairs)),n)
            self.assertEqual(set(pairs),{(u,k) for u,a in x['arms'].items() for k in a[p]})
        seq = x['sequence']['poses']
        for j in range(0,len(seq),2):
            (a,k),(b,t) = seq[j:j+2]
            self.assertEqual(k,t)
            self.assertEqual(x['arms'][a]['seed'],x['arms'][b]['seed'])
            self.assertEqual(x['arms'][a]['poses'][k],x['arms'][b]['poses'][k])
            self.assertEqual({x['arms'][name]['mode'] for name in (a,b)},{'original','joint'})

    def test_does_not_depend_on_iteration_of_material_set(self):
        before = new_tasks()
        with patch('v3_cycle_stress.HELD_OUT',tuple(reversed(sorted(HELD_OUT)))):
            self.assertEqual(new_tasks(),before)

    def test_heldout_sensor_isolation(self):
        plan = allocation()
        plan['planned']['g4RW']['seed'] = new_tasks()['u1SD']['task']['seed']
        with self.assertRaises(ValueError):
            layout(plan)

    @patch('v3_cycle_stress.CycleActor')
    def test_return_only_preserves_slowdown_and_all_other_gains(self,_):
        with TemporaryDirectory() as temp:
            p = Path(temp)
            a,b = p/'actor.npz',p/'return.npz'
            g = np.arange(6,dtype=np.float32)
            np.savez(a,log_turn=g,slowdown=np.array([.28,0.],dtype=np.float32))
            return_only(a,b,a,True)
            return_only(a,b,a)
            with np.load(b) as f:
                old = dict(f)
            target = g.copy()
            target[2] = np.log(.05)
            np.testing.assert_array_equal(old['log_turn'],target)
            for key in old:
                np.savez(b,**{**old,key:old[key]+np.float32(.001)})
                with self.assertRaises(ValueError):
                    return_only(a,b,a)
            with self.assertRaises(FileExistsError):
                return_only(a,b,a,True)


if __name__=='__main__':
    unittest.main()
