from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from v3_cycle_effort import allocation, change, new_tasks, standardized
from v3_cycle_stress_report import resample


class TurningEffortTest(unittest.TestCase):
    def test_new_runs_cover_original_pose_seed_crossing(self):
        tasks = new_tasks()
        cells,order = allocation(tasks)
        self.assertEqual(len(order),36)
        self.assertEqual(len(set(k for s,k in order)),36)
        self.assertEqual(Counter(s for s,k in order),{'417':12,'521':12,'643':12})
        self.assertEqual(order,allocation(dict(reversed(list(tasks.items()))))[1])
        for s,k in order:
            self.assertEqual(tasks[k]['seed'],int(s))
            self.assertEqual(tasks[k]['task'],cells[s][k])

    def test_reject_changed_sensor_seed(self):
        t = new_tasks()
        t[next(iter(t))]['task']['seed'] += 1
        with self.assertRaises(ValueError):
            allocation(t)

    @patch('v3_cycle_effort.CycleActor')
    def test_model_has_exactly_one_changed_coordinate(self,_):
        with TemporaryDirectory() as root:
            a,b,n = (Path(root)/k for k in ['a.npz','b.npz','n.json'])
            n.write_text('{}')
            params = dict(log_turn=np.log(np.array([.11,1.8,.05,.075,.04],np.float32)),
                          slowdown=np.array([.25,.32],np.float32), layer=np.eye(2,dtype=np.float32))
            np.savez(a,**params)
            self.assertAlmostEqual(change(a,b,n,True),.075)
            with np.load(b,allow_pickle=False)as f:
                saved=dict(f)
            self.assertEqual(np.flatnonzero(saved['log_turn']!=params['log_turn']).tolist(),[3])
            self.assertAlmostEqual(np.exp(saved['log_turn'][3]),.012)
            change(a,b,n)
            saved['layer'][0,1] = .02
            np.savez(b,**saved)
            with self.assertRaises(ValueError):
                change(a,b,n)

    def test_direction_of_paired_difference(self):
        groups = []
        for k,t in new_tasks().items():
            a = dict(passed=False,kg=0.,seconds=155.,corrected=3,ticks=1111)
            b = dict(passed=True,kg=800.,seconds=100.,corrected=2,ticks=10000)
            groups.append(dict(key=k,cluster=t['cluster'],spec=t['task'],seed=t['seed'],
                               modes=dict(joint=a,effort=b)))
        result=resample(standardized(groups),count=20)
        self.assertEqual(result['passed_delta']['point'],1.)
        self.assertAlmostEqual(result['qeff_delta_tph']['point'],28.8)
        self.assertLess(result['correction_delta']['point'],0.)
        self.assertTrue(all(set(g['modes'])=={'joint','effort'} for g in groups))
