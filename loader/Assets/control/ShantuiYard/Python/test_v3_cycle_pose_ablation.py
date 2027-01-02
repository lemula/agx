import unittest
from collections import Counter
from copy import deepcopy

from v3_cycle_pose_ablation import ARMS, compare, design, disjoint, remaining, timing


def example():
    p=design()
    p.update(bootstrap=80,actors=dict(zip(ARMS,ARMS)))
    cells={m:{k:dict(scope='full',spec=deepcopy(v),actor=m,passed=True,kg=700.,seconds=100.)
              for k,v in p['test'].items()} for m in ARMS}
    return p,cells


class TestNewPoses(unittest.TestCase):
    def test_latin_order(self):
        p=design()
        self.assertEqual(design(),p)
        q=p['order']
        self.assertEqual(len(q),72)
        for j in range(0,72,4):
            self.assertEqual(len({k for m,k in q[j:j+4]}),1)
            self.assertEqual({m for m,k in q[j:j+4]},set(ARMS))
        for j in range(4):
            self.assertEqual(sorted(Counter(m for m,k in q[j::4]).values()),[4,4,5,5])

    def test_matched_draws(self):
        p=design()
        self.assertEqual(len(set(p['cluster'].values())),6)
        for pose in set(p['cluster'].values()):
            records=[p['test'][k] for k,c in p['cluster'].items() if c==pose]
            self.assertEqual({r['medium'] for r in records},{'dirt','wet','lime'})
            self.assertTrue(all(dict(v,medium='dirt')==dict(records[0],medium='dirt') for v in records))
            self.assertTrue(all(v['goal'] is None and v['sample'] is None and not v['disable']
                                for v in records))

    def test_prior_overlap(self):
        p=design()
        v=next(iter(p['test'].values()))
        for override in ({'seed':42},{'spawn':[-10.,-12.8,0.]}):
            with self.assertRaises(ValueError):
                disjoint(p,{'history':[dict(v,**override)]})
        with self.assertRaises(ValueError):
            disjoint(p,{'empty':[]})
        old=dict(v,seed=42,spawn=[-10.,-12.8,0.])
        self.assertEqual(disjoint(p,{'old':dict(records=[old])}),{'old':1})

    def test_resume_only_suffix(self):
        order=design()['order']
        self.assertEqual(remaining(order,[]),[])
        todo=list(map(tuple,order[7:]))
        self.assertEqual(remaining(order,todo[::-1]),order[7:])
        for wrong in (todo[:-1],todo+[todo[-1]],[('unknown','h1RD')]):
            with self.assertRaises(ValueError):
                remaining(order,wrong)

    def test_no_frozen_duplication(self):
        p,c=example()
        a=compare(c,p)
        self.assertEqual(a['base']['n'],18)
        self.assertEqual(a['candidate']['n'],54)
        self.assertEqual(a['cells']['both_passed'],54)
        self.assertEqual(a['paired']['qeff_diff_tph']['ci95'],[0.,0.])
        c['frozen']['h2SW']['passed']=False
        b=compare(c,p)
        self.assertEqual(b['cells']['candidate_only'],3)
        self.assertAlmostEqual(b['base']['qeff_tph'],3.6*700.*17/(1700.+155.))

    def test_no_substitutions(self):
        for condition in ('missing','relabel','actor'):
            p,c=example()
            if condition=='missing':
                for g in c.values():
                    del g['h1SD']
            elif condition=='relabel':
                c['adaptive521']['h1RD']['spec']['seed']+=1
            else:
                c['frozen']['h1SW']['actor']='adaptive417'
            with self.assertRaises(ValueError):
                compare(c,p)

    def test_order_clock_conflicts_retained(self):
        q=design()['order']
        times={(m,k):dict(finished=i*121.,runtime_s=120.) for i,(m,k) in enumerate(q)}
        result=timing(q,times)
        self.assertTrue(result['ascending'])
        self.assertEqual(result['conflict'],0)
        times[tuple(q[4])]['finished']-=122.
        result=timing(q,times)
        self.assertFalse(result['ascending'])
        self.assertEqual(result['conflict'],1)
        self.assertEqual(len(result['receipts']),72)
        with self.assertRaises(ValueError):
            timing(q[:-1],times)


if __name__=='__main__':
    unittest.main()
