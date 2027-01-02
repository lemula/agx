from collections import Counter
from pathlib import Path
import unittest

import numpy as np

from v3_cycle_arms import GAINS, STRUCTURE
from v3_cycle_design import allocation as original
from v3_cycle_interactions import allocation, paths, validate_arrays, MAIN


class CrossedSupplement(unittest.TestCase):
    def test_no_replacement_unbalanced_denominator_or_retest(self):
        plan=original()
        design=allocation(plan)
        self.assertEqual(design,allocation(plan))
        self.assertEqual(len(design['arms']),10)
        new, reuse = Counter(), Counter()
        for arm,item in design['arms'].items():
            self.assertFalse(set(item['new']) & set(item['reuse']))
            expected = set(plan['planned'] if item['part']=='joint' else plan['groups']['unseen'])
            self.assertEqual(set(item['targets']),expected)
            self.assertEqual(set(item['new']+item['reuse']),expected)
            new[item['part']]+=len(item['new'])
            reuse[item['part']]+=len(item['reuse'])
            if item['reuse']:
                self.assertEqual(item['label'],MAIN)
                folder,assigned=paths(Path('sample/interaction'),arm,item,plan,True)
                self.assertIn(folder.parent.name,('joint-high','interventions'))
                self.assertEqual(len(assigned),10)
                self.assertTrue(set(item['reuse'])<=set(assigned))
        self.assertEqual(new,dict(joint=150,components=132))
        self.assertEqual(reuse,dict(joint=10,components=12))
        for part,seq in design['sequence'].items():
            expected=[(arm,k)for arm,item in design['arms'].items()if item['part']==part for k in item['new']]
            self.assertEqual(sorted(expected),sorted(map(tuple,seq)))

    def test_initial_feedback_retains_only_the_updated_network_and_noise_scale(self):
        old={k:np.ones(2,dtype=np.float32)for k in GAINS+STRUCTURE+('cycle_sigma','head','goal_bias')}
        initial={k:v if k in STRUCTURE else 0.*v for k,v in old.items()}
        for kind in ('neural','gains'):
            a=dict(old)
            for key in (GAINS if kind=='neural'else ('head','goal_bias')):
                a[key]=initial[key]
            validate_arrays(old,a,initial,kind)
            for key in old:
                with self.assertRaises(ValueError):
                    validate_arrays(old,{**a,key:a[key]+.25},initial,kind)
            with self.assertRaises(ValueError):
                validate_arrays(old,{**a,'head':a['head'].astype(float)},initial,kind)


if __name__=='__main__':
    unittest.main()
