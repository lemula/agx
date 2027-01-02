import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from v3_cycle_courses import draws, SEEDS
from v3_cycle_design import allocation as panel
from v3_cycle_extension import allocation, eligible, outcome, admitted, classify, registration
from v3_cycle_train import campaign, step
from v3_cycle_testbench import original_gate_sensitivity, release_steps


class ExploratoryValidation(unittest.TestCase):
    def incident(self, complete):
        return dict(passed=False,course_pass=False,exit_ok=False,unity=-6,seconds=100.,ticks=10000,
                    kg=860. if complete else None,
                    physical={'hits':0.,'lpv_solves':0.,'ticks':10000,'pass':complete,
                              'final':'Complete' if complete else 'Fault','parked':complete,
                              'tipped':complete,'kg':860. if complete else None,
                              'reason':'' if complete else 'Lost alignment'})

    def test_fault_before_teardown_never_qualifies_as_technical(self):
        log=b'begin EditorApplication.quitting: done ##utp:{"type":"MemoryLeaks"} corrupted double-linked list'
        self.assertEqual(classify(self.incident(False),log),'physical')
        self.assertEqual(classify(self.incident(True),log),'technical')
        hit=self.incident(False)
        hit['physical']['hits']=1.
        self.assertRaises(ValueError,classify,hit,log)
        self.assertRaises(ValueError,classify,self.incident(False),b'corrupted double-linked list')

    def test_compound_requires_final_gate_and_explicit_plan(self):
        with patch('v3_cycle_extension.initial.registration',return_value='original') as earlier:
            self.assertEqual(registration(None,None,521,8),'original')
            earlier.assert_called_once_with(None,None,521,8)
        self.assertRaises(ValueError,registration,None,None,521,5,compound=True)

    def test_two_seeds_excluded_symmetrically(self):
        cells={str(s):{'x':s}for s in SEEDS}
        with patch('v3_cycle_contrast.contrast') as compare:
            r=original_gate_sensitivity(cells,cells,{'scalar417-04':{},'scalar521-08':{}},{'x':'cluster'})
            self.assertEqual(r['retained_seeds'],['643'])
            self.assertTrue(all(list(x)==['643'] for x in compare.call_args.args))

    def test_fresh_crossed_allocation_preserves_scope(self):
        for number in (3,4,5,8):
            planned=allocation(number)
            self.assertEqual(planned,allocation(number))
            self.assertEqual(len(planned),8)
            used={x['seed']for x in panel()['planned'].values()}
            for seed in SEEDS:
                for dev in (True,False):
                    used.update(x['seed']for x in draws(number,seed,dev).values())
            for x in planned.values():
                self.assertIsNone(x['sample'])
                self.assertNotIn(x['seed'],used)
                self.assertIn(x['medium'],('sand','rock'))
                self.assertFalse(x['disable'])
                self.assertIsNone(x['goal'])
            for program in ('S','R'):
                for medium in ('sand','rock'):
                    self.assertEqual(sum(x['program']==program and x['medium']==medium
                                         for x in planned.values()),2)
        with self.assertRaises(ValueError):
            allocation(2)

    def test_no_physical_only_or_primary_gate_exception(self):
        self.assertTrue(eligible('scalar',4,6,1))
        for method in ('frozen','fixed','adaptive','single'):
            self.assertFalse(eligible(method,4,6,1))
            with self.assertRaises(ValueError):
                admitted(None,None,dict(method=method,advance=False))
            with self.assertRaises(ValueError):
                campaign(None,None,[],methods=[method],exploratory=True)
        for number,p,technical in ((2,6,1),(3,5,1),(4,6,0),(4,6,2),(4,7,1)):
            self.assertFalse(eligible('scalar',number,p,technical))

    def test_neither_aggregated_nor_extra_results_can_replace_original_gate(self):
        for i in (3,4,5,8):
            for n in range(9):
                r=outcome(i,6,n)
                self.assertEqual(r['strict'],6)
                self.assertFalse(r['strict_advance'])
                self.assertEqual(r['pooled'],6+n)
                self.assertEqual(r['new_and_pooled'], n>=(8 if i==3 else 7))
        with self.assertRaises(ValueError):
            outcome(4,6,9)

    def test_normal_curriculum_rejects_an_ineligible_parent(self):
        with TemporaryDirectory()as tmp, patch('v3_cycle_train.load')as load, patch('v3_cycle_train.digest',return_value='x'):
            load.return_value=dict(update='x',method='scalar',seed=417,number=4,advance=False)
            with self.assertRaisesRegex(ValueError,'Unreleased curriculum'):
                step(Path(tmp),None,[],417,'scalar',5)

    def test_default_seal_cannot_be_unlocked_by_extension(self):
        with patch('v3_cycle_testbench.TRAINED',('scalar',)), patch('v3_cycle_testbench.load')as load, \
                patch('v3_cycle_testbench.digest',return_value='x'):
            load.return_value=dict(method='scalar',seed=417,number=1,update='x',advance=False)
            with self.assertRaisesRegex(ValueError,'Unreleased original gate'):
                release_steps(Path('book'))

    def test_missing_result_is_not_approval(self):
        r=dict(method='scalar',seed=417,number=4,advance=False)
        with patch('v3_cycle_extension.review',return_value=dict(new_and_pooled=False)), \
                patch('v3_cycle_extension.load',return_value=dict(new_and_pooled=False)):
            with self.assertRaisesRegex(ValueError,'No successful'):
                admitted(Path('book'),None,r)

    def test_exploratory_seed_is_removed_on_both_sides_of_sensitivity(self):
        a={str(s):{'x':s}for s in SEEDS}
        b={str(s):{'x':0}for s in SEEDS}
        with patch('v3_cycle_contrast.contrast') as compare:
            r=original_gate_sensitivity(a,b,{'scalar417-04':{}},{'x':'cluster'})
            self.assertEqual(r['retained_seeds'],['521','643'])
            x,y=compare.call_args.args
            self.assertEqual(set(x),set(y))
            self.assertEqual(set(x),{'521','643'})
        self.assertEqual(set(a),{'417','521','643'})
        with self.assertRaises(ValueError):
            original_gate_sensitivity(a,b,{'adaptive417-04':{}},{'x':'cluster'})


if __name__=='__main__':
    unittest.main()
