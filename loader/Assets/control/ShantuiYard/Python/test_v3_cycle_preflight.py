from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from v3_cycle_preflight import compare, no_test


class Preflight(unittest.TestCase):
    def test_primary_registration_precedes_seal_and_physics(self):
        with TemporaryDirectory() as temp:
            path=Path(temp)
            no_test(path,False)
            with self.assertRaises(ValueError):
                no_test(path,True)
            folder=path/'confirm'
            folder.mkdir()
            (folder/'sealed.json').touch()
            with self.assertRaises(ValueError):
                no_test(path,False)
            no_test(path,True)
            (folder/'g4').mkdir()
            with self.assertRaises(ValueError):
                no_test(path,True)

    def test_supplement_cannot_be_started_early(self):
        for stem in ('horizon/test','neutral/test','stress/factor','blend/g4','effort/521'):
            with TemporaryDirectory() as temp:
                path=Path(temp)
                (path/stem).mkdir(parents=True)
                with self.assertRaises(ValueError):
                    no_test(path,False)

    def test_binding_includes_additional_development_and_original_steps(self):
        x=dict(main={'reference':None,'trained':'original'},steps={'trained':['initial','final']},
               nominal='plant',extensions={'scalar-08':'proof'},files={'learn/evaluation-plan.json':'allocation'})
        seal=dict(actors=x['main'],steps=x['steps'],nominal=x['nominal'],extensions=x['extensions'],
                  evaluation_plan='allocation',status='exploratory-scalar-extension',original_all_gates_passed=False)
        compare(x,seal)
        for key,value in [('actors',{}),('steps',{}),('nominal','other'),('extensions',{}),
                          ('original_all_gates_passed',True),('evaluation_plan','new')]:
            with self.assertRaises(ValueError):
                compare(x,dict(seal,**{key:value}))


if __name__=='__main__':
    unittest.main()
