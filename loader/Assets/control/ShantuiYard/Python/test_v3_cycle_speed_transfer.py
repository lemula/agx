from copy import deepcopy
from unittest import TestCase

from v3_cycle_speed_plan import allocate
from v3_cycle_speed_transfer import effects
from v3_cycle_stress import new_tasks


def sample():
    cases = []
    for k, info in new_tasks().items():
        original = dict(ticks=10000, corrected=10, passed=True, kg=700., seconds=100.,
                        completed_window=True, force={'max_abs_mm':.5}, haul_s=20.)
        speed = dict(original, ticks=12000, corrected=6, seconds=120.,
                     force={'max_abs_mm':.125}, haul_s=25.)
        cases.append(dict(key=k, spec=info['task'], seed=info['seed'], cluster=k[:3],
                          modes={'original': original,'joint': original,'speed': speed}))
    return cases


class TransferTests(TestCase):
    def test_one_immutable_speed_assignment_per_case(self):
        p = new_tasks()
        a = allocate(p)
        self.assertEqual(a, allocate(p))
        self.assertEqual(len(a['order']), 36)
        self.assertEqual({k for _,k in a['order']},set(p))
        for seed,k in a['order']:
            self.assertEqual(int(seed),p[k]['seed'])
            self.assertEqual(a['cells'][seed][k],p[k]['task'])
        b = deepcopy(p)
        b['u1SD']['task']['sample'] = 123
        with self.assertRaises(ValueError):
            allocate(b)

    def test_signed_exposure_and_cluster_paired_effects(self):
        x = effects(sample(),'joint',100,1920)
        self.assertEqual(x['guard_per_10k'], dict(point=-5., ci95=[-5.,-5.]))
        self.assertAlmostEqual(x['qeff']['point'], -4.2)
        self.assertEqual(x['haul_s']['ci95'], [5.,5.])
        self.assertEqual(x['peak_mm']['ci95'], [-.375,-.375])
        self.assertEqual(x['passed']['point'],0.)

    def test_no_replacement_and_failure_fixed_charge(self):
        g = sample()
        g[0]['modes']['speed'].update(completed_window=False,passed=False,kg=0.,seconds=155.)
        g[1]['modes']['speed']['haul_s'] = None
        x = effects(g,'joint',100,1920)
        self.assertEqual(x['peak_mm']['n'],35)
        self.assertIsNone(x['peak_mm']['ci95'])
        self.assertIsNone(x['haul_s']['ci95'])
        self.assertAlmostEqual(x['passed']['point'],-1/36)
        self.assertAlmostEqual(x['qeff']['point'],3.6*35*700/(35*120+155)-25.2)

    def test_deleted_or_duplicate_tasks_rejected(self):
        a = sample()
        with self.assertRaises(ValueError):
            effects(a[:-1],'original',100,9)
        with self.assertRaises(ValueError):
            effects(a[:-1]+[a[0]],'original',100,9)
        a[0]['cluster'] = a[-1]['cluster']
        with self.assertRaises(ValueError):
            effects(a,'original',100,9)
