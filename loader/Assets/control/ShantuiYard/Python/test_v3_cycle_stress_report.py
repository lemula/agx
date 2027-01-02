from copy import deepcopy
import unittest

from v3_cycle_stress import MODES, new_tasks
from v3_cycle_stress_report import factorial, paired, resample, score


def measurement(q=1.,success=True,low=True):
    return dict(kg=q*100. if success else 0.,seconds=100. if success else 155.,ticks=10000,
                passed=success,corrected=2,drive=1,motor=0,exit_ok=True,collision=0,
                observed=low,completed_window=low,route_complete=success,distance=2.,
                lateral_integral=.0002,haul_s=25. if low else None,
                force={'max_abs_mm':q if low else None,'both':3 if low else None})


def cases():
    return [dict(key=k,seed=t['seed'],cluster=t['cluster'],spec=t['task'],
                 modes=dict(original=measurement(2.),joint=measurement(3.)),shifts={})
            for k,t in new_tasks().items()]


class HighHeapAnalysis(unittest.TestCase):
    def test_censoring_does_not_improve_completion(self):
        data=cases()
        data[0]['modes']['joint']=measurement(0.,False,False)
        result=paired(data,('original','joint'))
        self.assertEqual([result[k] for k in ('n','low','legs','full')],[36,35,35,35])
        for row in result['modes'].values():
            self.assertEqual(row['n'],36)
            self.assertAlmostEqual(row['paired_lateral_mm'],10.)
        self.assertEqual(result['modes']['original']['excess'],0)
        self.assertEqual(result['modes']['joint']['excess'],35)
        self.assertEqual(result['modes']['joint']['dual'],105)
        self.assertAlmostEqual(result['modes']['joint']['qeff_tph'],3.6*10500./3655.)
        empty=score([measurement(0.,False,False)])
        self.assertEqual(empty['qeff_tph'],0.)
        self.assertIsNone(empty['peak_mm'])
        self.assertIsNone(empty['dual'])

    def test_reject_partial_score_for_failure(self):
        item=measurement(success=False)
        for variant in (dict(item,kg=1.),dict(item,seconds=100.)):
            with self.assertRaises(ValueError):
                score([variant])

    def test_four_way_effects(self):
        group=dict(shifts={},modes={a:measurement(q)for a,q in zip(MODES,[2.,3.,4.,8.])})
        x=factorial([group])
        self.assertAlmostEqual(x['effects']['qeff_tph']['interaction'],3.6*(8.-4.-3.+2.))
        self.assertEqual(x['effects']['paired_lift_mm']['speed_given_return'],4.)
        self.assertEqual(x['effects']['paired_haul_s']['joint'],0.)
        bad=deepcopy(group)
        del bad['modes']['return']
        with self.assertRaises(ValueError):
            factorial([bad])

    def test_stratify_route_and_keep_all_materials(self):
        data=cases()
        for g in data:
            if g['spec']['program']=='S':
                g['modes']['joint']=measurement(0.,False,False)
        x=resample(data,200)
        self.assertEqual(x['passed_delta']['ci95'],[-.5,-.5])
        self.assertAlmostEqual(x['qeff_delta_tph']['point'],3.6*(300./255.-2.))
        self.assertEqual(x['correction_delta']['point'],0.)
        self.assertEqual(x,resample(data,200))
        for g in data:
            g['modes']['joint']=measurement(1.,g['spec']['medium']!='wet')
        self.assertEqual(resample(data,100)['passed_delta']['ci95'],[-1./3,-1./3])

    def test_missing_weight_detected(self):
        data=cases()
        with self.assertRaises(ValueError):
            resample(data[:-1],100)
        data[0]['seed']=data[1]['seed']
        with self.assertRaises(ValueError):
            resample(data,100)


if __name__=='__main__':
    unittest.main()
