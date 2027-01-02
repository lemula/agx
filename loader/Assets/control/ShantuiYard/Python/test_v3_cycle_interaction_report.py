"""Factorial arithmetic on synthetic numbers only. No physical results here."""
import copy
import unittest

import numpy as np

from v3_cycle_contrast import contrast
from v3_cycle_interaction_report import (draw_effects, effects, layout, slice_panel, summaries,
                                        totals)


def example(part):
    cluster = dict(a='site-A', b='site-A', c='site-B', d='site-C')
    panel, stats = {}, {}
    for i, labels in enumerate(layout(part).values()):
        for j, actor in enumerate(labels):
            panel[actor], stats[actor] = {}, {}
            for t, name in enumerate(cluster):
                ok = (i,j,t) not in ((0,0,2),(3,1,1),(1,0,3))
                time = 48.+5*i+11*j+t
                ticks = int(100*time)
                panel[actor][name] = dict(
                    spec=dict(seed=t, medium='sand'), actor=actor, name=name, ticks=ticks,
                    kg=600.+80.*i+j, seconds=time, passed=ok, exit_ok=ok, scope='full',
                    physical={'lift_mm':2.1 if i==0 else .5,'hits':0},
                    drive=dict(motor_limit_any=0, drive_guard=0, stage_steps={}, combined_outside=0))
                stats[actor][name] = dict(force=dict(steps=10,both=i),
                     steering=dict(longest_steps=0), route=dict(route_complete=ok))
    return panel, stats, dict(cluster=cluster), sorted(cluster)


class FactorialReport(unittest.TestCase):
    def test_shared_samples_match_all_independently_paired_edges(self):
        for part in ('joint','components'):
            panel, stats, plan, names = example(part)
            arms=slice_panel(panel,part,names)
            out=summaries(panel,stats,plan,part,names)
            self.assertEqual(out['cluster_count'],3)
            self.assertEqual(out['cells']['00']['n'],4)
            self.assertEqual(out['cells']['00']['excess'],4)
            self.assertEqual(out['cells']['01']['n'],4 if part=='joint' else 12)
            self.assertEqual(out['cells']['11']['n'],12)
            self.assertEqual(out['cells']['11']['passed'],11)
            self.assertEqual(out['cells']['11']['dual_ticks'],36)
            self.assertAlmostEqual(out['rates']['00'],3.6*1800/(48+49+155+51))
            self.assertTrue(all(v['valid_bootstrap']==10000 for v in out['effects'].values()))
            left,right=('00','10') if part=='joint' else ('00','11')
            other=contrast(arms[left],arms[right],cluster=plan['cluster'])
            estimate=out['effects']['first_at_zero' if part=='joint' else 'both']
            np.testing.assert_allclose(estimate['ci95'],other['paired']['qeff_diff_tph']['ci95'])
            x=out['effects']
            self.assertAlmostEqual(x['interaction']['point'],
                                   x['first_at_one']['point']-x['first_at_zero']['point'])
            self.assertAlmostEqual(x['interaction']['point'],
                                   x['second_at_one']['point']-x['second_at_zero']['point'])

    def test_same_controller_cancels_in_every_draw(self):
        panel,_,plan,names=example('joint')
        arms=slice_panel(panel,'joint',names)
        arms.update({'01':arms['00'],'11':arms['10']})
        out=draw_effects(arms,plan['cluster'],count=100)
        for key in ('second_at_zero','second_at_one','interaction'):
            np.testing.assert_allclose(out['effects'][key]['ci95'],[0,0],atol=1.e-12)

    def test_reject_missing_changed_or_repeated_assignments(self):
        panel, stats, plan, names=example('components')
        arms=slice_panel(panel,'components',names)
        for change in (lambda a:a['01'].pop('417'),
                       lambda a:a['11']['521'].pop('a'),
                       lambda a:a['10']['643']['a']['spec'].update(seed=0.2),
                       lambda a:a['01']['417']['c'].update(seconds=155.),
                       lambda a:a['00']['fixed']['d'].update(passed=1),
                       lambda a:a['01']['521']['d'].update(kg=float('nan'))):
            x=copy.deepcopy(arms)
            change(x)
            with self.assertRaises(ValueError):
                draw_effects(x,plan['cluster'],count=5)
        with self.assertRaises(ValueError):
            slice_panel(panel,'joint',names+['a'])
        with self.assertRaises(ValueError):
            effects({'10':3})
        v=slice_panel(stats,'components',names)['11']
        v['643'].pop('a')
        with self.assertRaises(ValueError):
            totals(arms['11'],v)


if __name__=='__main__':
    unittest.main()
