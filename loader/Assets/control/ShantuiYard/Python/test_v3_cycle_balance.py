import unittest

from v3_cycle_balance import decomposition, pair, resolution


def row(name, ok=True, kg=800., sec=110., completed=False, estimate=None):
    return dict(name=name, passed=ok, spec=dict(medium='sand',id=name), scope='full',
                kg=kg, seconds=sec, exit_ok=not completed,
                physical={'pass':ok or completed, 'weighed':estimate is not None, 'estimate_kg':estimate})


class DeliveryBalanceTest(unittest.TestCase):
    def test_interrupted_delivery_has_no_credit(self):
        failed = row('a',False,kg=920.,completed=True)
        item = pair(failed,row('a'),'s')
        self.assertEqual(item['base_exit'],'process_only')
        self.assertEqual(item['cell'],'candidate_only')
        self.assertEqual(item['kg'],800.)
        self.assertEqual(item['seconds'],-45.)

    def test_physical_stop_kept_if_editor_also_fails(self):
        fault = row('b',False,estimate=599.)
        fault['exit_ok'] = False
        self.assertEqual(resolution(fault),'below_estimate')
        self.assertEqual(pair(fault, fault, 's')['kg'],0.)
        self.assertEqual(pair(fault, fault, 's')['seconds'],0.)

    def test_antisymmetry_of_two_factors(self):
        left = {'a':row('a'), 'b':row('b',False), 'c':row('c',sec=135.)}
        right = {'a':row('a',kg=900.,sec=120.), 'b':row('b'), 'c':row('c',False)}
        tasks = {k:v['spec'] for k,v in left.items()}
        x = decomposition(left, {'1':right}, tasks)
        y = decomposition(right, {'1':left}, tasks)
        for key in ('mass_tph','time_tph','total_tph'):
            self.assertAlmostEqual(x['total'][key], -y['total'][key])
        self.assertAlmostEqual(x['total']['total_tph'],3.6*(1700./385.-1600./400.))
        self.assertEqual(x['cells']['both_failed']['n'],0)

    def test_common_denominator_is_over_all_trials(self):
        one = {'a':row('a')}
        other = {'a':row('a',False,sec=21.,estimate=550.)}
        p = {'a':one['a']['spec']}
        result = decomposition(one, {'1':one,'2':other}, p)
        self.assertEqual(result['base_trials'],1)
        self.assertAlmostEqual(result['candidate_rate'],3.6*800./265.)
        self.assertEqual(result['cells']['both_passed']['total_tph'],0.)
        self.assertEqual(result['events']['below_estimate']['total_tph'],result['total']['total_tph'])

    def test_missing_or_mismatched_assignments_are_rejected(self):
        one = {'a':row('a')}
        with self.assertRaises(ValueError):
            decomposition(one, {'1':{}}, {'a':one['a']['spec']})
        with self.assertRaises(ValueError):
            pair(row('a'),row('b'),'s')
        with self.assertRaises(ValueError):
            pair(row('a'),row('a',sec=155.),'s')


if __name__ == '__main__':
    unittest.main()
