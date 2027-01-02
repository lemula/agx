"""Only assigned, independently checked physical records can enter goal contrasts."""
import unittest

from v3_cycle_probes import dose, compare


def pair(delta, effective=True):
    return dict(native_peaks_m=[1.0, 1.02, None if delta is None else 1.+delta], difference_m=delta,
                exact_prefix=effective, effective=effective, per_arm=['low','middle','high'])


class Probes(unittest.TestCase):
    def test_retain_nonmatching_trials_in_assigned_effect(self):
        pairs = dict(a=pair(.05), b=pair(.07), c=pair(-.03, False))
        r = dose(pairs, dict(a='g', b='g', c='h'))
        self.assertEqual((r['assigned'], r['effective'], r['cluster_count']), (3, 2, 2))
        self.assertAlmostEqual(r['all_assigned_mm']['point'], 30.)
        self.assertAlmostEqual(r['effective_mean_mm'], 60.)
        self.assertEqual(r['nonconforming'], ['c'])
        self.assertEqual(r['positive_measured'], 2)
        self.assertEqual(r['all_assigned_mm']['valid_bootstrap'], 10000)

    def test_missing_peak_cannot_be_reported_as_zero_effect(self):
        pairs = dict(a=pair(None), b=pair(.06))
        r = dose(pairs, dict(a='g', b='h'))
        self.assertEqual(r['observed'], 1)
        self.assertEqual(r['missing'], ['a'])
        self.assertIsNone(r['all_assigned_mm'])
        self.assertAlmostEqual(r['observed_mm']['point'], 60.)
        self.assertIsNone(r['observed_mm']['ci95'])
        self.assertGreater(r['observed_mm']['undefined_bootstrap'], 0)

    def test_reject_wrong_scale_or_pairing(self):
        with self.assertRaises(ValueError):
            dose({'a':pair(.05)}, {'b':'g'})
        with self.assertRaises(ValueError):
            dose({'a':dict(pair(.02), difference_m=20.)}, {'a':'g'})
        with self.assertRaises(ValueError):
            dose({'a':dict(pair(.01), per_arm=['high','middle','low'])}, {'a':'g'})

    def test_intervention_after_training_changes_only_control_not_assignment(self):
        def row(arm, medium='wet'):
            return dict(spec=dict(goal=arm, medium=medium, seed=1201), kg=800., seconds=100.,
                        ticks=10000, actor='m', scope='full', passed=arm is None, reason='',
                        physical=dict(weighed=True, tipped=True, final='Complete', lift_mm=.1),
                        drive=dict(goal=None, motor_limit_any=0, combined_outside=0, drive_guard=0,
                                   stage_steps=dict(ExitBay=1, EnterDock=100, Raise=2)))
        ref = {'a':row(None)}
        c = compare(ref, {'a':row(1.11)}, {'a':'site'})
        self.assertEqual(c['outcomes']['base_only'], 1)
        self.assertEqual(c['probe']['qeff_tph'], 0.)
        self.assertEqual(c['probe_events']['a']['net_kg'], 800.)
        self.assertAlmostEqual(c['qeff_change']['point'], -28.8)
        with self.assertRaises(ValueError):
            compare(ref, {'a':row(1.11, 'lime')}, {'a':'site'})


if __name__ == '__main__':
    unittest.main()
