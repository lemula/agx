import unittest

from v3_cycle_design import allocation
from v3_cycle_robustness import check_group, ledger, physical_only, split


def row(kg=800., seconds=100., ok=True):
    return dict(passed=ok, kg=kg, seconds=seconds)


class RobustnessTests(unittest.TestCase):
    def test_mass_only(self):
        a = ledger([row(), row()], 155.)
        b = ledger([row(850.)], 155.)
        components = split(a, b, 155.)
        self.assertAlmostEqual(components['kg_per_success'], 1.8)
        self.assertEqual(components['completion'], 0.)
        self.assertEqual(components['seconds_per_success'], 0.)

    def test_denominator_and_symmetry(self):
        a = ledger([row(), row(820., 91., False)], 155.)
        b = ledger([row(785., 93.)], 155.)
        self.assertAlmostEqual(a['qeff'], 3.6*800/255.)
        fwd, rev = split(a, b, 155.), split(b, a, 155.)
        self.assertAlmostEqual(sum(fwd.values()), b['qeff']-a['qeff'])
        for k in fwd:
            self.assertAlmostEqual(fwd[k], -rev[k])

    def test_none_qualified(self):
        a = ledger([row(None, 20., False)], 155.)
        self.assertEqual(a['qeff'], 0.)
        self.assertIsNone(split(a, a, 155.))

    def test_no_credit_for_ordinary_physical_failure(self):
        log = b'prefix EditorApplication.quitting: ##utp:{"type":"MemoryLeaks"} corrupted size'
        p = dict(final='Complete', parked=True, tipped=True, kg=802., ticks=10000)
        p['pass'] = True
        r = dict(row(802., 100., False), unity=-6, exit_ok=False, physical=p, ticks=10000)
        self.assertTrue(physical_only(r, log, 155.))
        self.assertFalse(physical_only(r, b'', 155.))
        self.assertFalse(physical_only(dict(r, unity=1), log, 155.))
        self.assertFalse(physical_only(dict(r, seconds=155.), log, 155.))
        p['pass'] = False
        self.assertFalse(physical_only(r, log, 155.))

    def test_held_out_cells_never_duplicated_or_mutated(self):
        plan = allocation()
        names = plan['groups']['unseen']
        entries = {label:{k:dict(row(), spec=plan['planned'][k], name=k, scope='full', actor=label)
                          for k in names} for label in plan['methods']}
        bad = 'adaptive417'
        entries[bad][names[0]]['passed'] = False
        data = check_group(entries, plan, names, {bad+'/'+names[0]:dict(physical_only=True)})
        self.assertEqual(data['strict']['base']['n'], 24)
        self.assertEqual(data['strict']['candidate']['n'], 72)
        self.assertEqual(data['shared_pose_clusters'], 4)
        self.assertEqual(data['paired_scene_clusters'], 8)
        self.assertEqual(data['leave_one_out']['seed']['417'], 0.)
        self.assertLess(data['strict']['change'], 0.)
        self.assertEqual(data['physical_shutdown_sensitivity']['change'], 0.)
        self.assertFalse(entries[bad][names[0]]['passed'])


if __name__ == '__main__':
    unittest.main()
