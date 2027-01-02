"""Protocol and causal-assignment tests independent of Unity."""
from contextlib import nullcontext
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from v3_cycle_design import SEEDS, allocation, read_plan, preregister
from v3_cycle_diagnostics import flat, material_pairs
from v3_cycle_mechanism import calibration, interventions, paired_goal
from v3_cycle_run import HELD_OUT, SUPPORTED, digest, run_group
from v3_cycle_testbench import consecutive, group, selected, verified_plan


class Panel(unittest.TestCase):
    def test_failed_and_missing_measurements_are_distinct(self):
        r = dict(name='e', scope='full', actor=None, passed=False, reason='late return',
                 spec=allocation()['planned']['g1SS'], ticks=1241, seconds=12.41, kg=None,
                 drive=None, physical={'final':'Fault'}, material={}, native={}, unity=1, exit_ok=True)
        row = flat('reference', 'g1S', r, 155.)
        self.assertIsNone(row['measured_kg'])
        self.assertIsNone(row['combined_outside'])
        self.assertEqual(row['charged_seconds'], 155.)
        r['kg'] = 789.
        after = flat('reference', 'g1S', r, 155.)
        self.assertEqual(after['measured_kg'], 789.)
        self.assertEqual(after['credited_kg'], 0.)

    def test_data_pairs_do_not_cross_stations_or_seeds(self):
        p = allocation()
        pairs = material_pairs(p, Path('panel'), 'prior', 'sand', 'dirt')
        self.assertEqual(len(pairs), 8)
        a, b = pairs['g3R']
        self.assertEqual(a, Path('panel/g3/prior/g3RS'))
        self.assertEqual(b, Path('panel/g3/prior/g3RD'))
        p['planned']['g3RD']['seed'] += 1
        with self.assertRaises(ValueError):
            material_pairs(p, Path('panel'), 'prior', 'sand', 'dirt')

    def test_order_and_reference_separation(self):
        p = allocation()
        for start, count in ((0, 48), (8, 4), (19, 1), (28, 15)):
            chunks = list(consecutive(p, start, count))
            self.assertEqual([k for pair in chunks for k in pair], list(range(start, start+count)))
            for pair in chunks:
                self.assertLessEqual(len(pair), 2)
                if len(pair) > 1:
                    self.assertNotIn('reference', [p['sequence'][i]['arm'] for i in pair])

    def test_actor_and_directory_are_bound_to_each_rollout(self):
        with TemporaryDirectory() as tmp, patch('v3_cycle_run.identity', return_value='test'), \
                patch('v3_cycle_run.deployment', return_value=nullcontext()) as deploy, \
                patch('v3_cycle_archive.collect') as collect:
            nominal = Path(tmp)/'nominal'
            nominal.write_bytes(b'nominal')
            project = Path(tmp)/'worker'
            groups = []
            for name in ('a', 'b', 'reference'):
                folder = Path(tmp)/name
                folder.mkdir()
                actor = None if name == 'reference' else folder/'model'
                if actor:
                    actor.write_text(name)
                proto = dict(nominal=digest(nominal), actor=digest(actor) if actor else None,
                             code='test', teacher=actor is None, trials={'p':{}, 'q':{}})
                (folder/'protocol.json').write_text(json.dumps(proto))
                groups.append((folder, actor, ['q', 'p']))
            run_group(groups[:2], nominal, [project])
            deploy.assert_called_once_with([project], cycle=True)
            self.assertEqual([(c.args[0], c.args[1], c.args[5]) for c in collect.call_args_list],
                             [(f, a, k) for f, a, names in groups[:2] for k in names])
            for invalid in (groups, [groups[0], groups[0]], [(groups[0][0], groups[1][1], ['q'])]):
                with self.assertRaises(ValueError):
                    run_group(invalid, nominal, [project])
            self.assertEqual(collect.call_count, 4)

    def test_crossed_design(self):
        p = allocation()
        self.assertEqual(len(p['planned']), 40)
        self.assertEqual(len(p['groups']['unseen']), 24)
        self.assertEqual(p['main_comparison'], ['frozen', 'adaptive'])
        self.assertEqual(p['primary'], 'unseen')
        self.assertEqual(len(set(p['cluster'].values())), 8)
        for cluster in set(p['cluster'].values()):
            members = [p['planned'][k] for k in p['cluster'] if p['cluster'][k] == cluster]
            self.assertCountEqual([t['medium'] for t in members], SUPPORTED)
            self.assertTrue(all(dict(t, medium=None) == dict(members[0], medium=None)
                                for t in members))
            self.assertTrue(all(t['sample'] is None and t['goal'] is None and not t['disable']
                                for t in members))

    def test_no_repeated_evaluation_unit(self):
        p = allocation()
        rows = {arm:[] for arm in p['methods']}
        for i in range(len(p['sequence'])):
            _, arm, trials = selected(p, i)
            rows[arm].extend(trials)
        for keys in rows.values():
            self.assertCountEqual(keys, list(p['planned']))
        panel = {arm:p['planned'] for arm in rows}
        self.assertEqual(len(group(panel, 'frozen', list(p['planned']))), 1)
        self.assertEqual(len(group(panel, 'adaptive', list(p['planned']))), len(SEEDS))
        with self.assertRaises(ValueError):
            selected(p, -1)

    def test_no_evaluation_before_freeze(self):
        with TemporaryDirectory() as tmp:
            book = Path(tmp)
            for f in ('draws.json', 'start.npz', 'prior.npz'):
                (book/f).write_bytes(b'expected')
            self.assertEqual(preregister(book), read_plan(book))
            with self.assertRaises(FileNotFoundError):
                verified_plan(book, book, book/'nominal')
            (book/'start.npz').write_bytes(b'unexpected')
            with self.assertRaises(ValueError):
                read_plan(book)

    def test_calibration_cannot_see_heldout_families(self):
        self.assertTrue(all(r['medium'] not in HELD_OUT for r in calibration().values()))
        p = allocation()
        arms = interventions(p)
        for name, group in arms.items():
            for k, v in group.items():
                self.assertEqual(dict(v, goal=None, disable=''), p['planned'][k])
                self.assertFalse(v['disable'] and v['goal'])
                if name in ('low', 'middle', 'high'):
                    self.assertIn(k, p['groups']['unseen'])
        self.assertEqual(set(arms['low']), set(arms['high']))


def example(goal):
    return dict(active=10, identity=('actor',), scene=('S02',), cmd=np.zeros((29, 4)),
                obs=np.zeros((6, 160)), goals=np.full((6, 2), goal), action=np.zeros((6, 4)))


class Intervention(unittest.TestCase):
    def test_rejected_intervention_is_not_effective(self):
        a, b = example(1.1), example(1.17)
        b['action'][3, 0] = .1
        with patch('v3_cycle_mechanism._trial', side_effect=(a, b)):
            self.assertFalse(paired_goal(None, None)['effective'])
        b['cmd'][15, 0] = .01
        with patch('v3_cycle_mechanism._trial', side_effect=(a, b)):
            p = paired_goal(None, None)
            self.assertTrue(p['effective'])
            self.assertEqual(p['first_receipt_delta_tick'], 15)

    def test_diverging_prior_sensor(self):
        a, b = example(1.1), example(1.17)
        b['action'][4, 0] = .2
        b['obs'][3, 87] = .5
        b['cmd'][20, 0] = .01
        with patch('v3_cycle_mechanism._trial', side_effect=(a, b)):
            p = paired_goal(None, None)
            self.assertTrue(p['exact_prefix'])
            self.assertFalse(p['effective'])

    def test_lost_contact_is_kept(self):
        a, b = example(1.1), example(1.17)
        b['active'] = None
        with patch('v3_cycle_mechanism._trial', side_effect=(a, b)):
            p = paired_goal(None, None)
            self.assertFalse(p['exact_prefix'])
            self.assertFalse(p['effective'])


if __name__ == '__main__':
    unittest.main()
