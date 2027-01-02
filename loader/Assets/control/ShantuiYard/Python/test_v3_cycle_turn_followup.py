import unittest
from copy import deepcopy

from v3_cycle_turn_followup import ADDED, ARMS, INDEX, rollup, roster, schedule


def synthetic_grid():
    tasks = {str(i): dict(seed=i) for i in range(18)}
    panel = {m: {k: dict(name=k, spec=deepcopy(v), ticks=20,
                         drive=dict(drive_guard=int(m == INDEX and int(k) < 4)))
                 for k, v in tasks.items()} for m in ARMS}
    return panel, tasks


def details():
    return {str(i): dict(guard=dict(steering=3, steering_stages=dict(EnterDock=3),
                    steering_runs=[[2, 4], [9, 10]]), measured=True, load=dict(steps=12, both=1),
                    tipped=True, physical=i != 0, hits=0, fault=dict(hinge=True) if i == 0 else None)
            for i in range(4)}


class TestTurnFollowup(unittest.TestCase):
    def test_roster_sees_all_trials(self):
        panel, tasks = synthetic_grid()
        self.assertEqual(set(roster(panel, tasks)), set('0123'))
        for name in ARMS:
            copy = deepcopy(panel)
            del copy[name]['9']
            with self.assertRaises(ValueError):
                roster(copy, tasks)

    def test_no_handpicked_subset(self):
        for m, k, count in [('frozen', '5', 1), (INDEX, '1', 0), (INDEX, '6', 20),
                            (INDEX, '0', -1), (INDEX, '2', 21), (INDEX, '2', True)]:
            panel, tasks = synthetic_grid()
            panel[m][k]['drive']['drive_guard'] = count
            with self.assertRaises(ValueError):
                roster(panel, tasks)

    def test_wrong_unselected_case_rejected(self):
        panel, tasks = synthetic_grid()
        panel[INDEX]['9']['spec']['seed'] += 1
        with self.assertRaises(ValueError):
            roster(panel, tasks)

    def test_position_balance(self):
        panel, tasks = synthetic_grid()
        cases = roster(panel, tasks)
        pairs = schedule(cases)
        self.assertEqual(pairs, schedule(dict(reversed(list(cases.items())))))
        self.assertCountEqual(map(tuple, pairs), [(m, k) for k in cases for m in ADDED])
        for j in range(4):
            self.assertEqual(len({k for _, k in pairs[4*j:4*j+4]}), 1)
            self.assertEqual(set(m for m, _ in pairs[j::4]), set(ADDED))
        with self.assertRaises(ValueError):
            schedule(tasks)

    def test_count_overlap_and_keep_failure(self):
        data = details()
        result = rollup(data)
        self.assertEqual([result[k] for k in ('seen', 'both', 'physical', 'steering',
                                               'peak_run', 'hinge')], [4, 4, 3, 12, 2, 1])
        self.assertEqual(result['stages'], dict(EnterDock=12))
        del data['0']
        with self.assertRaises(ValueError):
            rollup(data)

    def test_unobserved_force_is_not_zero(self):
        data = details()
        data['0']['measured'] = False
        with self.assertRaises(ValueError):
            rollup(data)
        for row in data.values():
            row.update(measured=False, load=dict(steps=0, both=None))
        result = rollup(data)
        self.assertIsNone(result['both'])
        self.assertEqual(result['seen'], 0)
        self.assertEqual(result['steering'], 12)


if __name__ == '__main__':
    unittest.main()
