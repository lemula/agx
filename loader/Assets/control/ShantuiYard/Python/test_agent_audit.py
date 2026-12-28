"""Check agent evidence independently of ROS and the simulator."""
from copy import deepcopy
import unittest

from check_agent import feedback_trace, match_events
from check_dispatch import audit_review, ordered_steps
from shantui_agent.contract import compile_choices


def plan(instruction='碎石两斗，干砂一斗，顺序不限'):
    return compile_choices(instruction, dict(alternate=False, groups=[
        dict(source='S01', hopper='H04', loads=2),
        dict(source='S02', hopper='H03', loads=1)]))


class AgentAudit(unittest.TestCase):
    def setUp(self):
        self.plan = plan()
        self.rows, self.events = [], []
        weights = dict(h03_kg=0., h04_kg=0.)

        def row(tick, cycle, stage, **data):
            self.rows.append(dict(tick=tick, cycle=cycle, stage=stage, capacity_stop=0,
                                  **weights, **data))

        def event(tick, cycle, kind, **data):
            self.events.append(dict(tick=tick, cycle=cycle, run_id='run', kind=kind, **data))

        def accept(tick, n, source, choices, revision):
            event(tick, n or 3, 'accepted', skill='HAUL_ONE' if n else 'RETURN_PARK',
                  source=source, choices=choices, revision=revision, decision_id=n or 4,
                  provider='codex' if len(choices)>1 else 'forced', **weights)

        row(0, 1, 'Prepare')
        row(100, 1, 'ToBay')
        accept(100, 1, 'S01', ['S01'], 0)
        for n, source in enumerate(('S01','S02','S01'), 1):
            t = n*1000
            hopper = 'H04' if source=='S01' else 'H03'
            row(t-1, n, 'Verify')
            weights[hopper.lower()+'_kg'] += 900.
            row(t, n, 'Review', delivered=n, source=source, receiver=hopper, delta_kg=900.)
            event(t, n, 'receipt', delivered=n, source=source, hopper=hopper, gain_kg=900.001)
            row(t+10, n, 'ExitDock' if n<3 else 'ReturnPark')
            if n==1:
                accept(t+10, 2, 'S02', ['S01','S02'], 1)
            elif n==2:
                accept(t+10, 3, 'S01', ['S01'], 1)
            else:
                accept(t+10, 0, '', [], 1)
        row(3500, 3, 'Complete', delivered=3)
        event(3500, 3, 'terminal', stage='Complete', delivered=3)

    def test_reconstruct_changed_order_without_editing_approval(self):
        original = deepcopy(self.plan)
        result = match_events(self.plan, self.rows, self.events, require_replan=True)
        self.assertEqual(result['codex_replans'], 1)
        self.assertEqual(result['review_s'], .30)
        self.assertEqual(result['order'], ['S01','S02','S01'])
        steps = ordered_steps(self.plan, result['order'])
        self.assertEqual(steps, [original['steps'][i] for i in (0,2,1)])
        self.assertEqual(self.plan, original)

    def test_order_must_preserve_first_bay_and_quotas(self):
        for order in [['S02','S01','S01'], ['S01','S02'], ['S01','S02','S02']]:
            with self.subTest(order=order), self.assertRaises(ValueError):
                ordered_steps(self.plan, order)

    def test_grouped_orders_are_binding_without_explicit_flexibility(self):
        for instruction in ('碎石两斗，干砂一斗', '先碎石两斗，再干砂一斗'):
            approved = plan(instruction)
            with self.assertRaises(ValueError):
                match_events(approved, self.rows, self.events)
            with self.assertRaises(ValueError):
                ordered_steps(approved, ['S01','S02','S01'])

    def test_reject_replays_missing_or_duplicate_events(self):
        for i in range(len(self.events)):
            for events in (self.events[:i]+self.events[i+1:], self.events[:i]+self.events[i:]*2):
                with self.subTest(i=i), self.assertRaises(ValueError):
                    match_events(self.plan, self.rows, events)

    def test_reject_modified_skill_edges_and_receipts(self):
        for i, changes in [(0, dict(run_id='another')), (0, dict(tick=110)),
                           (1, dict(gain_kg=750)), (1, dict(delivered=2)), (1, dict(hopper='H03')),
                           (2, dict(decision_id=1)), (2, dict(revision=0)), (2, dict(h04_kg=1200.)),
                           (2, dict(provider='fallback')), (2, dict(choices=['S02'])),
                           (2, dict(source='S03')), (2, dict(skill='RETURN_PARK')),
                           (4, dict(source='S02')), (6, dict(source='S01')),
                           (7, dict(stage='Fault')), (7, dict(delivered=2))]:
            events = deepcopy(self.events)
            events[i].update(changes)
            with self.subTest(i=i, changes=changes), self.assertRaises(ValueError):
                match_events(self.plan, self.rows, events)

    def test_model_change_cannot_be_credited_to_rules(self):
        self.events[2]['provider'] = 'rules'
        result = match_events(self.plan, self.rows, self.events)
        self.assertEqual(result['codex_replans'], 0)
        with self.assertRaisesRegex(ValueError, 'Codex'):
            match_events(self.plan, self.rows, self.events, require_replan=True)

    def add_requests(self):
        accepted = self.events[2]
        accepted['snapshot_tick'] = 1001
        self.events.insert(2, dict(accepted, kind='request', tick=1001,
                                   revision=0, last_gain_kg=900.001))
        # Include prior and subsequent requests so each must match its own decision.
        for i in (7,5,0):
            accepted = self.events[i]
            accepted['snapshot_tick'] = accepted['tick']-3
            self.events.insert(i, dict(accepted, kind='request', tick=accepted['snapshot_tick'],
                                       last_gain_kg=900.001 if i else 0.))

    def test_request_bound_to_receipt_and_snapshot(self):
        self.add_requests()
        match_events(self.plan, self.rows, self.events)
        for changes in (dict(tick=999), dict(last_gain_kg=0.), dict(h04_kg=1100.), dict(revision=1)):
            events = deepcopy(self.events)
            events[3].update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                match_events(self.plan, self.rows, events)

    def test_multiple_queries_allowed_but_each_decision_requires_one_valid_snapshot(self):
        self.add_requests()
        events = []
        for e in self.events:
            events.append(e)
            if e['kind'] == 'request':
                events.extend([dict(e, kind='query', state_tick=e['tick'])]*2)
        result = match_events(self.plan, self.rows, events, require_query=True, require_replan=True)
        self.assertEqual(result['queries'], 8)
        for change in (dict(last_gain_kg=3.), dict(decision_id=3), dict(snapshot_tick=0)):
            modified = [dict(e, **change) if e['kind']=='query' and e['decision_id']==2 else e
                        for e in events]
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'query'):
                match_events(self.plan, self.rows, modified, require_query=True)
        with self.assertRaisesRegex(ValueError, 'query'):
            match_events(self.plan, self.rows, self.events, require_query=True)

    def test_capacity_interlock_can_bypass_return_request(self):
        rows = self.rows[:3] + [dict(self.rows[3], stage='ReturnPark', capacity_stop=1),
                              dict(self.rows[-1], stage='Full', cycle=1, delivered=1)]
        events = self.events[:2] + [dict(self.events[-1], stage='Full', cycle=1, delivered=1)]
        result = match_events(self.plan, rows, events)
        self.assertEqual(result['accepted_order'], ['S01'])
        self.assertEqual(result['order'], ['S01','S01','S02'])

    def test_pending_window_can_only_be_cancelled_at_capacity_stop(self):
        rows = self.rows[:4] + [dict(self.rows[4], stage='ReturnPark', capacity_stop=1),
                              dict(self.rows[-1], stage='Full', cycle=1, delivered=1)]
        events = self.events[:2] + [
            dict(self.events[2], kind='request', tick=1001, revision=0),
            dict(self.events[2], kind='cancelled', reason='capacity'),
            dict(self.events[-1], stage='Full', cycle=1, delivered=1)]
        result = match_events(self.plan, rows, events)
        self.assertEqual(result['cancellations'], 1)
        for change in (dict(reason='duplicate'), dict(decision_id=1), dict(tick=1002)):
            modified = [*events[:3], dict(events[3], **change), events[-1]]
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'cancellation'):
                match_events(self.plan, rows, modified)

    def test_review_guard(self):
        row = dict(cmd=0., rate=0., speed=.001, x=6.47, y=-7.8, yaw=0., lift=.07, curl=.095)
        audit_review([row, dict(row, x=6.471)])
        for changes in (dict(speed=.05), dict(rate=.01), dict(cmd=.01), dict(x=6.5),
                        dict(yaw=.01), dict(lift=.12), dict(curl=.04)):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'Review'):
                audit_review([row, dict(row, **changes)])

    def test_receipt_belongs_to_accepted_skill(self):
        for change in (dict(provider='rules'), dict(revision=0), dict(decision_id=1),
                       dict(skill='RETURN_PARK')):
            events = deepcopy(self.events)
            events[3].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'delivery'):
                match_events(self.plan, self.rows, events)

    def test_outstanding_counts_must_match_approval(self):
        self.add_requests()
        self.events[3].update(stone_left=1, sand_left=1, flexible=True, delivered=1)
        match_events(self.plan, self.rows, self.events)
        for change in (dict(stone_left=2), dict(sand_left=0), dict(flexible=False), dict(delivered=0)):
            events = deepcopy(self.events)
            events[3].update(change)
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'outstanding'):
                match_events(self.plan, self.rows, events)

    def test_stage_feedback_and_interlock_match_trace(self):
        rows = [dict(stage='Verify', tick=0, delivered=0, capacity_stop=0),
                dict(stage='ReturnPark', tick=1, delivered=1, capacity_stop=1, capacity_id=3),
                dict(stage='Full', tick=100, delivered=1, capacity_stop=1, capacity_id=3)]
        interlock = dict(kind='interlock', tick=1, delivered=1, skill='RETURN_PARK',
                         reason='capacity', hopper='H03')
        progress = dict(kind='progress', stage='ReturnPark', tick=1, delivered=1)
        self.assertEqual(feedback_trace(rows, [interlock, progress]), 1)
        for events in ([progress], [interlock], [interlock, dict(progress, tick=2)],
                       [dict(interlock, hopper='H04'), progress], [interlock, progress, progress]):
            with self.subTest(events=events), self.assertRaises(ValueError):
                feedback_trace(rows, events)


if __name__ == '__main__':
    unittest.main()
