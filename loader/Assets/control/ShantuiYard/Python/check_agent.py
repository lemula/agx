"""Replay ROS 2 skill decisions against the original approval and Unity telemetry."""
import argparse
from collections import Counter, deque
import csv
import json
from math import isfinite
from pathlib import Path

from check_dispatch import RESERVE_LIMIT_KG, audit as dispatch, load_plan, read_trace
from check_haul import require
from shantui_agent.contract import BAYS, decode
from shantui_agent.decision import validated_flexible


def read_events(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        events = [decode(line) for line in stream]
    for event in events:
        require(type(event) is dict and all(type(event.get(k)) is int for k in
                ('sequence', 'decision_id', 'revision', 'delivered')), 'Missing feedback identifiers')
        if event.get('kind') == 'request':
            require(all(k in event for k in ('stone_left', 'sand_left', 'flexible')),
                    'Missing task snapshot')
        if event.get('kind') == 'receipt':
            require(event.get('stage') == 'Verify' and 'skill' in event and 'provider' in event,
                    'Missing receipt evidence')
    return events


def boundaries(rows):
    """Match events to actual stage edges, including transitions between CSV samples."""
    for a, b in zip(rows, rows[1:]):
        if a['stage'] == b['stage']:
            continue
        n = int(b['cycle'])
        if a['stage'] == 'Prepare' and b['stage'] in ('ToBay', 'Start'):
            yield 'accepted', 'HAUL_ONE', 1, b
        elif a['stage'] == 'Verify':
            yield 'receipt', '', n, b
        elif a['stage'] == 'Review' and b['stage'] == 'ExitDock':
            yield 'accepted', 'HAUL_ONE', n+1, b
        elif a['stage'] == 'Review' and b['stage'] == 'ReturnPark' and not b['capacity_stop']:
            yield 'accepted', 'RETURN_PARK', n, b
    yield 'terminal', '', int(rows[-1]['cycle']), rows[-1]


def number(value):
    return type(value) in (int, float) and isfinite(value)


def feedback_trace(rows, events):
    """Verify every phase transition, including the capacity override outside the advisor."""
    expected = [(b['tick'], b['stage'], b['delivered']) for a,b in zip(rows, rows[1:])
                if a['stage'] != b['stage'] and b['stage'] not in ('Complete', 'Full')]
    reported = [(e['tick'], e['stage'], e['delivered']) for e in events if e['kind'] == 'progress']
    require(expected == reported, 'Stage feedback disagrees with Unity')
    interlocks = [e for e in events if e['kind'] == 'interlock']
    require(len(interlocks) == int(rows[-1]['stage'] == 'Full'), 'Unexpected capacity interlock count')
    if interlocks:
        event = interlocks[0]
        trigger = next((r for r in rows if r['capacity_stop']), None)
        require(trigger and event['tick'] == trigger['tick'] and event['reason'] == 'capacity'
                and event['skill'] == 'RETURN_PARK' and event['delivered'] == trigger['delivered'],
                'Capacity interlock disagrees with Unity')
        if 'capacity_id' in trigger:
            require(event.get('hopper') == f"H0{int(trigger['capacity_id'])}", 'Wrong interlock hopper')
    return len(reported)


def decision_snapshot(event, request, available, revision, previous_gain):
    """If the server logged a query, verify the exact evidence it offered the agent."""
    if request is not None:
        require(request['tick'] == event['snapshot_tick'] and
                0 < event['tick'] - request['tick'] < 4000 and
                request['revision'] == revision and
                all(request[k] == event[k] for k in ('decision_id', 'skill', 'cycle', 'choices')) and
                abs(request['last_gain_kg']-previous_gain) < .02 and
                all(number(request[k]) and abs(request[k]-event[k]) <= 25.
                    for k in ('h03_kg', 'h04_kg')), 'Stale or inconsistent decision snapshot')
    else:
        require('snapshot_tick' not in event, 'Missing decision request')
    snapshot = request or event
    return [s for s in available if snapshot[BAYS[s][3].lower()+'_kg'] <= RESERVE_LIMIT_KG]


def journal(rows, events, require_query):
    """Pair every accepted skill with its open window and any number of fresh queries."""
    require(events and isinstance(events[0], dict), 'Missing agent events')
    run = events[0]['run_id']
    require(isinstance(run, str) and run.strip(), 'Missing run ID')
    last_tick = queries = cancellations = 0
    request = None
    queried = False
    relevant = []
    for i, e in enumerate(events, 1):
        require(isinstance(e, dict) and e['run_id'] == run and
                isinstance(e['kind'], str) and e['kind'] and
                e.get('sequence', i) == i and
                type(e['tick']) is int and last_tick <= e['tick'] <= rows[-1]['tick'] and
                type(e['cycle']) is int and e['cycle'] >= 0, 'Invalid or mixed event stream')
        last_tick = e['tick']
        kind = e['kind']
        if kind == 'request' and 'decision_id' in e:
            require(request is None, 'Overlapping decision requests')
            request, queried = e, False
        elif kind == 'query' and request is not None:
            # External monitoring clients may query the same evidence repeatedly.
            if (request['tick'] == e.get('snapshot_tick') and e['tick'] == e.get('state_tick')
                    and all(request.get(k) == e.get(k)
                            for k in ('decision_id','revision','skill','delivered','last_gain_kg'))):
                queries += 1
                queried = True
        elif kind == 'cancelled':
            trigger = next((r for r in rows if r['capacity_stop']), None)
            require(request is not None and request['decision_id'] == e['decision_id']
                    and e['reason'] == 'capacity' and rows[-1]['stage'] == 'Full'
                    and trigger and e['tick'] == trigger['tick'], 'Invalid cancellation')
            request = None
            cancellations += 1
        elif kind == 'accepted':
            require(not require_query or (request and queried), 'Missing fresh environment query')
            relevant.append((e, request))
            request = None
        elif kind in ('receipt', 'terminal'):
            require(request is None, 'Unanswered decision request')
            relevant.append((e, None))
    require(request is None, 'Unanswered decision request')
    return run, relevant, queries, cancellations


def match_events(approved, rows, events, *, require_replan=False, require_query=False):
    """Reconstruct the executed prefix by removing the first unserved visit to each bay."""
    run, relevant, queries, cancellations = journal(rows, events, require_query)
    edges = list(boundaries(rows))
    require(len(relevant) == len(edges), 'Missing or duplicate skill, receipt or terminal')
    preview = [s['source'] for s in approved['steps']]
    flexible = validated_flexible(approved['instruction'])
    pending = {s: deque() for s in BAYS}
    for i, s in enumerate(preview):
        pending[s].append(i)
    revision = codex_changes = 0
    decisions, selected, receipts = [], [], []
    for (e, request), (kind, skill, n, row) in zip(relevant, edges):
        require(e['kind'] == kind and e['cycle'] == n and e['tick'] == row['tick'],
                f'Wrong {kind} edge at tick {row["tick"]}')
        if kind == 'receipt':
            require(n == len(selected) == len(receipts)+1 and
                    e.get('decision_id', n) == n and e.get('revision', revision) == revision and
                    e.get('provider', decisions[-1]['provider']) == decisions[-1]['provider'] and
                    e.get('skill', 'HAUL_ONE') == 'HAUL_ONE' and
                    type(e['delivered']) is int and e['delivered'] == row['delivered'] == n and
                    e['source'] == row['source'] == selected[-1] and
                    e['hopper'] == row['receiver'] == BAYS[selected[-1]][3] and
                    number(e['gain_kg']) and e['gain_kg'] > 0 and
                    abs(e['gain_kg']-row['delta_kg']) < .02,
                    f'Unverified or duplicate delivery {n}')
            receipts.append(dict(cycle=n, tick=e['tick'], source=e['source'],
                                 hopper=e['hopper'], gain_kg=e['gain_kg']))
            continue
        if kind == 'terminal':
            require(e['stage'] == row['stage'] and row['stage'] in ('Complete', 'Full') and
                    type(e['delivered']) is int and
                    e['delivered'] == row['delivered'] == len(receipts), 'Invalid terminal')
            continue

        source, choices, provider = e['source'], e['choices'], e['provider']
        require(e['skill'] == skill and type(e['decision_id']) is int and
                e['decision_id'] == len(decisions)+1 and
                provider in ('codex', 'rules', 'forced', 'fallback'), 'Invalid skill or decision ID')
        require(all(number(e[k]) and abs(e[k]-row[k]) < .025 for k in ('h03_kg', 'h04_kg')),
                'Decision scale snapshot disagrees with Unity')
        available = sorted((s for s in pending if pending[s]), key=lambda s: pending[s][0])
        if request and 'stone_left' in request:
            require(request['stone_left'] == len(pending['S01']) and
                    request['sand_left'] == len(pending['S02']) and
                    request['delivered'] == len(receipts) and request['flexible'] is flexible,
                    'Wrong outstanding work at decision')
        allowed = decision_snapshot(e, request,
                                    available if flexible and n > 1 else available[:1],
                                    revision, receipts[-1]['gain_kg'] if receipts else 0.)
        require((provider == 'forced') == (len(choices) <= 1), 'Incorrect provider for available choices')
        changed = False
        if skill == 'HAUL_ONE':
            require(n == len(selected)+1 == len(receipts)+1 and n <= len(preview),
                    'Out-of-order or excessive haul')
            require(choices == allowed and source in choices and
                    e[BAYS[source][3].lower()+'_kg'] <= RESERVE_LIMIT_KG,
                    'Unauthorized bay choices or selection')
            changed = source != available[0]
            require(provider not in ('forced', 'fallback') or source == choices[0],
                    'Fallback or forced decision changed the queue')
            pending[source].popleft()
            selected.append(source)
            revision += int(changed)
            codex_changes += int(changed and provider == 'codex')
        else:
            require(source == '' and choices == [] and n == len(receipts) == len(preview),
                    'Unexpected parking decision')
        require(type(e['revision']) is int and e['revision'] == revision, 'Wrong plan revision')
        decisions.append(dict(tick=e['tick'], cycle=n, skill=skill, source=source,
                              choices=choices, provider=provider, revision=revision, changed=changed))

    if rows[-1]['stage'] == 'Complete':
        require(len(receipts) == len(preview) and decisions[-1]['skill'] == 'RETURN_PARK',
                'Missing return skill or incomplete order')
    else:
        require(len(receipts) < len(preview), 'Unexpected Full after completion')
    require(not require_replan or codex_changes > 0, 'No accepted Codex reordering')
    remaining = [preview[i] for i in sorted(i for q in pending.values() for i in q)]
    review_ticks = sum(b['tick']-a['tick'] for a, b in zip(rows, rows[1:]) if a['stage'] == 'Review')
    return dict(run_id=run, flexible=flexible, preview_order=preview, accepted_order=selected,
                order=selected+remaining, revisions=revision, codex_replans=codex_changes,
                queries=queries, cancellations=cancellations,
                providers=dict(Counter(e['provider'] for e in decisions)),
                decisions=decisions, receipts=receipts, review_s=review_ticks/100)


def audit(trace, plan, events, *, require_replan=False, require_query=False,
          replay_clouds=False, require_crossings=False):
    try:
        rows, stream = read_trace(trace), read_events(events)
        record = match_events(load_plan(plan), rows, stream,
                              require_replan=require_replan, require_query=require_query)
        record['progress_events'] = feedback_trace(rows, stream)
        report = dispatch(trace, plan, source_order=record['order'])
        report['agent'] = record
    except (OSError, KeyError, TypeError, ValueError, IndexError, OverflowError, csv.Error) as exc:
        return dict(passed=False, errors=[str(exc)])
    if not report['passed'] or not (replay_clouds or require_crossings):
        return report
    from check_mixed import check_crossings, replay, traffic
    try:
        cycles = report['cycles']
        if replay_clouds:
            report['lidar_replay'] = replay(Path(trace), rows, cycles)
        if require_crossings:
            require({c['source'] for c in cycles} == set(BAYS), 'Missing a bay for traffic audit')
            report['avoidance'] = traffic(rows, cycles)
            check_crossings(report['avoidance']['detours'], cycles)
    except (ValueError, RuntimeError, KeyError, OSError, IndexError, StopIteration) as exc:
        report.update(passed=False, errors=[str(exc)])
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('plan', type=Path, help='Original approved v1 JSON')
    parser.add_argument('events', type=Path, help='ROS 2 execution journal (JSONL)')
    parser.add_argument('--require-replan', action='store_true',
                        help='Require an actual Codex selection changing the pending order')
    parser.add_argument('--require-query', action='store_true',
                        help='Require a matching ROS environment query for every accepted skill')
    parser.add_argument('--replay', action='store_true', help='Recompute entries from YARD_CAPTURE=1')
    parser.add_argument('--require-crossings', action='store_true',
                        help='Verify both moving pallet detours and rejoins in the mixed traffic scenario')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and args.output.resolve() in (args.trace.resolve(), args.plan.resolve(), args.events.resolve()):
        parser.error('Output must be distinct from the three inputs')
    report = audit(args.trace, args.plan, args.events, require_replan=args.require_replan,
                   require_query=args.require_query, replay_clouds=args.replay,
                   require_crossings=args.require_crossings)
    text = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.output:
        args.output.write_text(text+'\n', encoding='utf-8')
    print(text)
    raise SystemExit(0 if report['passed'] else 1)
