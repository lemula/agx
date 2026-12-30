"""Inspect true and measured alignment from the policy handover through tipping.

A leg can earn all travel credit and still be followed by a failed withdrawal.
Use the first observation in BackClear (one tick after the transition output).
Report early stops explicitly. These repeated conditions are not independent.
"""
import argparse
import csv
import json
from pathlib import Path
from math import hypot, remainder, sin, tau

from v3_collect import write
from v3_trace import check
from v3_travel_capacity import evaluation_groups
from v3_travel_report import csv_rows
from v3_travel_run import digest

POINTS = ('handover', 'tip', 'rollback', 'withdraw')


def assigned(root):
    batches = {'': 5, 'transfer/': 3, 'adaptive/': 6, 'reserve/': 3, 'approach/': 2,
               'replicates/repeat1/': 2, 'replicates/repeat2/': 2,
               'value/adaptive/': 4, 'value/single/': 4, 'value/fixed/': 4, 'guard/': 4, 'pace/': 3}
    train = [prefix+f'train{i:02}' for prefix, n in batches.items() for i in range(n)]
    # LPV rolls through its own handover and has no policy-owned Raise.
    return train+[k for k in evaluation_groups(root) if k != 'pace/test/lpv/route']


def clearance(y, yaw, hinge):
    """Pre-action criterion in Mission._dock for the standard loading law."""
    return abs(y) <= .18 and abs(yaw) <= .09 and abs(hinge) <= .07


def failure_phase(start, tick):
    if start is None:
        return 'before_withdrawal'
    check(tick >= start, 'Failure precedes first withdrawal')
    return 'first_input' if tick == start else 'during_withdrawal'


def terminal_info(row, *, rejected=False):
    """The same endpoint fault string occurs in the policy and the LPV suffix."""
    travel = row['travel']
    result = dict(terminal_tick=int(row['tick']), terminal_stage=row['stage_pre'],
                  terminal_writer=travel['writer'], endpoint_mm=None, endpoint_yaw_rad=None,
                  gate_x_mm=None, gate_y_mm=None, gate_projection_mm=None, gate_yaw_rad=None,
                  gate_hinge_rad=None, gate_height_m=None, gate_lift_mm=None,
                  gate_curl_mm=None, gate_violations=None)
    if rejected:
        check(row['cmd']['stage'] == 'Raise' and travel['writer'] == 'policy'
              and travel['arrived'], 'Not a verified handover')
        result.update(terminal_tick=int(row['tick'])+1, terminal_stage='Raise', terminal_writer='fusion')
        return result
    if row['cmd']['reason'] == 'Transport ended without alignment or clearance':
        # A hold has no action. Score the precise sensor frame that caused
        # the hold, independently of the previous accepted travel command.
        m = row['obs']
        x, y = m['x']-7., m['y']-row['supervisor']['dock_y']
        projected = y+(8.70-m['x'])*sin(m['yaw'])
        height = min(m['lip_height'], m['heel_height'])
        tests = dict(x=abs(x) <= .08, y=abs(y) <= .09, projection=abs(projected) <= .065,
                     yaw=abs(m['yaw']) <= .03, hinge=abs(m['gamma']) <= .01,
                     lift=m['lift'] >= .255, curl=abs(m['curl']-.095) < .004,
                     height=height >= 1.45+.40)
        failed = [k for k, passed in tests.items() if not passed]
        check(failed and row['stage_pre'] == 'EnterDock' and row['cmd']['stage'] == 'Fault',
              'Unconfirmed entry gate failure')
        result.update(gate_x_mm=x*1000., gate_y_mm=y*1000., gate_projection_mm=projected*1000.,
                      gate_yaw_rad=m['yaw'], gate_hinge_rad=m['gamma'], gate_height_m=height,
                      gate_lift_mm=1000.*m['lift'], gate_curl_mm=1000.*m['curl'],
                      gate_violations=','.join(failed))
    if row['cmd']['reason'] == 'Travel endpoint error':
        m = row['obs']
        target = row['path_pre']['goal']
        error = hypot(m['x']-target[0], m['y']-target[1])
        yaw = remainder(m['yaw']-target[2], tau)
        check(error > .14 or abs(yaw) > .06, 'Unconfirmed endpoint fault')
        result.update(endpoint_mm=1000.*error, endpoint_yaw_rad=yaw)
    return result


def frames(truth):
    times = {}
    for row in truth:
        key = {'Raise': 'handover', 'Tip': 'tip', 'RollBack': 'rollback', 'BackClear': 'withdraw'}.get(
            row['stage'])
        if key and key not in times:
            times[key] = int(row['tick'])+int(key == 'withdraw')
    check(tuple(times) == POINTS[:len(times)], 'Unexpected order of work phases')
    return times


def analyze(base, key, *, example=False):
    with (base/(key+'.csv')).open() as stream:
        truth = list(csv.DictReader(stream))
    at = frames(truth)
    end = truth[-1]
    result = dict(terminal=end['stage'], receiver=end['receiver'])
    for event in POINTS:
        result[event+'_tick'] = at.get(event)
        result[event+'_mm'] = None
    result.update(projected_mm=None, tip_change_mm=None, withdrawal_change_mm=None, first_allowed=None,
                  withdrawal_yaw_rad=None, withdrawal_hinge_rad=None, reason='',
                  failure_phase=None, corridor_tick=None, corridor_y_mm=None,
                  corridor_truth_mm=None, corridor_yaw_rad=None, corridor_hinge_rad=None)
    targets = {t: point for point, t in at.items()}
    with (base/(key+'.obs.jsonl')).open() as stream:
        for k, line in enumerate(stream):
            if k not in targets and k != int(end['tick']):
                continue
            row = json.loads(line)
            check(k == row['tick'], 'Input index mismatch')
            if k == int(end['tick']):
                result.update(terminal_info(row))
                result['reason'] = row['cmd']['reason']
                if result['reason'].endswith(' corridor error'):
                    dock = float(row['supervisor']['dock_y'])
                    m = row['obs']
                    check(end['stage'] == 'Fault' and not clearance(m['y']-dock, m['yaw'], m['gamma']),
                          'Inconsistent terminal corridor violation')
                    result.update(failure_phase=failure_phase(at.get('withdraw'), k),
                                  corridor_tick=k, corridor_y_mm=1000.*(m['y']-dock),
                                  corridor_truth_mm=1000.*(float(end['y'])-dock),
                                  corridor_yaw_rad=m['yaw'], corridor_hinge_rad=m['gamma'])
            if k not in targets:
                continue
            event = targets[k]
            dock = float(row['supervisor']['dock_y'])
            m = row['obs']
            y = m['y']-dock
            result[event+'_mm'] = 1000.*y
            if event == 'handover':
                check(row['stage_pre'] == 'EnterDock' and row['cmd']['stage'] == 'Raise' and
                      row['travel']['writer'] == 'policy', 'Unexpected transfer')
                result['projected_mm'] = 1000.*(y+(8.7-m['x'])*sin(m['yaw']))
            elif event == 'withdraw':
                check(row['stage_pre'] == 'BackClear', 'Missing first withdrawal observation')
                result['withdrawal_yaw_rad'] = m['yaw']
                result['withdrawal_hinge_rad'] = m['gamma']
                result['first_allowed'] = clearance(y, m['yaw'], m['gamma'])
                if not result['first_allowed']:
                    check('corridor error' in row['cmd']['reason'], 'Unexpected corridor decision')
            else:
                check(row['cmd']['stage'] == dict(tip='Tip', rollback='RollBack')[event],
                      'Missing discharge transition')
    if 'terminal_writer' not in result and end['stage'] == 'Fault':
        from check_dispatch import read_trace
        from v3_travel_data import rejected_dock_fault
        with (base/(key+'.exec.csv')).open() as stream:
            receipt = list(csv.DictReader(stream))[-1]
        check(k == int(end['tick'])-1 == at.get('handover') and receipt['accepted'] == '0'
              and receipt['stage'] == 'Fault', 'Missing terminal command owner')
        result['reason'] = rejected_dock_fault(base, key, read_trace(base/(key+'.csv')), row, receipt)
        result.update(terminal_info(row, rejected=True))
    check('terminal_writer' in result and all(result[p+'_mm'] is not None for p in at),
          'Missing measurement or terminal command owner')
    if 'rollback' in at:
        result['tip_change_mm'] = result['rollback_mm']-result['tip_mm']
    if 'withdraw' in at:
        result['withdrawal_change_mm'] = result['withdraw_mm']-result['handover_mm']
    details = []
    if example:
        check('withdraw' in at, 'Need a full handover example')
        for record in truth:
            tick = int(record['tick'])
            if at['handover'] <= tick <= (result['corridor_tick'] or at['withdraw']):
                details.append(dict(tick=tick, stage=record['stage'], x_m=record['x'],
                                    true_mm=1000.*(float(record['y'])-dock),
                                    measured_mm=1000.*(float(record['est_y'])-dock),
                                    speed_mps=record['speed'], curl_m=record['curl']))
    return result, details


def summarize(rows):
    q = [v for v in rows if v['first_allowed'] is not None]
    passed = [v for v in q if v['first_allowed']]

    def maxabs(name):
        # Earlier stages can have observations even if withdrawal is never reached.
        return max((abs(v[name]) for v in rows if v.get(name) is not None), default=None)

    return dict(assigned=len(rows), handover=sum(v['handover_mm'] is not None for v in rows),
                withdrawn=len(q), incomplete=len(rows)-len(q), allowed=len(passed),
                rejected=[r['case'] for r in q if not r['first_allowed']],
                h03_failures=sum(v.get('reason') == 'H03 corridor error' for v in rows),
                h04_failures=sum(v.get('reason') == 'H04 corridor error' for v in rows),
                late_failures=[r['case'] for r in q if r.get('failure_phase') == 'during_withdrawal'],
                max_handover_mm=maxabs('handover_mm'), max_withdraw_mm=maxabs('withdraw_mm'),
                max_change_mm=maxabs('withdrawal_change_mm'), max_tip_drift_mm=maxabs('tip_change_mm'))


def report(root, nominal, output, *, groups=None):
    measures, summaries, examples = [], {}, []
    expected = digest(nominal)
    for group in assigned(root) if groups is None else groups:
        base = root/group
        plan = json.loads((base/'protocol.json').read_text())
        check(plan['nominal_sha256'] == expected, 'Changed nominal response')
        active = []
        for name, spec in plan['trials'].items():
            if spec['course'] not in ('haul', 'circuit'):
                continue
            review = group in ('value/adaptive/train01', 'value/fixed/train01',
                               'value/single/train01', 'guard/train01') and name == 'e02'
            result, window = analyze(base, name, example=review)
            if result['failure_phase'] == 'during_withdrawal':
                result, window = analyze(base, name, example=True)
            result['after_transfer'] = (result['terminal'] == 'Fault' and result['handover_tick'] is not None
                                        and result['terminal_writer'] != 'policy')
            item = dict(group=group, case=name, seed=spec['seed'], actor=plan['actor_sha256'], **result)
            active.append(item)
            examples.extend(dict(group=group, case=name, **row) for row in window)
        if active:
            summaries[group] = summarize(active)
            measures.extend(active)
    output.mkdir(parents=True, exist_ok=False)
    write(output/'summary.json', summaries)
    csv_rows(output/'withdrawals.csv', measures)
    if examples:
        csv_rows(output/'profiles.csv', examples)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('root', 'nominal', 'output'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    report(args.root, args.nominal, args.output)
