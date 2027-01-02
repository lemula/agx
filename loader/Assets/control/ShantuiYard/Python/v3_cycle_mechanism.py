"""Simulation-only target and channel interventions on a frozen recurrent policy."""
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_arms import transform
from v3_cycle_design import artifact, read_plan, SEEDS
from v3_cycle_material import _trial, _CMD_TOL, _SCALE
from v3_cycle_replay import load
from v3_cycle_run import digest, write, trial
from v3_cycle_testbench import collect, verified_plan
from v3_cycle_train import record_once
from v3_dataset import check

TARGETS = {'low': 1.11, 'middle': 1.145, 'high': 1.175}
DISABLE = ('speed', 'rate', 'lift', 'curl', 'all')
LESIONS = ('no_preview', 'base_network', 'base_gains')
MAIN = 'adaptive'+str(SEEDS[0])  # selected a priori, no best-seed screening


def calibration():
    out = {}
    for i, height in enumerate((1.012, 1.082)):
        for j, station in enumerate(('S', 'R')):
            for medium in ('sand', 'rock'):
                out[f'c{i+1}{station}{medium[0]}'] = trial(station, medium, height, 1734000+i*2+j)
    return out


def interventions(spec):
    """Intervene for the entire valid contact window. Never modify an inactive target."""
    items = spec['planned']
    targets = {k:items[k] for k in spec['groups']['unseen'] if k[1] in '24'}
    channels = {k:items[k] for k in ('g3SS', 'g3RR')}
    gains = {k:v for k, v in items.items() if k[1] == '4'}
    return {**{m:{k:dict(v, goal=g) for k, v in targets.items()} for m, g in TARGETS.items()},
            **{'off_'+d:{k:dict(v, disable=d) for k, v in channels.items()} for d in DISABLE},
            **{arm:gains for arm in LESIONS}}


def prepare(book, out):
    rng = np.random.default_rng(49487)
    arms = interventions(read_plan(book))
    names = list(arms)
    rng.shuffle(names)
    sequence = []
    for arm in names:
        trials = list(arms[arm])
        rng.shuffle(trials)
        sequence.append(dict(arm=arm, assignment={k:arms[arm][k] for k in trials}))
    out.mkdir(exist_ok=False, parents=True)
    write(out/'plan.json', dict(sequence=sequence, calibration=calibration(), goals=TARGETS,
                               main=MAIN, script=digest(Path(__file__)),
                               source=digest(book/'evaluation-plan.json')))


def calibrate(book, out, nominal, projects):
    p = load(out/'plan.json')
    check(p['calibration'] == calibration() and p['goals'] == TARGETS, 'Changed calibration')
    rates = {}
    for arm, goal in TARGETS.items():
        folder = out/'calibration'/arm
        trials = {k:dict(v, goal=goal) for k, v in calibration().items()}
        collect(folder, book/'start.npz', nominal, trials, projects, role='negative', scope='cut')
        rows = load(folder/'evaluation.json')
        rates[arm] = sum(r['course_pass'] for r in rows.values())/len(rows)
    record_once(out/'calibration.json', dict(rates=rates, feasible=min(rates.values()) >= .75,
                                            plan=digest(out/'plan.json')))


def probe(book, test, out, nominal, projects, start, count=1):
    spec, key = verified_plan(book, test, nominal)
    p = load(out/'plan.json')
    arms = interventions(spec)
    check(p['script'] == digest(Path(__file__)) and p['source'] == digest(book/'evaluation-plan.json')
          and p['main'] == MAIN and p['goals'] == TARGETS and
          len(p['sequence']) == len(arms) and
          {t['arm']:t['assignment'] for t in p['sequence']} == arms, 'Changed interventions')
    check(0 <= start < start+count <= len(arms), 'Invalid probe index')
    frozen = artifact(book, MAIN)
    for block in p['sequence'][start:start+count]:
        arm = block['arm']
        if arm in TARGETS:
            c = load(out/'calibration.json')
            check(c['feasible'] and c['plan'] == digest(out/'plan.json'), 'Outside pilot range')
        actor = frozen
        if arm in LESIONS:
            actor = out/(arm+'.npz')
            if not actor.exists():
                record = transform(frozen, nominal, actor, arm, book/'start.npz')
                write(out/(arm+'.json'), record)
            meta = load(out/(arm+'.json'))
            check(meta['parent'] == key['actors'][MAIN] and meta['intervention'] == arm
                  and meta['result'] == digest(actor), 'Changed checkpoint intervention')
        collect(out/arm, actor, nominal, block['assignment'], projects, role='negative')


def _diff(a, b, tolerance, period):
    common = min(len(a), len(b))
    delta = np.abs(a[:common]-b[:common])
    changes = np.flatnonzero((delta > tolerance).any(axis=1))
    return None if not len(changes) else int(changes[0]*period)


def paired_goal(low, high):
    """Only a divergence *after* the goal intervention supports its physical interpretation."""
    a, b = _trial(low), _trial(high)
    check(a['identity'] == b['identity'] and a['scene'] == b['scene'] and
          a['goals'] is not None and b['goals'] is not None, 'Actor or scene changed')
    out = dict(active_ticks=[a['active'], b['active']], exact_prefix=False,
               intervention_active=False, effective=False)
    k = a['active']
    if k is None or b['active'] != k:
        return out
    at = k//5
    out['exact_prefix'] = (np.array_equal(a['cmd'][:k], b['cmd'][:k]) and
                           np.array_equal(a['obs'][:at+1], b['obs'][:at+1]) and
                           np.array_equal(a['action'][:at], b['action'][:at]))
    out['goals_m'] = [float(x['goals'][at, 1]) for x in (a, b)]
    out['intervention_active'] = out['goals_m'][1] > out['goals_m'][0]
    first_any = _diff(a['action'], b['action'], 0., 5)
    first = _diff(a['action']*_SCALE, b['action']*_SCALE, _CMD_TOL, 5)
    accepted = _diff(a['cmd'], b['cmd'], _CMD_TOL, 1)
    out.update(first_raw_difference_tick=first_any, first_action_delta_tick=first,
               first_receipt_delta_tick=accepted)
    if first_any is not None:
        out['paired_to_first_difference'] = (
            np.array_equal(a['obs'][:first_any//5+1], b['obs'][:first_any//5+1]) and
            np.array_equal(a['cmd'][:first_any], b['cmd'][:first_any]))
    if first is not None:
        out['first_action_delta_si'] = ((b['action'][first//5]-a['action'][first//5])*_SCALE).tolist()
        out['same_inputs_through_action'] = np.array_equal(
            a['obs'][:first//5+1], b['obs'][:first//5+1])
    out['effective'] = bool(out['exact_prefix'] and out['intervention_active'] and
                            out.get('paired_to_first_difference') and first is not None and
                            accepted is not None and k <= first_any <= first <= accepted)
    return out


def goal_summary(root):
    """Keep failed, untriggered and unmatched assignments in the output ledger."""
    data = {key:load(root/key/'evaluation.json') for key in TARGETS}
    check(all(set(r) == set(data['low']) for r in data.values()), 'Missing goal assignment')
    result = {}
    for name in data['low']:
        outcomes = {k:r[name] for k, r in data.items()}
        base = outcomes['low']
        for arm, row in outcomes.items():
            check(row['spec'] == dict(base['spec'], goal=TARGETS[arm]) and row['actor'] == base['actor']
                  and row['scope'] == base['scope'], 'Unmatched target conditions')
        with ExitStack() as stack:
            low, high = [stack.enter_context(open_prefix(root/key, name)) for key in ('low', 'high')]
            pair = paired_goal(low, high)
        peak = [x['physical'].get('native_lip_peak_m') for x in outcomes.values()]
        check(all(v is None or np.isfinite(v) for v in peak), 'Invalid lip penetration')
        pair.update(native_peaks_m=peak, difference_m=peak[-1]-peak[0] if None not in peak[::2] else None,
                    passes=[x['course_pass'] for x in outcomes.values()],
                    template=base['spec'], per_arm=list(outcomes))
        result[name] = pair
    return result
