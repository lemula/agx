"""Paired, assigned-trial analysis for post-training target and channel interventions.

Use the original 417 checkpoint for every comparison. These are inference-time
probes. No claim that a separately retrained network behaves in the same way.
"""
import argparse
from math import fsum, isclose
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from v3_cycle_arms import transform
from v3_cycle_contrast import contrast, _interval, _resample, _divide
from v3_cycle_design import artifact
from v3_cycle_factor import metrics
from v3_cycle_mechanism import MAIN, TARGETS, LESIONS, goal_summary, interventions
from v3_cycle_replay import load
from v3_cycle_run import digest
from v3_cycle_testbench import grid, verify_part, signature
from v3_cycle_train import record_once
from v3_dataset import check


def dose(pairs, cluster):
    """Deep minus shallow. Keep unpaired assignments and missing peaks explicit."""
    check(pairs and set(pairs) == set(cluster), 'Incomplete penetration assignment')
    names = sorted(pairs)
    group = sorted(set(cluster.values()))
    indices = [group.index(cluster[k]) for k in names]
    samples, valid, effective = [], [], []
    for k in names:
        row = pairs[k]
        a, m, b = row['native_peaks_m']
        check(row['per_arm'] == list(TARGETS) and all(x is None or np.isfinite(x) for x in (a, m, b)),
              'Invalid penetration ordering')
        delta = row['difference_m']
        if a is None or b is None:
            check(delta is None, 'A missing physical measure cannot be replaced')
        else:
            check(delta is not None and isclose(delta, b-a, abs_tol=1.e-12), 'Target effect mismatch')
        samples.append(0. if delta is None else 1000.*delta)
        valid.append(delta is not None)
        effective.append(bool(row['effective']) and delta is not None)
    y = np.array(samples, dtype=float)
    n = np.asarray(valid)
    data = _resample(dict(x=y[None, :], n=n[None, :]), indices, 10000, 4105)
    available = _interval(_divide(data['x'], data['n']), len(group) > 1)
    def avg(mask):
        return fsum(y[mask])/sum(mask) if any(mask) else None
    return dict(assigned=len(names), observed=sum(valid), cluster_count=len(group),
                all_assigned_mm=available if all(valid) else None, observed_mm=available,
                exact_prefix=sum(x['exact_prefix'] for x in pairs.values()),
                effective=sum(x['effective'] for x in pairs.values()),
                effective_measured=sum(effective), effective_mean_mm=avg(effective),
                positive_measured=int(np.sum(y[n] > 0.)), missing=[k for k in names if pairs[k]['difference_m'] is None],
                nonconforming=[k for k in names if not pairs[k]['effective']])


def compare(original, variant, cluster):
    """Use the identical physical template, allowing only goal or channel interventions."""
    pair = contrast({'main':original}, {'probe':variant}, allow_intervention=True,
                    cluster=cluster, bootstrap=10000, seed=4105)
    base, active = (metrics(list(batch.values())) for batch in (original, variant))
    check(isclose(base['qeff_tph'], pair['base']['qeff_tph'], abs_tol=1.e-9) and
          isclose(active['qeff_tph'], pair['candidate']['qeff_tph'], abs_tol=1.e-9),
          'Inconsistent intervention receipt')
    def receipt(batch):
        return {k:dict(passed=v['passed'], reason=v['reason'], final=v['physical']['final'],
                        weighed=v['physical']['weighed'], tipped=v['physical']['tipped'],
                        seconds=v['seconds'], net_kg=v['kg'],
                        peak_m=v['physical'].get('native_lip_peak_m'),
                        active=v['drive']['goal']) for k, v in batch.items()}
    return dict(original=base, probe=active, template_count=len(cluster),
                clusters=len(set(cluster.values())), qeff_change=pair['paired']['qeff_diff_tph'],
                outcomes=pair['cells'], interventions=pair['design']['interventions'],
                baseline_events=receipt(original), probe_events=receipt(variant))


def parent(book, root, nominal, mode):
    actor = artifact(book, MAIN)
    if mode not in LESIONS:
        return digest(actor)
    with TemporaryDirectory() as tmp:
        item = Path(tmp)/'variant.npz'
        expected = transform(actor, nominal, item, mode, initial=book/'start.npz')
        observed = load(root/(mode+'.json'))
        check(expected == observed and observed['result'] == digest(root/(mode+'.npz')),
              'Different policy substitution')
        return observed['result']


def summarize(book, test, root, nominal, out):
    panel, plan = grid(book, test, nominal)
    design = load(root/'plan.json')
    check(design['main'] == MAIN and design['source'] == digest(book/'evaluation-plan.json') and
          design['goals'] == TARGETS, 'Unrelated protocol')
    jobs = interventions(plan)
    check(len(jobs) == len(design['sequence']) and
          jobs == {s['arm']:s['assignment'] for s in design['sequence']}, 'Wrong intervention list')
    data, proof = {}, {}
    for mode, assignments in jobs.items():
        folder = root/mode
        sha = parent(book, root, nominal, mode)
        verify_part(folder, sha, nominal, assignments, role='negative')
        proof[mode] = signature(folder, assignments)
        check(proof[mode] == load(folder/'verified.json'), 'Unverified probe logs')
        rows = load(folder/'evaluation.json')
        check(set(rows) == set(assignments) and all(r['actor'] == sha and r['spec'] == assignments[n]
              and r['name'] == n and r['scope'] == 'full' for n, r in rows.items()), 'Wrong assessment')
        data[mode] = compare({k:panel[MAIN][k] for k in rows}, rows, {k:plan['cluster'][k] for k in rows})
    pairs = goal_summary(root)
    check(pairs == load(root/'pairs.json') and set(pairs) == set(jobs['low']), 'Changed paired goals')
    estimate = dose(pairs, {k:plan['cluster'][k] for k in pairs})
    record_once(out, dict(checkpoint=digest(artifact(book, MAIN)), evidence=proof, arms=data,
                          direction='probe minus original, and high minus low for penetration',
                          penetration=estimate, plan=digest(root/'plan.json'), seal=digest(test/'sealed.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('book', 'test', 'root', 'nominal', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    summarize(args.book, args.test, args.root, args.nominal, args.output)
