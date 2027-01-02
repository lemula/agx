"""How far did the target move *beyond filter settling*, before bucket breakout?

Compare the logged predictor to holding its first active value, leaving the
filter, GRU, inputs, prior and all four modulation scores intact. The latter
is an offline action readout. It produces no new receipts or physical trial.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_design import SEEDS, artifact
from v3_cycle_material import _trial, _SCALE
from v3_cycle_patches import paired, verify
from v3_cycle_replay import load
from v3_cycle_run import digest, HELD_OUT
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check
from shantui_yard.v3_cycle_actor import ALPHA, D_INITIAL, CycleActor, head


class Capture(CycleActor):
    def scores(self, x):
        self.raw_scores = super().scores(x)
        return self.raw_scores


def settle(predictions):
    """Logged and constant-input versions of the original scalar recursion."""
    x = np.asarray(predictions, dtype=float)
    check(x.ndim == 1 and len(x) and np.isfinite(x).all(), 'No predictions')
    result = np.empty((len(x), 2))
    state = np.full(2, D_INITIAL)
    for i, p in enumerate(x):
        state = (1.-ALPHA)*state + ALPHA*np.array((p,x[0]))
        result[i] = state
    return result


def before_stop(speed, ticks, release):
    """Exclude a persistent stop from its first tick, never read past terminal."""
    if not len(ticks):
        return None, 0
    start = int(ticks[0])
    check(np.array_equal(ticks, np.arange(start, start+5*len(ticks), 5)) and
          0 <= start <= ticks[-1] < len(speed), 'Discontinuous contact time')
    x = abs(np.asarray(speed)[start:]) <= .025
    ends = np.flatnonzero(np.convolve(x.astype(int), np.ones(10, int), 'valid') == 10) if len(x)>=10 else []
    stop = start+int(ends[0]) if len(ends) else None
    cut = min(k for k in (len(speed), release, stop) if k is not None)
    return stop, int(np.sum(ticks < cut))


def describe(ticks, target, action_shift):
    if not len(ticks):
        return None
    extra = (target[:, 0]-target[:, 1])*1000.
    check(np.isfinite(target).all() and np.isfinite(action_shift).all() and
          target.shape==(len(ticks),2) and action_shift.shape==(len(ticks),4),
          'Bad aligned data')
    changed = np.flatnonzero(abs(extra) >= 1.)
    return dict(n=len(ticks), last_tick=int(ticks[-1]),
                span_mm=float(np.ptp(target[:,0])*1000.),
                beyond_peak_mm=float(abs(extra).max()), beyond_end_mm=float(extra[-1]),
                first_1mm=int(ticks[changed[0]]) if len(changed) else None,
                action_peak_si=abs(action_shift).max(0).tolist())


def replay(prefix, r, actor, nominal):
    series = _trial(prefix)
    check(series['identity']==(digest(nominal),digest(actor),-1) and r['actor']==digest(actor) and
          not r['spec']['disable'] and r['spec']['goal'] is None and r['spec']['sample'] is None
          and len(series['cmd'])==r['ticks'], 'Unexpected intervention, identity or timebase')
    k = np.flatnonzero(series['obs'][:r['decisions'],120])
    release = (r['physical'].get('breakout') or {}).get('tick')
    stop, n = before_stop(series['pose'][:r['ticks'],1], 5*k, release)
    row = dict(start_tick=int(5*k[0]) if len(k) else None, stop_tick=stop, breakout_tick=release,
               actor=r['actor'], medium=r['spec']['medium'], passed=r['passed'],
               first_prediction_m=None, moving=None, trace=[])
    if not n:
        return row
    k = k[:n]
    goals = series['goals'][k]
    target = settle(goals[:,0])
    check(np.max(abs(target[:,0]-goals[:,1])) < 2.e-7, 'Altered goal filter')
    net = Capture(actor, digest(nominal))
    shift = []
    for i in range(k[-1]+1):
        x = series['obs'][i]
        original = net.step(x)
        check(np.array_equal(original, series['action'][i]), 'Changed replay')
        if i < k[0]:
            continue
        j = i-k[0]
        check(abs(net.prediction-goals[j,0])<2.e-7, 'Changed prediction')
        fixed = head(x, net.raw_scores, target[j,1], net.rise, net.params).astype(np.float32)
        shift.append((original.astype(float)-np.tanh(fixed).astype(float))*_SCALE)
    row.update(first_prediction_m=float(goals[0,0]), moving=describe(5*k,target,np.asarray(shift)),
               trace=target.tolist())
    return row


def one(task):
    name, actor, nominal, folder, r = task
    with open_prefix(folder, name) as prefix:
        result = replay(prefix, r, actor, nominal)
    return name, result


def compare(a, b):
    """Align by first active decision age. Do not equate this to matched commands."""
    n = min(len(a['trace']),len(b['trace']))
    if not n:
        return None
    diff = (np.asarray(b['trace'][:n])-np.asarray(a['trace'][:n]))*1000.
    evolution = diff[:,0]-diff[:,1]
    return dict(common_decisions=n, prediction_at_entry_mm=(b['first_prediction_m']-a['first_prediction_m'])*1000.,
                peak_target_gap_mm=float(abs(diff[:,0]).max()),
                peak_beyond_gap_mm=float(abs(evolution).max()),
                offsets={str(i*50):dict(target_mm=float(diff[i,0]), beyond_mm=float(evolution[i]))
                         for i in (0,5,10,20) if i<n})


def summarize(rows, peers):
    moving = [v['moving'] for k,v in rows.items() if k in peers and v['moving']]
    valid = [v['aligned'] for v in peers.values() if v['aligned']]
    out = dict(n=len(peers), moving=len(moving), pairs=len(valid),
               exact_native=sum(x['exact_at_onset'] for x in peers.values()))
    if moving:
        out.update(average_span_mm=float(np.mean([x['span_mm'] for x in moving])),
                   average_beyond_mm=float(np.mean([x['beyond_peak_mm'] for x in moving])),
                   max_beyond_mm=max(x['beyond_peak_mm'] for x in moving),
                   n_at_least_mm={str(u):sum(x['beyond_peak_mm']>=u for x in moving) for u in (1,5,10)},
                   action_peaks_si=np.max([x['action_peak_si'] for x in moving],axis=0).tolist())
    if valid:
        out.update(average_pair_peak_mm=float(np.mean([x['peak_target_gap_mm'] for x in valid])),
                   average_pair_beyond_mm=float(np.mean([x['peak_beyond_gap_mm'] for x in valid])))
    return out


def patch_record(src, proof):
    # v3_cycle_patches keys the ledger by comparison name, without the JSON suffix.
    check(src.suffix == '.json' and proof['records'].get(src.stem) == digest(src),
          'Changed patch comparison')
    return load(src)


def diagnostics(book, test, nominal, patches, output, jobs=4):
    panel, plan = grid(book, test, nominal)
    proof = load(patches/'audit.json')
    check(jobs>0 and proof['seal']==digest(test/'sealed.json'), 'Changed seal or worker count')
    result = dict(seal=proof['seal'], patches=digest(patches/'audit.json'), data={},
                  note='Targets in m, signed difference is unseen minus local known. Compare by contact age. '
                       'Exclude Breakout and 100 ms at |v| <= 0.025 m/s from first low-speed tick. '
                       'Only the target channel changes in a fixed-history readout. No new physical trajectory.')
    for label in ['frozen']+['adaptive'+str(s) for s in SEEDS]:
        actor = artifact(book, label)
        tasks = [(k,actor,nominal,test/k[:2]/label,r) for k,r in panel[label].items()]
        with ProcessPoolExecutor(jobs) as pool:
            rows = dict(pool.map(one,tasks))
        peers = {}
        for station in ('R','S'):
            for medium in sorted(HELD_OUT):
                pairs, site, control, other = paired(plan,test,label,station,medium)
                src = patches/f'{label}-{station}-{medium}.json'
                data = patch_record(src, proof)
                verify(data, other, control, medium)
                for key,(a,b) in pairs.items():
                    check(b.name not in peers and data['station']==site and data['label']==label and
                          rows[a.name]['medium']==control and rows[b.name]['medium']==medium,
                          'Wrong material pairing')
                    peers[b.name] = dict(reference=a.name, site=site,
                        exact_at_onset=data['pairs'][key]['prefix']['matched_at_native_onset'],
                        aligned=compare(rows[a.name],rows[b.name]))
        check(set(peers)==set(plan['groups']['unseen']), 'Missing assignments')
        stats = summarize(rows,peers)
        result['data'][label] = dict(rows=rows,peers=peers,stats=stats)
        print(label,stats,flush=True)
    record_once(output,result)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for f in ('book','test','nominal','patches','out'):
        cli.add_argument(f,type=Path)
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    diagnostics(args.book,args.test,args.nominal,args.patches,args.out,args.jobs)
