"""Read-only audit of bucket curl tracking during Tip, distinct from low transport.

A measured position outside a command range is not the same thing as an
out-of-range command. Quantify whether there is an intersection between
stroke, follow and slew bounds. Never alter the simulator or acceptance rules.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_replay import file
from v3_cycle_run import digest
from v3_cycle_testbench import grid
from v3_cycle_train import record_once
from v3_dataset import check
from v3_travel_capacity import CURL_FORCE
from shantui_yard.v3_short import BUDGET

LOW, HIGH, LEAD = -.150, .115, .014


def quantify(ticks, measured, previous, forces, accepted):
    """All inputs are pre-action values aligned at 100 Hz."""
    n = len(ticks)
    check(n and np.all(np.diff(ticks) == 1) and
          all(x.shape == (n,) and np.isfinite(x).all() for x in (measured,previous,forces,accepted))
          and np.all(accepted[:-1]) and (abs(forces) <= CURL_FORCE + 1.).all(), 'Invalid dump time grid')
    lower = np.maximum(np.maximum(LOW, measured-LEAD), previous-BUDGET[3])
    upper = np.minimum(np.minimum(HIGH, measured+LEAD), previous+BUDGET[3])
    error = (measured-previous)*1000.
    gap = 1000.*np.maximum(0., lower-upper)
    j = int(np.argmax(abs(error)))
    edge = np.flatnonzero(gap > .001)
    limited = np.abs(np.abs(forces)-CURL_FORCE) <= 1.
    return dict(steps=n, first_tick=int(ticks[0]), last_tick=int(ticks[-1]),
                min_measured_mm=float(measured.min()*1000.), min_command_mm=float(previous.min()*1000.),
                below_command_range=int((measured < LOW-1.e-6).sum()),
                force_limit_steps=int(limited.sum()), peak_force_n=float(max(abs(forces))),
                max_abs_error_mm=float(abs(error[j])), peak_tick=int(ticks[j]),
                previous_at_peak_mm=float(previous[j]*1000.), measured_at_peak_mm=float(measured[j]*1000.),
                limit_previous_20ms=bool(limited[max(0,j-2):j].any()),
                slew_mm=float(BUDGET[3]*1000.), lead_mm=LEAD*1000.,
                infeasible_steps=len(edge), max_gap_mm=float(gap.max()),
                first_conflict_tick=int(ticks[edge[0]]) if len(edge) else None,
                conflict_accepted=int(accepted[edge].sum()), terminal_hold=not bool(accepted[-1]))


def audit(folder, name, report):
    with open_prefix(folder, name) as prefix:
        with file(prefix,'exec.csv').open() as stream:
            rows = list(csv.DictReader(stream))
    check(len(rows)==report['ticks']+1 and rows[-1]['stage']==report['physical']['final']
          and rows[-1]['accepted']=='0', 'Wrong termination')
    # A transition row contains the next stage. Its command becomes the
    # previous command of the first pre-action sample in that new stage.
    selected = [i for i in range(1,len(rows)) if rows[i-1]['stage']=='Tip']
    if not selected:
        return None
    check(all(int(rows[i]['tick'])==i and rows[i-1]['accepted']=='1' for i in selected), 'Missing receipt')
    def column(key, lag=0):
        return np.array([float(rows[i-lag][key]) for i in selected])
    result = quantify(np.array(selected),column('curl'),column('curl_cmd',1),
                      column('curl_n'),column('accepted').astype(bool))
    if report['actor'] is not None:
        check(result['conflict_accepted']==0, 'Accepted outside all feasible bounds')
    result.update(passed=report['passed'], tipped=report['physical']['tipped'],
                  policy_control=report['actor'] is not None, terminal=rows[-1]['stage'])
    return result


def _one(job):
    label,folder,name,row=job
    return label,name,audit(folder,name,row)


def summarize(book,test,nominal,out,jobs):
    panel,_=grid(book,test,nominal)
    items=[(label,test/name[:2]/label,name,r) for label,cells in panel.items() for name,r in cells.items()]
    result={k:{} for k in panel}
    with ProcessPoolExecutor(jobs) as workers:
        for label,name,x in workers.map(_one,items):
            result[label][name]=x
    record_once(out,dict(traces=result,seal=digest(test/'sealed.json'),curl_n=CURL_FORCE,
                        reference='Engineering comparison only. B0 does not use the policy ramp.'))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    for arg in ('book','test','nominal','out'):
        cli.add_argument(arg,type=Path)
    cli.add_argument('--jobs',default=4,type=int)
    args=cli.parse_args()
    summarize(args.book,args.test,args.nominal,args.out,args.jobs)
