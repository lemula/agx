"""Verify the selected policy in four known scenarios, offline or in isolated editors.

This is a quick integration check. Its four repeats do not increase the
sample size of the original validation or select another checkpoint.
"""
import argparse
import json
from pathlib import Path

from v3_trace import check
from v3_travel_cases import evaluation
from v3_travel_data import TravelActor, evaluate
from v3_travel_run import YARD, digest, freeze, run, source, write
from v3_travel_select import aggregate


def scenarios():
    original = evaluation()
    return {k: original[k] for k in ('f3', 'h3', 'hr1', 'l1')}


def bundle(root):
    chosen = json.loads((root/'selection.json').read_text())
    actor = root/'selected/actor.npz'
    nominal = actor.with_name('nominal.json')
    check(chosen['selected'] == digest(actor) and chosen['nominal_sha256'] == digest(nominal)
          and chosen['code'] == source(YARD), 'Selection, nominal or runtime changed')
    TravelActor(actor, digest(nominal))
    return actor, nominal


def verify(folder, actor, nominal):
    plan = json.loads((folder/'protocol.json').read_text())
    cases = scenarios()
    check(plan['code'] == source(YARD) and plan['role'] == 'test' and
          plan['actor_sha256'] == digest(actor) and plan['nominal_sha256'] == digest(nominal)
          and all(plan['trials'].get(k) == spec for k, spec in cases.items()),
          'Unexpected test protocol')
    results = {}
    for k in cases:
        r = evaluate(folder, k, actor, nominal)
        results[k] = r
        print(k, 'PASS' if r['passed'] else 'FAIL',
              f"rear RMSE {1000*r['spatial_rmse'][0]:.3f} mm",
              f"peak carry {max(r['carry_peak_mm']):.3f} mm",
              f"outside interlock {r['drive']['combined_outside']}/{r['steps']}")
    return results


def main(args):
    actor, nominal = bundle(args.root.resolve())
    folder = args.root/'validation/policy'
    if args.projects:
        check(args.output is not None, 'Use a new --output directory for physical repeats')
        folder = args.output.resolve()
        freeze(folder, actor, nominal, scenarios(), 'test')
        run(folder, actor, nominal, args.projects, list(scenarios()), args.domain)
    else:
        check(args.output is None, 'Offline verification is read only')
    records = verify(folder, actor, nominal)
    if args.projects:
        write(folder/'evaluation.json', records)
    summary = aggregate(list(records.values()))
    print('actor', digest(actor), 'passed', summary['passed'], '/', summary['attempts'])
    return 0 if summary['passed'] == len(records) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--projects', nargs='+', type=Path, help='Isolated, built editor copies')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--domain', type=int, default=91)
    raise SystemExit(main(parser.parse_args()))
