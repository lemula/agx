"""Freeze every validation arm before opening any held-out Unity result."""
import argparse
import json
from pathlib import Path
from shutil import copyfile

from v3_collect import write
from v3_trace import check
from v3_travel_run import YARD, digest, source, freeze, run
from v3_travel_cases import evaluation, ablations, circuit, extended
from v3_travel_sensitivity import zero_modulation
from v3_travel_data import validate

# The last three arms are separate probes, never pooled with the main 28.
ARMS = {
    'policy': ('selected', 'test', evaluation()),
    'initial': ('initial', 'test', evaluation()),
    'noPPO': ('calibrated/initial', 'test', evaluation()),
    'noModulation': ('noModulation', 'test', evaluation()),
    'lpv': ('initial', 'lpv', evaluation('lpv')),
    'negative': ('selected', 'negative', ablations()),
    'extended': ('selected', 'extended', extended()),
    'circuit': ('selected', 'circuit', circuit()),
}


def prepare(root, nominal, winner):
    selection = json.loads((root/'selection.json').read_text())
    check(digest(winner) == selection['selected'] and digest(nominal) == selection['nominal_sha256']
          and selection['code'] == source(YARD), 'Different deployment from model selection')
    check(not any((root/name).exists() for name in ('selected', 'noModulation', 'validation')),
          'Validation already prepared')
    for name in ('initial/actor.npz', 'calibrated/initial/actor.npz'):
        check((root/name).is_file(), 'Prepare both independent baseline actors first')
    (root/'selected').mkdir()
    copyfile(winner, root/'selected/actor.npz')
    copyfile(nominal, root/'selected/nominal.json')
    zero_modulation(winner, nominal, root/'noModulation')
    target = root/'validation'
    digests = {}
    for label, (ref, role, assignments) in ARMS.items():
        folder = target/label
        freeze(folder, root/ref/'actor.npz', nominal, assignments, role)
        digests[label] = digest(folder/'protocol.json')
    write(target/'manifest.json', dict(selection=digest(root/'selection.json'), protocols=digests))


def verify(root):
    validation = root/'validation'
    data = json.loads((validation/'manifest.json').read_text())
    check(data['selection'] == digest(root/'selection.json') and set(data['protocols']) == set(ARMS)
          and all(digest(validation/label/'protocol.json') == h for label, h in data['protocols'].items()),
          'Validation protocol changed')


def execute(root, nominal, labels, projects, domain, *, replay_only=False):
    verify(root)
    for label in labels:
        ref, role, cases = ARMS[label]
        actor = root/ref/'actor.npz'
        out = root/'validation'/label
        protocol = json.loads((out/'protocol.json').read_text())
        check(protocol['role'] == role and protocol['trials'] == cases and
              protocol['actor_sha256'] == digest(actor), 'Wrong comparison')
        pending = [k for k in cases if not (out/f'{k}.run.json').exists()]
        if label == 'policy':
            # Start with the short-leg regression and raise difficulty
            # incrementally, without changing the preassigned conditions.
            pending.sort(key=lambda k: ('s', 'f', 'h', 'hr', 'l').index(k[:-1]))
        if pending and not replay_only:
            run(out, actor, nominal, projects, pending, first_domain=domain)
        # Re-validate every episode on resume, including all failed attempts.
        validate(out, actor, nominal)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('nominal', type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--freeze', type=Path, metavar='WINNER')
    action.add_argument('--run', nargs='+', type=Path, metavar='PROJECT')
    action.add_argument('--replay', action='store_true')
    parser.add_argument('--arms', nargs='+', choices=tuple(ARMS), default=list(ARMS))
    parser.add_argument('--domain', type=int, default=91)
    args = parser.parse_args()
    if args.freeze:
        prepare(args.root, args.nominal, args.freeze)
    else:
        execute(args.root, args.nominal, args.arms, args.run, args.domain, replay_only=args.replay)
