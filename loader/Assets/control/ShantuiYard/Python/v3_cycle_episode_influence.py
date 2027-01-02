"""Offline sensitivity of a complete-cycle update to omitting one signed pair.

No controller, selection or simulation side effects. This module also runs in
the small evidence bundle with just NumPy. Pair indices start at zero and
match the two archived e<seed><index>P and e<seed><index>N trials.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf8'))


def refit(direction, utility):
    """Recalculate baselines, likelihood ratios and projected line search from zero."""
    n = len(direction)
    check(utility.shape == direction.shape == (n, 2) and n in (7, 8) and
          np.isfinite(utility).all() and np.isfinite(direction).all(), 'Incomplete signed pairs')
    # Each sign is scored with the same baseline. Use only the n-1 other pairs.
    base = np.asarray([np.delete(utility, j, axis=0).mean() for j in range(n)])
    adv = ((utility - base[:, None])/100.).ravel()
    samples = np.stack((direction, -direction), axis=1).reshape(-1, 2)

    def score(point):
        ratio = np.exp(samples @ point - .5*float(point @ point))
        raw = ratio*adv
        ceiling = np.clip(ratio, .8, 1.2)*adv
        active = np.where(raw <= ceiling, raw, 0.)
        gradient = np.mean(active[:, None]*(samples - point), axis=0)
        return float(np.minimum(raw, ceiling).mean()), gradient

    mean = np.zeros(2)
    for _ in range(12):
        old, gradient = score(mean)
        for j in range(11):
            proposal = mean + (.25/2**j)*gradient
            proposal /= max(1., 2.*float(np.linalg.norm(proposal)))
            if score(proposal)[0] > old:
                mean = proposal
                break
        else:
            break
    check(np.isfinite(mean).all() and np.linalg.norm(mean) <= .5 + 1.e-12, 'Invalid updated mean')
    return mean


def angle(a, b):
    denominator = float(np.linalg.norm(a)*np.linalg.norm(b))
    if denominator <= 1.e-14:
        return None
    return math.degrees(math.acos(float(np.clip(a @ b/denominator, -1., 1.))))


def analyze(directions, update):
    """Separate mass and time contributions to the gradient at the behavior mean."""
    x = np.asarray(directions, dtype=float)
    kg = np.asarray(update['kg'], dtype=float)
    t = np.asarray(update['charged_s'], dtype=float)
    price = float(update['price_kg_s'])
    check(x.shape == kg.shape == t.shape == (8, 2) and np.isfinite([x, kg, t]).all()
          and (kg >= 0.).all() and (t > 0.).all() and (t <= 155.).all()
          and np.array_equal(kg == 0., t == 155.) and np.isfinite(price) and price > 0.,
          'Invalid signed training ledger')
    utility = kg - price*t
    mean = refit(x, utility)
    # At zero there is no clipping. The paired control variate cancels.
    mass = x*((kg[:, 0]-kg[:, 1])/1600.)[:, None]
    time = x*((t[:, 1]-t[:, 0])*price/1600.)[:, None]
    terms = mass + time
    check(np.allclose(terms.sum(0), update['trajectory'][0]['gradient'], rtol=1.e-10, atol=1.e-11)
          and np.allclose(mean, update['means'], rtol=1.e-10, atol=1.e-9),
          'Baseline does not reproduce the original update')
    sizes = np.linalg.norm(terms, axis=1)
    total = float(sizes.sum())
    rows = []
    for j in range(8):
        remaining = np.arange(8) != j
        new = refit(x[remaining], utility[remaining])
        rows.append(dict(pair=j, passes=int((kg[j] > 0.).sum()), mass=mass[j].tolist(),
                         time=time[j].tolist(), contribution=terms[j].tolist(),
                         fraction=float(sizes[j]/total) if total > 1.e-14 else None,
                         without=new.tolist(), displacement=float(np.linalg.norm(new-mean)),
                         angle_deg=angle(mean, new),
                         flips=[bool(a*b < 0. and min(abs(a), abs(b)) > 1.e-10)
                                for a, b in zip(mean, new)]))
    available = [r['angle_deg'] for r in rows if r['angle_deg'] is not None]
    return dict(mean=mean.tolist(), first_gradient=terms.sum(0).tolist(),
                largest_fraction=max(r['fraction'] for r in rows) if total > 1.e-14 else None,
                only_one_pass=sum(r['passes'] == 1 for r in rows),
                worst_angle_deg=max(available) if available else None, defined_angles=len(available),
                max_displacement=max(r['displacement'] for r in rows),
                sign_flips=[sum(r['flips'][k] for r in rows) for k in range(2)], rows=rows)


def calculate(root):
    plan, learned, proof = (load(root/f) for f in ('plan.json', 'update.json', 'replication.json'))
    check(digest(root/'plan.json') == learned['plan'] and
          proof == dict(update=digest(root/'update.json'), exact=True) and
          plan['epochs'] == 12 and plan['kl_max'] == .125 and plan['clip'] == .2 and
          plan['step'] == .25 and plan['backtrack'] == 10 and plan['utility_scale'] == 100. and
          plan['seeds'] == ['417', '521', '643'], 'Unexpected optimization or evidence')
    results = {}
    for s in plan['seeds']:
        u = learned['updates'][s]
        check(plan['price_kg_s'][s] == u['price_kg_s'], 'Changed time price')
        for j, assignment in enumerate(plan['known'][s]):
            for k, sign in enumerate(('P', 'N')):
                name = f'e{s}{j}'+sign
                file = root/'pilot'/name/'evaluation.json'
                check(digest(file) == learned['evidence'][name]['results'], 'Changed pilot result')
                r = load(file)[name]
                check(r['actor'] == plan['draws'][name] and r['spec'] == assignment['task'] and
                      r['spec']['medium'] in ('sand', 'rock') and type(r['passed']) is bool and
                      (u['kg'][j][k], u['charged_s'][j][k]) ==
                      ((r['kg'], r['seconds']) if r['passed'] else (0., 155.)), 'Mismatch in pair '+name)
        results[s] = analyze([r['direction'] for r in plan['known'][s]], u)
    return dict(plan=learned['plan'], update=proof['update'], source=digest(Path(__file__)),
                convention='Offline only. Index starts at 0. No refit is deployed. '
                           'Fraction uses the sum of individual gradient norms at zero.',
                seeds=results)


def compare(a, b):
    if isinstance(a, dict):
        check(isinstance(b, dict) and a.keys() == b.keys(), 'Different object keys')
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        check(isinstance(b, list) and len(a) == len(b), 'Different array lengths')
        for x, y in zip(a, b):
            compare(x, y)
    elif isinstance(a, float):
        check(type(b) is float and math.isclose(a, b, abs_tol=1.e-7, rel_tol=1.e-9),
              'Changed numeric diagnostic')
    else:
        check(type(a) is type(b) and a == b, 'Changed diagnostic')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--record', action='store_true', help='Create influence.json exactly once')
    args = ap.parse_args()
    evidence = calculate(args.root)
    out = args.root/'influence.json'
    if args.record:
        with out.open('x', encoding='utf8') as f:
            json.dump(evidence, f, ensure_ascii=False, allow_nan=False, indent=2)
            f.write('\n')
    compare(evidence, load(out))
    for seed, item in evidence['seeds'].items():
        print(seed, 'gradient share, angle (deg), coordinate flips:',
              item['largest_fraction'], item['worst_angle_deg'], item['sign_flips'])
