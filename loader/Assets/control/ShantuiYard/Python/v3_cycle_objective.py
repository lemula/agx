"""One bucket is one statistical unit. No resetting the denominator at a fault."""
import math
import numpy as np

from v3_dataset import check

LIMIT = 15500  # frozen at ceil(1.5 * P95) seconds x 100
MASS = 1350.   # receiver reservation / numerical scaling, not rated capacity
STAGES = {'L2': 'cut', 'L3': 'tail', 'L4': 'full', 'L5': 'full'}
METHODS = ('adaptive', 'single', 'fixed', 'frozen', 'scalar')


def initial_price(timing):
    """Use the eight pre-assigned demonstration traces, no evaluation trace."""
    check(math.ceil(1.5*timing['duration_p95_s']) == timing['timeout_s'] == LIMIT//100,
          'Inconsistent time calibration')
    price = timing['scale_kg']/MASS/(timing['seconds']/(LIMIT*.01))
    check(math.isfinite(price) and price > 0., 'Invalid conversion')
    return price


def ledger(result):
    """Terminal mass and charged time at the true 20 Hz decision grid.

    The last transition may consist of only 1..4 accepted actuator frames.
    The time cost of a failure includes exactly its unused budget.
    """
    n = result['ticks']
    check(type(n) is int and 0 < n <= LIMIT and (n+4)//5 == result['decisions'], 'Trial duration')
    ok = result['passed']
    kg = result['kg']
    check(not ok or (n < LIMIT and result['scope'] != 'cut' and kg is not None and
          math.isfinite(kg) and kg > 0.), 'Unverified or late success')
    tick = np.arange(0, n, 5)
    # Tick 0 is the start of the first *executed* action.
    cost = np.diff(np.r_[tick, n]).astype(float)/LIMIT
    mass = np.zeros_like(cost)
    if ok:
        mass[-1] = kg/MASS
    else:
        cost[-1] += (LIMIT-n)/LIMIT
    check(abs(cost.sum()-(n/LIMIT if ok else 1.)) < 1.e-10 and
          abs(mass.sum()-(kg/MASS if ok else 0.)) < 1.e-10, 'Time or delivery counted twice')
    return np.stack([mass, cost], axis=-1)


def reward(result, x, stage, shaping):
    """Return unmodified accounting and training signals. Shaping is absent in L5."""
    check(STAGES[stage] == result['scope'] and 0. <= shaping <= 1. and
          (stage != 'L5' or shaping == 0.), 'Wrong curriculum or reward')
    base = ledger(result)
    if len(x) == len(base)+1:
        # A proposed z at an exact decision boundary can itself trigger a
        # protective rejection. Give it zero elapsed duration and the unused
        # time cost. Never credit a second interval or treat Hold as executed.
        check(result['physical']['final'] == 'Fault' and not result['course_pass'] and
              result['ticks'] % 5 == 0, 'Unexpected extra action')
        base[-1, 1] = 5./LIMIT
        base = np.vstack((base, [0., (LIMIT-result['ticks'])/LIMIT]))
        check(abs(base[:, 1].sum()-1.) < 1.e-10, 'Invalid rejection interval')
    check(x.shape == (len(base), 160) and np.isfinite(x).all(), 'Missing sensor grid')
    r = base.copy()
    phys = result['physical']
    if stage == 'L2':
        # Cut courses stop at the stable scale, without a receiver receipt.
        # A course pass buys a training credit, never a delivered kilogram.
        ok = result['course_pass']
        if ok:
            kg = phys['minimum_bucket_kg']
            check(phys['cut_pass'] and np.isfinite(kg) and kg > 0., 'Missing carried mass')
            r[-1, 0] = kg/MASS
            r[-1, 1] -= (LIMIT-result['ticks'])/LIMIT
    if shaping:
        touch = x[:, 120]
        over = np.maximum(0., (x[:, 87]+x[:, 88])*105./110. - 1.35)
        slip = np.maximum(0., x[:, 95]*x[:, 96]-.25)
        stall = (1.5*np.abs(x[:, 76]) < .06) & (1.25*x[:, 97] < .95)
        align = np.abs(x[:, 64])*.4 + np.abs(x[:, 65])
        # Dimensionless temporary costs. No teacher action, replay buffer,
        # or cross-episode returns. Late courses also shape loaded tracking.
        cost = touch*(.001*stall+.002*over+.003*slip+.002*align)
        cost += x[:, 75]*x[:, 119]*.0007*align
        r[:result['decisions'], 0] -= shaping*cost[:result['decisions']]
        r[-1, 0] -= shaping*.45*result['drive']['combined_outside']/result['ticks']
        if stage != 'L2':
            r[-1, 0] += shaping*(.04*bool(phys['cut_pass'])+.04*bool(phys['tipped']))
    check(np.isfinite(r).all() and (stage != 'L5' or np.array_equal(base, r)), 'Invalid terminal ledger')
    return base, r


def advantages(rewards, value, price, lam=.995):
    """Undiscounted GAE, true terminal at the end, Monte Carlo critic labels."""
    check(rewards.ndim == 2 and rewards.shape[1] == 2 and value.ndim == 2 and
          value.shape[1] in (1, 2) and len(value) == len(rewards) > 0 and
          np.isfinite(value).all() and np.isfinite(rewards).all() and
          math.isfinite(price) and 0 <= lam <= 1., 'Invalid value sequence')
    scalar = np.array([1., -price])
    r = rewards if value.shape[1] == 2 else (rewards @ scalar)[:, None]
    residual = r-value
    residual[:-1] += value[1:]
    for j in range(len(residual)-2, -1, -1):
        residual[j] += lam*residual[j+1]
    adv = residual@scalar if value.shape[1] == 2 else residual[:, 0]
    returns = np.cumsum(r[::-1], axis=0)[::-1].copy()
    return adv, returns


def next_price(price, stage, method, batch_total):
    check(method in METHODS and stage in STAGES and batch_total[1] > 0., 'Missing episode totals')
    if method == 'fixed' or stage in ('L2', 'L3'):
        return price
    return float(.8*price + .2*batch_total[0]/batch_total[1])
