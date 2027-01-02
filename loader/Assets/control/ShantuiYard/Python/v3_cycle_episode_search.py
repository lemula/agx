"""Exploratory parameter-space clipped policy gradient, with one draw per complete cycle.

The optimized distribution is over two coefficients of the existing goal
readout, never over an extra command. Each draw is folded into one four-output
network before startup. Not an additional sample of the main action-level PPO.
"""
import math
import numpy as np

from v3_dataset import check


OFFSET_SCALE = .60
RESPONSE_SCALE = .005
BAND = .2
RADIUS = .5
EPOCHS = 12
STEP = .25
BACKTRACK = 10
UTILITY_SCALE_KG = 100.


def coefficients(base, trained, mean_kg, draw):
    """A zero draw is bit-identical to the original goal parameters."""
    z = np.asarray(draw, dtype=float)
    w, b = np.asarray(trained['coefficients']), trained['intercept']
    check(z.shape == (2,) and w.shape == (192,) and np.isfinite(z).all() and np.isfinite(w).all()
          and np.isfinite([b,mean_kg]).all(), 'Invalid readout')
    a = OFFSET_SCALE*z[0]
    c = RESPONSE_SCALE*z[1]
    return dict(goal_weight=(base['goal_weight'].astype(float)-c*w).astype(np.float32),
                goal_bias=(base['goal_bias'].astype(float)+a+c*(mean_kg-b)).astype(np.float32))


def advantages(mass, charged_s, price):
    """Subtract the mean utility of the seven other perturbation pairs."""
    check(mass.shape == charged_s.shape == (8,2) and np.isfinite(mass).all() and
          np.isfinite(charged_s).all() and (mass >= 0.).all() and (charged_s > 0.).all() and
          (charged_s <= 155.).all() and np.array_equal(mass == 0., charged_s == 155.) and
          math.isfinite(price) and price > 0., 'Incorrect training ledger')
    value = mass-price*charged_s
    control = np.array([np.delete(value,j,axis=0).mean() for j in range(8)])
    return value, control, (value-control[:,None])/UTILITY_SCALE_KG


def objective(draws, adv, mean):
    """Marginal Gaussian likelihoods only. The two signs are not independent episodes."""
    check(draws.shape == (8,2,2) and adv.shape == (8,2) and mean.shape == (2,) and
          np.isfinite(draws).all() and np.isfinite(adv).all() and np.isfinite(mean).all() and
          np.array_equal(draws[:,0],-draws[:,1]), 'Use eight matched antithetic pairs')
    ratio = np.exp(draws@mean-.5*float(mean@mean))
    check(np.isfinite(ratio).all(), 'Invalid Gaussian ratio')
    raw = ratio*adv
    cap = np.clip(ratio, 1.-BAND, 1.+BAND)*adv
    live = (raw <= cap)
    gradient = (np.where(live, raw, 0.)[...,None]*(draws-mean)).mean(axis=(0,1))
    return float(np.minimum(raw, cap).mean()), gradient, int((~live).sum())


def optimize(draws, rewards):
    """One fixed batch. Backtrack a projected gradient step on the clipped surrogate."""
    mean = np.zeros(2)
    trace = []
    for epoch in range(EPOCHS+1):
        value, gradient, clipped = objective(draws, rewards, mean)
        trace.append(dict(epoch=epoch, mean=mean.tolist(), objective=value, gradient=gradient.tolist(),
                          active_clips=clipped, kl=float(.5*mean@mean)))
        if epoch == EPOCHS:
            break
        rate = STEP
        for _ in range(BACKTRACK+1):
            point = mean+rate*gradient
            point /= max(1.,np.linalg.norm(point)/RADIUS)
            if objective(draws, rewards, point)[0] > value:
                mean = point
                break
            rate *= .5
        else:
            rate = 0.
        trace[-1]['accepted_rate'] = rate
    check(np.linalg.norm(mean) <= RADIUS+1.e-12 and trace[0]['active_clips'] == 0 and
          all(a['objective'] <= b['objective'] for a,b in zip(trace,trace[1:])),
          'Nonmonotone optimization or excessive KL')
    return mean, trace


def update(directions, positive, negative, price):
    """Compute one post-study update. All failures cost zero credit and 155 seconds."""
    z = np.asarray(directions,dtype=float)
    check(z.shape == (8,2) and len(positive) == len(negative) == 8 and
          all(r['spec'] == s['spec'] and r['scope'] == s['scope'] == 'full' and
              r['spec']['medium'] in ('sand','rock') and r['spec']['sample'] is None and
              r['spec']['goal'] is None and not r['spec']['disable'] for r,s in zip(positive,negative)),
          'Bad pair or access to a held-out rollout')
    mass, time = [], []
    for rows in (positive,negative):
        check(all(type(r['passed']) is bool and
                  (not r['passed'] or (r['physical']['pass'] and r['exit_ok'] and r['kg'] > 0. and
                                       0. < r['seconds'] < 155.)) for r in rows), 'Invalid success')
        mass.append([r['kg'] if r['passed'] else 0. for r in rows])
        time.append([r['seconds'] if r['passed'] else 155. for r in rows])
    mass, time = np.array(mass).T, np.array(time).T
    utility, baseline, signal = advantages(mass,time,price)
    mean, trace = optimize(np.stack([z,-z],axis=1),signal)
    return dict(price_kg_s=price, kg=mass.tolist(), charged_s=time.tolist(), utility_kg=utility.tolist(),
                baseline_kg=baseline.tolist(), advantage=signal.tolist(), means=mean.tolist(),
                trajectory=trace, offset=OFFSET_SCALE*float(mean[0]), slope=RESPONSE_SCALE*float(mean[1]),
                qeff_tph=3.6*float(mass.sum())/float(time.sum()), passed=int((mass > 0.).sum()))
