"""Offline forecasts for the closed-loop travel curriculum.

Evaluate each critic on its own held-out travel states and, separately, on
the same recorded starting-policy trajectories. These are travel credits
and budget shares, not a value function for end-to-end production.
"""
import argparse
from pathlib import Path

import numpy as np
import torch

from v3_collect import write
from v3_rl import signals, value_model
from v3_trace import check
from v3_travel_data import load
from v3_travel_guard import endpoints, get
from v3_travel_report import csv_rows, read
from v3_travel_run import digest
from v3_travel_value import ENDPOINTS, OBJECTIVES, tests


def estimate(prediction, reward, price):
    """Apply the last single-head time price to all two-component forecasts."""
    check(reward.ndim == 2 and reward.shape[1] == 2 and
          prediction.shape in ((len(reward), 1), (len(reward), 2)), 'Invalid value sequences')
    target = np.cumsum(reward[::-1], axis=0, dtype=np.float64)[::-1]
    weight = np.array([1., -price])
    actual = target@weight
    forecast = prediction@weight if prediction.shape[1] == 2 else prediction[:, 0]
    return target, actual, forecast


def critics(root, label):
    location = root/ENDPOINTS[label] if label in OBJECTIVES else root/'guard/ppo04'
    update = get(location/'update.json')
    saved = torch.load(location/'trainer.pt', map_location='cpu', weights_only=True)
    check(saved['actor'] == update['model_sha256'] == digest(location/'actor.npz')
          and saved.get('objective', 'adaptive') == label, 'Wrong value checkpoint')
    model = value_model(label)
    model.load_state_dict(saved['critic'])
    return model.eval(), update['rho']


@torch.no_grad()
def predict(model, e, price):
    seq, metrics = signals(e, strict=True, electric=True)
    obs, time = [torch.as_tensor(seq[k]).unsqueeze(0) for k in ('observation', 'budget')]
    # Rebuild the prefix even where the teacher owned the vehicle. No
    # command, future reward or price enters the critic recurrent state.
    active = seq['active']
    pred = model(obs, time)[0].numpy()[active]
    goals, actual, forecast = estimate(pred, seq['reward'][active], price)
    check(abs(goals[0, 0]-metrics['x']) < 2.e-5 and
          abs(goals[0, 1]-metrics['y']) < 2.e-5, 'Value target includes extra budget')
    ticks = np.flatnonzero(active)*5
    x = seq['observation'][active]
    phases = np.full(len(ticks), 'empty', dtype='U12')
    if e.loaded:
        phases[:] = np.where(x[:, 69] < 0., 'withdraw',
                             np.where(30.*x[:, 68] >= 5., 'carry', 'prelift'))
    err = forecast-actual
    rows = [dict(tick=int(t), phase=phases[i], target=float(actual[i]), predicted=float(forecast[i]),
                 future_x=float(goals[i, 0]), future_y=float(goals[i, 1]),
                 predicted_x=float(pred[i, 0]) if pred.shape[1] == 2 else None,
                 predicted_y=float(pred[i, 1]) if pred.shape[1] == 2 else None)
            for i, t in enumerate(ticks)]
    trials = []
    for stage in ('all', *np.unique(phases)):
        mask = phases == stage if stage != 'all' else np.ones(len(err), dtype=bool)
        component = ((pred[mask]-goals[mask])**2).mean(0) if pred.shape[1] == 2 else (None, None)
        trials.append(dict(phase=stage, n=int(mask.sum()), bias=float(err[mask].mean()),
                           mse=float((err[mask]**2).mean()), first_error=float(err[mask][0]),
                           mse_x=component[0], mse_y=component[1]))
    return rows, trials


def aggregate(rows):
    """Each trial contributes one mean square to the stage statistic."""
    out = {}
    for name in sorted({k['phase'] for k in rows}):
        part = [k for k in rows if k['phase'] == name]
        mean = lambda key: float(np.mean([k[key] for k in part]))
        bias = mean('bias')
        out[name] = dict(n=len(part), decisions=sum(k['n'] for k in part), mean_error=bias,
                         rmse=float(np.sqrt(mean('mse'))),
                         centered_rmse=float(np.sqrt(max(0., mean('mse')-bias*bias))),
                         start_mae=float(np.mean([abs(k['first_error']) for k in part])))
        for col in ('x', 'y'):
            if part[0]['mse_'+col] is not None:
                out[name]['rmse_'+col] = float(np.sqrt(mean('mse_'+col)))
    return out


def report(root, nominal, target):
    torch.set_num_threads(1)
    endpoints(root, nominal)
    models = {k:critics(root, k) for k in (*OBJECTIVES, 'guard')}
    price = models['single'][1]
    summary, trials, points = {}, [], []
    for source in ('start', *models):
        base = root/'guard/test' if source == 'guard' else root/'value/test'/source
        actor = root/('guard/matched' if source == 'guard' else ENDPOINTS[source])/'actor.npz'
        for group in ('route', 'noise'):
            paths = base/group
            role, cases = tests()[group]
            protocol, results = read(paths, cases, role)
            check(protocol['actor_sha256'] == digest(actor), 'Changed actor')
            for name, row in results.items():
                e = load(paths, name, actor, nominal)
                for label in models if source == 'start' else [source]:
                    model, _ = models[label]
                    record, scores = predict(model, e, price)
                    info = dict(source=source, critic=label, group=group, trial=name, passed=row['passed'])
                    points.extend(dict(**info, **r) for r in record)
                    trials.extend(dict(**info, **r) for r in scores)
    for label in models:
        blocks = {}
        for source in ('start', label):
            for group in ('route', 'noise'):
                part = [r for r in trials if r['critic'] == label and r['source'] == source
                        and r['group'] == group]
                blocks[source+'-'+group] = aggregate(part)
        summary[label] = dict(fitted_price=models[label][1], matched=blocks)
    target.mkdir(exist_ok=False)
    write(target/'summary.json', dict(common_price=price, comparison=summary))
    csv_rows(target/'trials.csv', trials)
    csv_rows(target/'predictions.csv', points)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'nominal', 'target'):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    report(a.root, a.nominal, a.target)
