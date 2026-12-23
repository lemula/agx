"""Validate measured AGX trajectories and mass transfer independently of Unity's result flag."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from tracking import read_route


def check(folder, scene):
    car, segments = read_route(scene)
    report = json.loads((folder/f'{scene}.json').read_text())
    with (folder/f'{scene}.csv').open() as file:
        rows = list(csv.DictReader(file))
    if not (report['success'] and report['segments']==4 and not report['contacts']):
        raise ValueError(report)
    all_errors = []
    for index, (path, commands, front) in enumerate(segments):
        data = [r for r in rows if r['phase']=='Track' and int(r['segment'])==index]
        def values(*names):
            return np.array([[float(r[key]) for key in names] for r in data])
        states = values('x','y','yaw','gamma')
        inputs = values('v_cmd','rate_cmd')
        if not np.isfinite(states).all() or not np.isfinite(inputs).all():
            raise ValueError('Nonfinite telemetry')
        np.testing.assert_allclose(np.diff(values('time')[:,0]), .2, atol=.001)
        np.testing.assert_allclose(values('x_ref','y_ref','yaw_ref','gamma_ref')[:len(path)],path,atol=1e-5)
        assert len(data) >= len(commands)+1
        assert max(abs(inputs[:,1])) <= car.rate+.001
        assert min(inputs[:,0]) >= (-.001 if front else -car.reverse-.001)
        assert max(inputs[:,0]) <= (car.forward+.001 if front else .001)
        error = np.linalg.norm(states[:,None,:2]-path[None,:,:2],axis=2).min(axis=1)
        np.testing.assert_allclose(error,values('distance')[:,0],atol=1e-5)
        all_errors.extend(error)
        end = states[-1]-path[-1]
        assert np.linalg.norm(end[:2]) <= (.05 if front else .10)
        assert np.max(abs(end[2:])) <= np.deg2rad(4)
        print(scene,index+1,'samples',len(data),'endpoint (m)',round(np.linalg.norm(end[:2]),4))
    np.testing.assert_allclose(np.mean(all_errors),report['mae'],atol=1e-5)
    assert report['p95Ms'] < 200 and report['commands'] == len(all_errors)
    if scene == 'yard':
        assert {'Cut','Curl','Dock','Dump','Lower'} <= {r['phase'] for r in rows}
        load = float(next(r for r in rows if r['phase']=='Dump')['bucket_kg'])
        deposited = float(rows[-1]['bin_kg'])-float(rows[0]['bin_kg'])
        assert load >= 7.2 and deposited >= load*.90 and float(rows[-1]['bucket_kg']) <= .05*load
        assert abs(report['depositedKg']-deposited) < .001
    print(scene,'PASS', 'MAE',np.mean(all_errors),'peak', max(all_errors),'p95 ms',report['p95Ms'])


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'Reports'
    for scene in sys.argv[2:] or ('recovered','yard'):
        check(folder,scene)
