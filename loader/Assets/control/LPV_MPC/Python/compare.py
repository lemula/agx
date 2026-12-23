"""Paper-scale planar experiment, same initial condition and plant for all modes."""
import csv
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from model import advance, linearize, output, output_jacobian, DT
from tracking import read_route, LinearMPC, NonlinearMPC

ROOT = Path(__file__).resolve().parents[1]


def verify(car, segments):
    h = 1e-6
    for states, actions, front in segments:
        for x, u, following in zip(states, actions, states[1:]):
            assert np.max(abs(advance(x,u,car)-following)) < 1e-7
            a,b = linearize(x,u,car)
            def derivative(f, point):
                return np.column_stack([(np.array(f(point+d))-np.array(f(point-d)))/(2*h)
                                        for d in np.eye(len(point))*h])
            for analytic, numerical in (
                (a, derivative(lambda v: advance(v,u,car),x)),
                (b, derivative(lambda v: advance(x,v,car),u)),
                (output_jacobian(x,front,car), derivative(lambda v: output(v,front,car),x))):
                assert np.max(abs(analytic-numerical)) < 1e-7
    for first, second in zip(segments,segments[1:]):
        assert np.linalg.norm(first[0][-1]-second[0][0]) < 1e-6


def experiment(controller, car, segments, name, writer):
    actual = segments[0][0][0].copy()
    actual[1] += .5
    times, errors, stations = [], [], []
    controller.solve(actual,segments[0],0)  # exclude solver startup
    for index, segment in enumerate(segments):
        x, u, front = segment
        for k in range(len(u)):
            start = perf_counter()
            command = controller.solve(actual,segment,k)
            times.append(1000*(perf_counter()-start))
            assert np.isfinite(command).all()
            # Continuous no-slip plant approximated at 100 Hz, zero-order held input.
            for _ in range(20):
                actual = advance(actual,command,car,DT/20)
            assert abs(actual[3]) <= car.gamma+1e-4
            error = np.linalg.norm(x[:,:2]-actual[:2],axis=1).min()
            errors.append(error)
            writer.writerow([name,index+1,(len(times)*DT),*x[k+1],*actual,*command,error])
        stations.append(dict(position_m=float(np.linalg.norm(actual[:2]-x[-1,:2])),
                             yaw_rad=float(actual[2]-x[-1,2]), gamma_rad=float(actual[3]-x[-1,3])))
    return dict(nearest_point_mae_m=float(np.mean(errors)), mean_ms=float(np.mean(times)),
                p95_ms=float(np.percentile(times,95)), max_ms=float(max(times)), endpoints=stations)


if __name__ == '__main__':
    for scene in ('paper','recovered','yard'):
        verify(*read_route(scene))
    car, segments = read_route('paper')
    results = {}
    with (ROOT/'Reports/planar.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow('controller segment time xr yr theta_ref gamma_ref x y theta gamma v rate distance'.split())
        for name, ctrl in [('LPV',LinearMPC(car)),('LTI',LinearMPC(car,True)),('NL',NonlinearMPC(car))]:
            results[name] = experiment(ctrl,car,segments,name,writer)
            print(name,results[name],flush=True)
    (ROOT/'Reports/planar.json').write_text(json.dumps(results,indent=2)+'\n')
