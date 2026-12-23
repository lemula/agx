"""Validate the saved DL300 trial CSVs against the route, then draw the comparison."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODES = {'LPV': '#087c82', 'LTI': '#d47627', 'NL': '#6351b0'}


def check(data, route, require_pass=True):
    assert len(data) == 201
    assert all(np.all(np.isfinite(data[key])) for key in data.dtype.names)
    assert np.allclose(data['time'], .2*np.arange(201))
    assert abs(data[0]['y']-.5) < .01
    assert abs(data[0]['x']-6.4) < .02
    assert max(abs(data['gamma'])) < np.deg2rad(25)
    assert max(abs(data['v_cmd'])) <= 2.001 and max(abs(data['rate_cmd'])) <= .301
    assert data['contacts'].max() == 0
    assert data[0]['in_bed'] == 0 and np.all(data[-26:]['in_bed'] == 8)
    assert np.all(data['solve_ms'] < 200)
    for i, row in enumerate(data):
        seg = min(i//50,3)
        assert row['segment'] == seg and row['k'] == i-50*seg
        assert row['v_cmd']*(1 if seg%2 else -1) >= -1e-6
        ref = np.array(route['segments'][seg]['x'])
        assert np.allclose(ref[i-50*seg], [row[key+'_ref'] for key in ('x','y','yaw','gamma')], atol=1e-6)
        error = np.linalg.norm(ref[:,:2]-[row['x'],row['y']],axis=1).min()
        assert abs(error-row['distance']) < 1e-5
    dist = data['distance'][1:]
    latency = data['solve_ms'][:-1]
    stops = np.hypot(data['x']-data['x_ref'],data['y']-data['y_ref'])[[50,100,150,200]]
    if require_pass:
        assert max(stops)<.25 and dist.mean()<.2
    return dict(mean_m=dist.mean(), rms_m=np.sqrt(np.mean(dist**2)), max_m=dist.max(),
                station_errors_m=stops.tolist(), mean_ms=latency.mean(), max_ms=latency.max(),
                peak_articulation_rad=abs(data['gamma']).max(), contacts=int(data[-1]['contacts']),
                in_bed=int(data[-1]['in_bed']))


def draw(rows, result, folder, vehicle='AGX  DL300', filename='official.png'):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    plt.rcParams.update({'font.family':'Noto Sans CJK JP', 'font.size':11,
                         'axes.spines.top':False, 'axes.spines.right':False,
                         'axes.edgecolor':'#a5b3bd', 'text.color':'#183245'})
    fig, axes = plt.subplots(2,2,figsize=(12,7.6), layout='constrained')
    fig.suptitle(vehicle + '   /   带载往返跟踪试验', fontsize=18, fontweight='bold')
    for i, ax in enumerate(axes[0]):
        sl = slice(100*i,100*i+101)
        d = rows['LPV'][sl]
        ax.plot(d['x_ref'],d['y_ref'],color='#172c3c',lw=3,ls='--',label='参考')
        for mode in ('LTI','NL','LPV'):
            d=rows[mode][sl]
            ax.plot(d['x'],d['y'],color=MODES[mode],lw=1.5,label=mode)
        ax.set(title=['去程   /   料堆至卡车','返程   /   卡车至料堆'][i], xlabel='后轴 X (m)', ylabel='后轴 Z (m)')
        ax.set_aspect('equal',adjustable='datalim')
        ax.legend(loc='upper right',frameon=False,fontsize=9)
    e, v = axes[1]
    for mode in ('LTI','NL','LPV'):
        d = rows[mode]
        e.plot(d['time'], d['distance'],lw=1.5,color=MODES[mode],label=f"{mode}    {result[mode]['mean_m']:.3f} m")
    d = rows['LPV']
    v.plot(d['time'],d['v_cmd'],label='指令',color='#c27230',ls='--',lw=1.8)
    v.plot(d['time'],d['v'],label='实测',color=MODES['LPV'],lw=1.5)
    e.set(title='最近参考点距离与全程均值',ylabel='距离 (m)')
    v.set(title='LPV-MPC   /   后轴纵向速度',ylabel='速度 (m/s)')
    for ax in axes.flat:
        ax.grid(True,color='#dee5eb',linewidth=.6)
    for ax in axes[1]:
        ax.set(xlabel='仿真时间 (s)',xlim=(0,40))
        ax.legend(frameon=False,fontsize=9)
    fig.savefig(folder/filename,dpi=155)


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'Reports'
    route = json.loads((ROOT/'Routes'/'official.json').read_text())
    rows = {mode: np.genfromtxt(folder/f'official_{mode}.csv',delimiter=',',names=True) for mode in MODES}
    result = {mode:check(data,route) for mode,data in rows.items()}
    summary = json.dumps(result, indent=2)
    (folder/'official.json').write_text(summary+'\n')
    print(summary)
    draw(rows,result,folder)
