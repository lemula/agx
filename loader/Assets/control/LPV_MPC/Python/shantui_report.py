"""Verify the physical cylinder and motion traces of the Shantui experiment."""
import sys
import json
import numpy as np
from pathlib import Path
from official_report import ROOT, MODES, check, draw


def validate(d, route):
    result = check(d, route, require_pass=False)
    result['tracking_pass'] = bool(max(result['station_errors_m']) < .25 and result['mean_m'] < .2)
    assert d['peak_angle_rad'].max() < np.deg2rad(25)
    assert d['peak_split_m'].max() < .005
    assert np.max(abs(d['left_m']-d['right_m'])) <= d['peak_split_m'].max()+1e-6
    assert d['left_m'].max() > .48 and d['left_m'][-1] < .12
    assert d['tilt_m'].min() < -.045 and d['tilt_m'][-1] > .06
    assert d['steer_m'].max() > .06 and d['steer_m'].min() < -.06
    result['max_lift_mismatch_mm'] = d['peak_split_m'].max()*1000
    result['max_articulation_100hz_rad'] = d['peak_angle_rad'].max()
    for key, low, high, torque, lead in (
            ('steer',-.094,.095,250,.01), ('left',-.05,.52,400,.02),
            ('right',-.05,.52,400,.02), ('tilt',-.15,.115,420,.02)):
        x = d[key+'_m']
        f = np.abs(d[key+'_N'])
        assert x.min() >= low and x.max() <= high
        assert f.max() <= 2*np.pi*.88*torque/lead+1
        result[key] = dict(min_m=x.min(), max_m=x.max(), max_abs_kN_5hz=f.max()/1000)
    return result


def plot_cylinders(d, folder):
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(12,7), layout='constrained')
    fig.suptitle('山推电缸装载机   /   LPV-MPC 执行器响应', fontsize=18, fontweight='bold')
    for ax, (key, title) in zip(axes.flat, [('steer','铰接转向'), ('left','左动臂'),
                                            ('right','右动臂'), ('tilt','翻斗连杆')]):
        ax.plot(d['time'],1000*d[key+'_m'],color='#087c82',lw=2)
        ax.set(title=title,xlim=(0,40),xlabel='仿真时间 (s)')
        ax.set_ylabel('相对行程 (mm)',color='#087c82')
        ax.grid(True,color='#dee5eb',linewidth=.6)
        force=ax.twinx()
        force.plot(d['time'],d[key+'_N']/1000,color='#c27230',lw=1,alpha=.85)
        force.set_ylabel('推力 (kN)',color='#c27230')
    fig.savefig(folder/'shantui_cylinders.png',dpi=145)


if __name__ == '__main__':
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'Reports'
    route = json.loads((ROOT/'Routes'/'shantui.json').read_text())
    rows = {mode:np.genfromtxt(folder/f'shantui_{mode}.csv',delimiter=',',names=True) for mode in MODES}
    results = {mode:validate(d,route) for mode,d in rows.items()}
    (folder/'shantui.json').write_text(json.dumps(results,indent=2)+'\n')
    for name, r in results.items():
        print(name, 'PASS' if r['tracking_pass'] else 'FAIL', r['mean_m'],r['station_errors_m'],r['mean_ms'],r['in_bed'])
    draw(rows,results,folder,'山推电缸装载机','shantui.png')
    plot_cylinders(rows['LPV'],folder)
    assert results['LPV']['tracking_pass'], 'Shantui LPV tracking outside acceptance limits'
