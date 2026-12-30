"""Export or check a small offline copy of the frozen travel actor.

The simulation exporter reads the audited trial logs. The reader needs only
NumPy. No ROS publisher, simulator driver or equipment interface is created.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

import numpy as np

README = """# 山推 V3 单策略行驶模型和动作样例

解压后在本目录运行 `python3 -B replay.py`，只需要 Python 3.10 以上和 NumPy。
参考环境为 Linux x86_64、Python 3.12、NumPy 1.26。程序不会启动仿真或发送控制命令。
只运行来自可信来源的脚本。包内校验和用于发现文件变化。

1. `actor.npz` 与 `nominal.json` 配套使用。输入字段和缩放见 `schema.json`。
2. `examples/` 保存主验收各次已经编码的 160 维观测、参考输出和真实执行回执。每次仿真只重置一次 GRU。
3. 从起点读入全部前缀观测。第 start 拍起，四路策略每 50 ms 提议一次，执行接口每 10 ms 读取上次真实回执。
4. 四路为车速、铰接角速度、举升增量和翻斗增量。归一化输出乘以 2 m/s、0.30 rad/s、0.0042 m、0.00575 m。只有行程增量累加。
5. 逐拍比较动作、互锁与接受指令。输出的最大绝对差是四通道指令的数值差上界，各自使用原单位。

小包只核对已编码观测上的推理与插值。没有重建原始传感、路径规划、保护链、铲斗颗粒或车体运动。
如需复核整个物理试次与训练更新，请使用发布包和证据包。此处权重只用于仿真研究。
"""


def require(value, reason):
    if not value:
        raise ValueError(reason)


def fingerprint(file):
    return sha256(file.read_bytes()).hexdigest()


def save_example(file, episode):
    s = episode.shadow
    ticks = episode.ticks
    start, stop = int(ticks[0]), int(ticks[-1])+1
    require(episode.spec['mode'] == 'policy' and episode.spec['sample'] is None and start > 0 and
            start % 5 == 0 and np.array_equal(ticks, np.arange(start, stop)), 'Unexpected window')
    # Retain every 20 Hz observation from the beginning of the bucket for
    # GRU warm-up. The accepted control history starts at the last receipt.
    n = (stop+4)//5
    rows = episode.rows[start:stop]
    np.savez_compressed(file, observation=s['observation'][:n], expected=s['action'][:n],
                        receipt=episode.sent[start-1:stop], start=np.int64(start),
                        cap=[r['path_pre']['speed_limit'] for r in rows],
                        gear=[1 if r['path_pre']['forward'] else -1 for r in rows],
                        strokes=[[r['obs']['lift'], r['obs']['curl']] for r in rows],
                        lock=[r['travel']['lock'] for r in rows])


def export(root, dest):
    from v3_travel_check import bundle
    from v3_travel_data import load
    from v3_travel_run import YARD, ROS, source
    from v3_travel_suite import verify, ARMS
    from v3_travel_report import read
    from shantui_yard.v3_observation import schema

    verify(root)
    model, nominal = bundle(root)
    base = root/'validation/policy'
    _, role, design = ARMS['policy']
    p, results = read(base, design, role)
    require(p['code'] == source(YARD) and p['actor_sha256'] == fingerprint(model)
            and p['nominal_sha256'] == fingerprint(nominal), 'Inconsistent policy')
    dest.mkdir(parents=True, exist_ok=False)
    (dest/'shantui_yard').mkdir()
    (dest/'examples').mkdir()
    for name in ('__init__', 'v3_bc_actor', 'v3_rl_actor', 'v3_observation',
                 'v3_dynamics', 'v3_geometry', 'v3_short', 'v3_travel'):
        file = YARD/ROS/(name+'.py')
        shutil.copyfile(file, dest/'shantui_yard'/file.name)
    for f in (model, nominal):
        shutil.copyfile(f, dest/f.name)
    shutil.copyfile(__file__, dest/'replay.py')
    (dest/'README.md').write_text(README, encoding='utf-8')
    (dest/'schema.json').write_text(json.dumps(schema(), indent=2)+'\n')
    specs = {}
    for name, r in results.items():
        e = load(base, name, model, nominal)
        require(e.finished and r['passed'] and len(e.ticks) == r['steps'], 'Changed trial '+name)
        save_example(dest/'examples'/(name+'.npz'), e)
        specs[name] = dict(course=r['spec']['course'], steps=r['steps'], decisions=r['active_decisions'],
                           locks=r['corrections']['intent_lock'])
    (dest/'trials.json').write_text(json.dumps(specs, indent=2)+'\n')
    hashes = {p.relative_to(dest).as_posix(): fingerprint(p) for p in sorted(dest.rglob('*')) if p.is_file()}
    (dest/'checksums.json').write_text(json.dumps(hashes, indent=2)+'\n')


def replay(path, policy, ramp, spec):
    with np.load(path, allow_pickle=False) as z:
        x, actions = z['observation'], z['expected']
        t0, prev = int(z['start']), z['receipt']
        caps, gears, strokes, locks = (z[k] for k in ('cap', 'gear', 'strokes', 'lock'))
    n = len(prev)-1
    require(n == spec['steps'] and n > 0 and t0 > 0 and t0 % 5 == 0 and prev.shape == (n+1, 4)
            and x.shape == ((t0+n+4)//5, 160) and actions.shape == (len(x), 4)
            and caps.shape == gears.shape == locks.shape == (n,) and strokes.shape == (n, 2),
            'Invalid rollout shape')
    policy.reset()
    raw = np.stack([policy.step(frame) for frame in x])
    require(np.allclose(raw, actions, rtol=0., atol=2.e-6), 'Proposal mismatch')
    decisions = changed = 0
    error = 0.
    for j in range(n):
        tick = t0+j
        proposal = None
        if tick % 5 == 0:
            proposal = raw[tick//5]
            decisions += 1
        command, trace = ramp.step(tick, prev[j], proposal, int(gears[j]), caps[j], strokes[j])
        actual = float(abs(command-prev[j+1]).max())
        require(actual <= 2.e-6 and bool(trace['lock']) == locks[j], f'Receipt mismatch {path.name} {tick}')
        error = max(error, actual)
        changed += int(locks[j])
    require(decisions == spec['decisions'] and changed == spec['locks'], 'Control count mismatch')
    return decisions, n, changed, error


def check(root):
    for k, expected in json.loads((root/'checksums.json').read_text()).items():
        p = (root/k).resolve()
        require(p.is_relative_to(root) and fingerprint(p) == expected, 'File changed: '+k)
    sys.path.insert(0, str(root))
    from shantui_yard.v3_rl_actor import TravelActor
    from shantui_yard.v3_travel import TravelRamp
    from shantui_yard.v3_observation import schema

    require(json.loads(json.dumps(schema())) == json.loads((root/'schema.json').read_text()), 'Wrong schema')
    actor = TravelActor(root/'actor.npz', fingerprint(root/'nominal.json'))
    records = json.loads((root/'trials.json').read_text())
    results = []
    for name, spec in records.items():
        require(name.isalnum(), 'Invalid case identifier')
        result = replay(root/'examples'/(name+'.npz'), actor, TravelRamp('policy'), spec)
        print(name, '决策 %d，物理步 %d，互锁 %d，最大绝对差 %.3g' % result)
        results.append(result)
    totals = np.sum(np.asarray(results)[:, :3], axis=0).astype(int)
    print('已复算 %d 条记录，%d 个动作，%d 个物理步，%d 拍换向互锁。' % (len(results), *totals))
    print('模型 SHA-256', fingerprint(root/'actor.npz'))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--export', nargs=2, type=Path, metavar=('DATA', 'DEST'))
    cli.add_argument('--check', type=Path, default=Path(__file__).parent)
    args = cli.parse_args()
    if args.export:
        export(*args.export)
    else:
        check(args.check.resolve())
