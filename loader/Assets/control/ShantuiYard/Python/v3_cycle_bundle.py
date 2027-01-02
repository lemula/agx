"""Build a local, offline inference kit from one fixed checkpoint and raw sensor log."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

import numpy as np

from v3_cycle_archive import open_prefix
from v3_cycle_replay import file, load
from v3_cycle_run import ROS, YARD, CycleActor, digest, identity, write
from v3_dataset import check
from shantui_yard.v3_observation import schema

MODULES = ('dynamics', 'geometry', 'observation', 'bc_actor', 'rl_actor', 'curve_actor', 'cycle_actor')
USAGE = """# 山推装载机 V3 单斗策略离线复算

本包仅供离线核对仿真策略。没有车辆、液压、ROS 发布器、仿真商业运行库或处置危险的功能。
工程控制仍需原有的路径规划、监督器、命令回执和独立保护。

## 快速核对

使用带 NumPy 的 Python 3.10 及以上环境，在解压目录执行下列命令。

    python3 -B v3_cycle_infer.py

工具逐项校验 SHA-256，从零隐状态顺序读取一斗的归一化观测，复算四路动作和内部目标。
成功时 passed 为 true。动作绝对误差上限为 3×10⁻⁵，目标上限为 2×10⁻⁶ m。
该复算针对已经记录的观测。完整闭环的结果以独立电驱回执、原生物理量、料仓称重与停车验收为准。

## 输入和输出

- schema.json 记录 160 个输入量的字段、单位缩放与顺序。example.npz 已经归一化，切勿再除一次。
- 以 20 Hz 更新策略。同一斗内连续复用隐状态，跨斗重置。索引 120 为真时，内部目标进尺才参与接触动作。
- action 是归一化的四维提议。依次乘以 2 m/s、0.30 rad/s、0.0042 m 和 0.00575 m。
  后两项是相对最近已接受指令的 50 ms 增量。不能直接当作油缸绝对位置。
- 网络只提供提议。仿真以 100 Hz 执行时还要校验方向、变化率、位置、伺服跟随及工作空间。
- nominal.json 是空载响应标定。此包只接受已编码观测，工程编码器与下游保护留在工程源码内。
"""


def build(folder, actor, nominal, logs, name):
    protocol = load(logs/'protocol.json')
    spec = protocol['trials'][name]
    check(protocol['code'] == identity() and protocol['actor'] == digest(actor) and
          protocol['nominal'] == digest(nominal) and protocol['scope'] == 'full' and
          spec['sample'] is None and spec['goal'] is None and not spec['disable'] and
          not protocol['teacher'], 'Use an unmodified deterministic cycle')
    CycleActor(actor, digest(nominal))
    report = load(logs/'evaluation.json')[name]
    check(report['actor'] == digest(actor) and report['spec'] == spec, 'Inconsistent example')
    folder.mkdir(parents=True, exist_ok=False)
    code = folder/'shantui_yard'
    code.mkdir()
    (code/'__init__.py').write_text('', encoding='utf8')
    for item in MODULES:
        shutil.copyfile(YARD/ROS/f'v3_{item}.py', code/f'v3_{item}.py')
    shutil.copyfile(actor, folder/'actor.npz')
    shutil.copyfile(nominal, folder/'nominal.json')
    shutil.copyfile(Path(__file__).with_name('v3_cycle_infer.py'), folder/'v3_cycle_infer.py')
    (folder/'README.md').write_text(USAGE, encoding='utf8')
    write(folder/'schema.json', schema())
    with open_prefix(logs, name) as prefix:
        source = file(prefix, 'shadow.npz')
        before = digest(source)
        with np.load(source, allow_pickle=False) as data:
            n = report['decisions']
            check(str(data['actor_sha256']) == digest(actor) and int(data['sample']) == -1 and
                  np.array_equal(data['tick'][:n], np.arange(n)*5), 'Invalid example source')
            # Do not ship reports, truth, per-trial identity or untrusted objects.
            np.savez_compressed(folder/'example.npz', **{k:data[k][:n] for k in
                                                      ('tick', 'observation', 'action', 'goals')})
    checks = {str(f.relative_to(folder)):digest(f) for f in sorted(folder.rglob('*')) if f.is_file()}
    write(folder/'manifest.json', dict(format='v3-offline-cycle-v1', files=checks,
                                        numpy=np.__version__, policy_hz=20, actuator_hz=100,
                                        source_shadow=before, assignment=digest(logs/'protocol.json'),
                                        trace=name, closed_loop_passed=report['passed']))
    subprocess.run([sys.executable, '-B', str((folder/'v3_cycle_infer.py').resolve())], check=True)
    archive = folder.with_name(folder.name+'.zip')
    with zipfile.ZipFile(archive, 'x', compression=zipfile.ZIP_DEFLATED) as z:
        for rel in [*checks, 'manifest.json']:
            z.write(folder/rel, folder.name+'/'+rel)
    with zipfile.ZipFile(archive) as z:
        check(z.testzip() is None, 'Damaged inference archive')
    print(archive, digest(archive))


if __name__ == '__main__':
    command = argparse.ArgumentParser(description=__doc__)
    for name in ('folder', 'actor', 'nominal', 'logs'):
        command.add_argument(name, type=Path)
    command.add_argument('trial')
    args = command.parse_args()
    build(args.folder, args.actor, args.nominal, args.logs, args.trial)
