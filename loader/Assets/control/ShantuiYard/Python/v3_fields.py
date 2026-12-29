"""Human-readable channel dictionary with measured support over nonterminal 100 Hz frames."""
import argparse
import csv
from pathlib import Path

import numpy as np

from v3_dataset import NAMES, check, schema
from v3_validate import read


def labels():
    def add(title, items):
        return [(title, text, unit) for text, unit in items]
    rows = []
    for point, distance in enumerate(schema()['lookahead_m']):
        rows += add('有向路径预瞄', [
            (f'点{point}（{distance:g} m）{name}', unit) for name, unit in
            [('纵向位置', 'm'), ('横向位置', 'm'), ('车身航向差正弦', '1'), ('车身航向差余弦', '1'),
             ('参考铰接角', 'rad'), ('参考限速', 'm/s'), ('行驶方向', '±1'), ('点有效', '0/1')]])
    rows += add('当前任务', [
        ('后轴横向误差', 'm'), ('航向误差正弦', '1'), ('航向误差余弦', '1'), ('铰接角误差', 'rad'),
        ('剩余段长或作业带余量', 'm'), ('行驶方向', '±1'), ('参考限速', 'm/s'), ('末端停车要求', '0/1'),
        ('举升到容许区间的有符号距离', 'm'), ('翻斗到容许区间的有符号距离', 'm'),
        ('翻卸许可', '0/1'), ('路径有效', '0/1')])
    rows += add('车辆与机构', [
        ('估计后轴车速', 'm/s'), ('轮速', 'm/s'), ('实测铰接角', 'rad'), ('过去50毫秒铰接角斜率', 'rad/s'),
        ('横摆角速度', 'rad/s'), ('纵向加速度', 'm/s²'), ('举升行程', 'm'), ('翻斗行程', 'm'),
        ('举升行程速度', 'm/s'), ('翻斗行程速度', 'm/s'), ('左右举升缸行程差', 'm'),
        ('左侧举升力', 'N'), ('右侧举升力', 'N'), ('翻斗力', 'N'), ('举升合力变化率', 'N/s'),
        ('翻斗力变化率', 'N/s'), ('斗刃高', 'm'), ('斗跟高', 'm'), ('斗刃纵向前伸', 'm'),
        ('滑移代理', '1'), ('滑移有效', '0/1'), ('斗刃最大进尺', 'm'),
        ('斗刃瞬时进尺', 'm'), ('后轴进尺', 'm')])
    rows += add('局部作业几何', [(f'坡脚带{i}{name}', unit) for i in range(5)
                                  for name, unit in [('有符号距离', 'm'), ('有效', '0/1')]])
    rows += add('局部作业几何', [
        ('料面坡度', '1'), ('堆高', 'm'), ('仓口纵向位置', 'm'), ('仓口横向位置', 'm'),
        ('仓口相对航向正弦', '1'), ('仓口相对航向余弦', '1'), ('料仓净空', 'm'), ('仓沿余量', 'm'),
        ('稳定载荷估计', 'kg'), ('称量有效', '0/1'), ('接触作业窗口', '0/1'), ('退斗许可', '0/1')])
    rows += add('执行历史', [(f'前{i}个物理步{name}', unit) for i in range(1, 4) for name, unit in
                           [('车速目标', 'm/s'), ('铰接角速度目标', 'rad/s'), ('举升行程目标', 'm'),
                            ('翻斗行程目标', 'm'), ('回执有效', '0/1')]]+[('上一拍保护修正标志', '0/1')])
    residuals = ('车速', '铰接角速度', '举升速度', '翻斗速度', '举升合力', '翻斗力')
    rows += add('空载响应偏差', [(n+'标准化残差', '1') for n in residuals]+[(n+'残差有效', '0/1') for n in residuals])
    rows += add('信号质量', [(k+name, unit) for k in ('定位', '速度', '机构', '料面', '料仓')
                           for name, unit in [('有效', '0/1'), ('数据年龄', 's')]])
    check(len(rows) == len(NAMES), 'Channel definitions do not match encoder')
    return rows


def dictionary(folder):
    meta = schema()
    pilot = read(folder/'pilot.json')
    names = pilot['trials']
    values = []
    for name in names:
        with np.load(folder/(name+'.signals.npz'), allow_pickle=False) as d:
            values.append(d['si'][:-1])
    data = np.vstack(values)
    check(data.shape == (pilot['steps'], 160), 'Missing frames in channel audit')
    minimum, maximum = data.min(axis=0), data.max(axis=0)
    nonzero = np.count_nonzero(data, axis=0)
    with (folder/'fields_160.csv').open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['索引从0开始', '字段名', '组别', '信号含义', '归一化前单位', '固定除数',
                    '全帧最小值含掩码零', '全帧最大值含掩码零', '非零帧数', '总执行帧数'])
        for j, (item, label) in enumerate(zip(meta['fields'], labels())):
            w.writerow([j, item['name'], *label, f"{item['divisor']:.8g}",
                        f'{minimum[j]:.8g}', f'{maximum[j]:.8g}', nonzero[j], len(data)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    dictionary(parser.parse_args().folder)
