"""Export a standalone interactive inspection tool from a verified run or full panel."""
import argparse
from base64 import b64encode
import gzip
import json
from pathlib import Path

from v3_cycle_readout import extract
from v3_dataset import check

NAMES = {'sand':'干砂', 'rock':'碎石', 'dirt':'土料', 'wet':'湿砂', 'lime':'松散石灰石'}


def render(output, groups, labels, info):
    check(groups and output.suffix == '.html', 'Choose a new HTML report')
    indexed, names = {}, {}
    for name, items in groups.items():
        indexed[name] = {}
        spec = None
        for arm, (folder, trial) in items.items():
            record = extract(folder, trial)
            if spec is None:
                spec = record['spec']
            check(record['spec'] == spec and arm in labels, 'Unmatched playback')
            data = json.dumps(record, allow_nan=False, separators=(',', ':')).encode()
            indexed[name][arm] = b64encode(gzip.compress(data, compresslevel=4, mtime=0)).decode()
        names[name] = f"{name} · {NAMES[spec['medium']]} × {spec['height']:.3f}"
        print('Player', name, len(items), flush=True)
    source = Path(__file__).with_name('v3_cycle_player.html').read_text(encoding='utf8')
    check(source.count('__V3_DATA__') == 1, 'Invalid player template')
    payload = json.dumps(dict(cases=names, trials=indexed, labels=labels, info=info),
                         ensure_ascii=False, allow_nan=False, separators=(',', ':')).replace('<', r'\u003c')
    with output.open('x', encoding='utf8') as f:
        f.write(source.replace('__V3_DATA__', payload))


def full(book, panel, nominal, output):
    from v3_cycle_testbench import grid
    _, plan = grid(book, panel, nominal)
    labels = dict(frozen='冻结网络 · 零更新', prior='仅反馈先验', reference='工程通用基线')
    methods = dict(adaptive='双价值 PPO', scalar='单价值 PPO', fixed='固定定价 PPO')
    labels.update({m+str(s):title+f' · {s}' for m, title in methods.items() for s in plan['seeds']})
    arms = ['adaptive'+str(plan['seeds'][0]), 'frozen', 'prior', 'reference']
    arms += [a for a in plan['methods'] if a not in arms]
    groups = {k:{a:(panel/k[:2]/a, k) for a in arms}
              for k in plan['groups']['unseen']+plan['groups']['familiar']}
    render(output, groups, labels, '物料交叉验证。表头实收为料仓稳定净增，结局还要求安全停车。')


def shock_groups(records, results):
    """Keep the selected failure separate and first, including all four settings."""
    from v3_cycle_shock import ANCHOR, MODES
    from v3_cycle_run import digest
    check(len(records) == 13 and set(results['cases']) == set(records)-{ANCHOR},
          'Missing or pooled local stress assignments')
    groups = {}
    for name in (ANCHOR, *sorted(results['cases'])):
        block = records[name]
        modes = (results['anchor'] if name == ANCHOR else results['cases'][name])['modes']
        check(set(block) == set(modes) == set(MODES), 'Incomplete local comparison')
        items = {}
        for arm in MODES:
            row, folder = block[arm]
            proof = modes[arm]
            check(row['name'] == name and row['passed'] == proof['passed'] and
                  row['ticks'] == proof['steps'] and row['unity'] == proof['status'] and
                  proof['archive'] == digest(folder/(name+'.index.json')), 'Unrelated local record')
            items[arm] = (folder, name)
        groups[name] = items
    return groups


def local_shock(book, panel, nominal, output):
    from v3_cycle_shock import trials
    from v3_cycle_replay import load
    from v3_cycle_run import digest
    _, records, proofs = trials(book, nominal, panel)
    report = load(panel/'report.json')
    check(report['plan'] == digest(panel/'plan.json') and report['source'] == proofs,
          'Local replay requires a closed report for these trials')
    labels = dict(off='撤销附加减速', primary='主试减速 · 0.28',
                  steady='基础减速 · 0.25', shock='基础 0.25 ＋ 上冲 0.32')
    render(output, shock_groups(records, report), labels,
           '高堆局部复核。种子 521，g4SL 为原超差点，其余 12 组为邻近位姿。每组四种减速设置。')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--local-shock', action='store_true', help='Use the closed four-setting local stress panel')
    for name in ('book', 'panel', 'nominal', 'output'):
        ap.add_argument(name, type=Path)
    args = ap.parse_args()
    export = local_shock if args.local_shock else full
    export(args.book, args.panel, args.nominal, args.output)
