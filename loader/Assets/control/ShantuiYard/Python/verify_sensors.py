"""Re-run station recognition and verify the two independent interlock trials."""
import argparse
import base64
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'ROS2'/'src'/'shantui_perception'))
from shantui_perception import toe_range
from shantui_perception.cloud import hopper, sand_ranges
from shantui_perception.vision import placard, sand_color, headroom
from check_haul import require


def pack(path, prefix, trace):
    # Select lidar/overhead snapshots only. No controller or world pose is used.
    arrays = {}
    for r in trace['cycles']:
        cycle = r['cycle']
        for station, key in [('sand','s02_image_tick'), ('hopper','h03_image_tick')]:
            packet = json.loads(Path(f"{prefix}_frame_{r[key]}.json").read_text())
            arrays[f'{station}{cycle}'] = np.frombuffer(
                base64.b64decode(packet['cloud']),'<f4').reshape(-1,3)
            if station == 'sand':
                arrays[f'reach{cycle}'] = packet['reach']
                arrays[f'ring{cycle}'] = np.frombuffer(base64.b64decode(packet['laser']),'<f4')
    with Path(str(prefix)+'.csv').open() as f:
        rows = list(csv.DictReader(f))
    for cycle in (1,2,3):
        tick = int(next(r['tick'] for r in rows if int(r['cycle']) == cycle and r['stage']=='Verify'))+1
        packet = json.loads(Path(f'{prefix}_frame_{tick}.json').read_text())
        arrays[f'depth{cycle}'] = np.frombuffer(base64.b64decode(packet['depth']),'<f4').reshape(82,62)[::-1]
    np.savez_compressed(path, **arrays)


def check(folder):
    def read(name):
        with (folder/name).open() as stream:
            return list(csv.DictReader(stream))

    def rgb(name):
        return cv2.cvtColor(cv2.imread(str(folder/name)), cv2.COLOR_BGR2RGB)

    results = []
    summary = json.loads((folder/'indoor.json').read_text())
    data = np.load(folder/'indoor_sensors.npz', allow_pickle=False)
    for row in summary['cycles']:
        n = row['cycle']
        source = rgb(f'indoor_sand{n}.jpg')
        target = rgb(f'indoor_hopper{n}.jpg')
        require(placard(source, pile=True) == 2 and placard(target) == 13, 'wrong station sign')
        ratio = sand_color(source)
        require(ratio >= .04, 'material mismatch')
        toe = toe_range(sand_ranges(data[f'sand{n}'],float(data[f'reach{n}'])))
        front, lateral = hopper(data[f'hopper{n}'])
        depth = headroom(data[f'depth{n}'])
        require(abs(toe-row['toe_m']) < .001 and abs(front-row['face_m']) < .001 and
                abs(lateral-row['center_m']) < .001, 'recorded ranges cannot be reproduced')
        require(abs(depth-row['free_height_m']) < .08, 'post-unload depth mismatch')
        results.append(dict(cycle=n, sand_fraction=round(ratio,3), toe_m=round(toe,3),
                            face_m=round(front,3), free_height_at_verify_m=round(depth,3)))

    wrong = read('indoor_wrong.csv')
    require(placard(rgb('indoor_wrong.jpg')) == 14 and wrong[-1]['stage'] == 'Fault'
            and int(wrong[-1]['marker']) == 14 and int(wrong[-1]['delivered']) == 0
            and float(wrong[-1]['bucket_kg']) > 600 and abs(float(wrong[-1]['scale_kg'])) < 5
            and all(r['stage'] not in ('Dock','Tip') for r in wrong), 'wrong-bin interlock')
    stop = read('indoor_obstacle.csv')[-1]
    require(stop['stage'] == 'Fault' and float(stop['clearance_m']) <= 0 and
            float(stop['speed']) > .1 and float(stop['cmd']) == 0, 'obstacle not stopped')
    braking = read('indoor_braking.csv')
    require([int(r['tick']) for r in braking] == list(range(int(stop['tick'])+1, int(stop['tick'])+131)),
            'incomplete post-brake trace')
    gap = min(float(r['gap_z_m']) for r in braking)
    require(gap > .2 and abs(float(braking[-1]['pallet_x'])) < .01 and
            max(abs(float(r['speed_mps'])) for r in braking[-40:]) < .025, 'braking failed')
    settled = 1+max(int(r['tick']) for r in braking if abs(float(r['speed_mps'])) >= .025)
    return dict(stations=results, wrong_tag=14, wrong_stop_s=int(wrong[-1]['tick'])/100,
                obstacle_stop_command_s=int(stop['tick'])/100, trigger_speed_mps=float(stop['speed']),
                min_longitudinal_gap_m=gap, settled_after_s=(settled-int(stop['tick']))/100)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--reports', type=Path, default=ROOT/'Reports')
    parser.add_argument('--capture-prefix', type=Path)
    args = parser.parse_args()
    if args.capture_prefix:
        pack(args.reports/'indoor_sensors.npz', args.capture_prefix,
             json.loads((args.reports/'indoor.json').read_text()))
    print(json.dumps(check(args.reports),indent=2))
