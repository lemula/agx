"""Replay the stationary Unity startup scan with controlled faults and real ROS 2 LIO.

Run from ROS2 after sourcing env.sh. Neither the Unity CSV nor an input pose
derived from the CSV is supplied to the estimators. Ground truth is for scoring.
"""
import argparse
import csv
import json
from math import degrees, hypot, pi
import os
from pathlib import Path

import numpy as np
import rclpy

from shantui_localization.pipeline import Pipeline
from shantui_localization.survey import relative
from shantui_perception.localization import Localization
from shantui_yard.indoor_bridge import unpack


def evaluate(packet):
    # Half-turn of the nominal parking prior (0,-5.5,pi/2) around (18,-8).
    wrong = (36.,-10.5,-pi/2)
    _, frames = unpack(packet)
    ring = frames['scan'].ranges
    old = Localization(prior=wrong)
    results = {'walls': old.update(0,0.,0.,ring)}
    pixels = np.frombuffer(frames['camera/image_raw'].data,np.uint8).reshape(320,480,3)
    for mode in ('amcl','lio_ndt'):
        pipe = Pipeline('/replay_'+str(os.getpid()),mode,prior=wrong)
        try:
            for t in range(51):
                # Hold the scene and the inertial signal fixed. Make the wheels
                # report motion only during the first two sweep intervals.
                wheel = .9 if 0<t<=20 else 0.
                scan = not t%10
                pose = pipe.update(t,wheel,frames['imu'],ring if scan else None,
                                   frames['spinning'] if scan else None,pixels if scan else None,'Fill')
                if t==0:
                    results[mode] = pose
                if t==10:
                    print(f'{mode}  t=100 ms  slip={pipe.ekf.slip.innovation:.3f} m/s  '
                          f'estimated speed={pipe.speed:.4f} m/s')
                    if not pipe.ekf.slip.active or abs(pipe.speed)>.05:
                        raise RuntimeError('Wheel spin went undetected or was not suppressed')
            if pipe.recoveries!=1 or pipe.ekf.slip.active or pipe.ekf.slip.events!=1:
                raise RuntimeError('Unexpected recovery count or uncleared slip')
        finally:
            pipe.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('prefix', help='YARD_OUTPUT path, without .csv')
    prefix = parser.parse_args().prefix
    packet = json.loads(Path(prefix+'_frame_0.json').read_text())
    if packet['tick']!=0 or not packet.get('imu6') or not packet.get('lio'):
        raise ValueError('Expected a captured initial 3D scan and six-axis IMU')
    rclpy.init(args=[])
    try:
        estimates = evaluate(packet)
    finally:
        rclpy.shutdown()
    with open(prefix+'.csv', newline='') as source:
        first = next(csv.DictReader(source))
        if int(first['tick'])!=0:
            raise ValueError('Missing startup ground truth')
        truth = tuple(float(first[k]) for k in ('x','y','yaw'))
    for mode, pose in estimates.items():
        x,y,angle = relative(truth,pose)
        print(f'{mode}  startup error={hypot(x,y):.6f} m  yaw={degrees(angle):.5f} deg')
        if mode!='walls' and (hypot(x,y)>.02 or abs(degrees(angle))>.1):
            raise RuntimeError('Failed to recover from the opposite end of the hall')


if __name__=='__main__':
    main()
