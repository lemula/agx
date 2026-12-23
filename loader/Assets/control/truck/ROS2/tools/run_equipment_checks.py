#!/usr/bin/python3
"""External equipment handshake scenarios; material still comes from the AGX fixture."""
import argparse
import json
from pathlib import Path
import time

import rclpy
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from std_msgs.msg import String
from truck_interfaces.msg import EquipmentStatus
from truck_unity_bridge.gateway import stamp


class EquipmentProbe(Node):
    def __init__(self, output):
        super().__init__('truck_equipment_acceptance_probe')
        self.output=output
        self.scene=self.status=None
        self.origin=None
        self.tasks={}
        self.busy=None
        self.done=False
        self.passed=False
        self.evidence={}
        self.checks={k:False for k in ('stale_task_ignored','loading_signal_delay_held',
                    'arm_clear_required','dump_zone_busy_held','dump_capacity_full_held',
                    'moving_vehicle_stops_for_equipment','equipment_clears_and_task_resumes')}
        self.pub=self.create_publisher(EquipmentStatus,'/equipment/status',10)
        self.create_subscription(String,'/truck_scene',self.on_scene,1)
        self.create_subscription(String,'/truck_fleet/status',self.on_status,1)
        self.create_timer(.02,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_scene(self,msg):
        self.scene=json.loads(msg.data)
        if self.origin is None:self.origin=self.scene['time']

    def on_status(self,msg):
        self.status=json.loads(msg.data)

    def record(self,key):
        if self.checks[key]:return
        self.checks[key]=True
        self.evidence[key]=dict(time=self.scene['time'],status=self.status,trucks=self.scene['trucks'])

    def tick(self):
        if self.scene is None or self.status is None:return
        now=self.scene['time']; elapsed=now-self.origin
        states={s['id']:s for s in self.scene['trucks']}
        if self.busy is None and elapsed>35:
            for id_,v in self.status['vehicles'].items():
                s=states[id_]
                if v['phase']=='DriveToDumpWaiting' and s['speed']>.15 and -7<s['x']<-4:
                    self.busy=dict(start=now,id=id_,task=v['task'],resources=dict(self.status['resources']))
                    break
        region_busy=self.busy is not None and now-self.busy['start']<3
        for id_,v in self.status['vehicles'].items():
            s=states[id_]
            self.tasks.setdefault(v['task'],now)
            age=now-self.tasks[v['task']]
            msg=EquipmentStatus()
            msg.header.stamp=stamp(now)
            msg.truck_id=id_;msg.equipment_id='acceptance_equipment'
            msg.task_id=v['task']+':previous' if age<2 else v['task']
            msg.load_complete=age>=5 and s['payload_valid'] and s['payload_mass']>.5
            msg.arm_clear=age>=10;msg.departure_permit=age>=10
            msg.zone_clear=elapsed>=20 and not region_busy
            msg.capacity_available=elapsed>=30
            self.pub.publish(msg)
            holding=s['brake'] and abs(s['speed'])<.02
            if holding and v['phase']=='WaitLoadingComplete' and s['payload_mass']>.5:
                if 1<age<2:self.record('stale_task_ignored')
                if 3<age<5:self.record('loading_signal_delay_held')
                if 6<age<9:self.record('arm_clear_required')
            if holding and v['phase']=='ReserveRouteAndDump' and 'main_corridor' not in self.status['resources']:
                if 12<elapsed<19:self.record('dump_zone_busy_held')
                if 22<elapsed<29:self.record('dump_capacity_full_held')
        if self.busy:
            b=self.busy; s=states[b['id']];v=self.status['vehicles'][b['id']]
            same=(v['task']==b['task'] and all(self.status['resources'].get(k)==owner for k,owner in b['resources'].items()))
            if region_busy and now-b['start']>1 and same and s['brake'] and abs(s['speed'])<.02:
                self.record('moving_vehicle_stops_for_equipment')
            if now-b['start']>4 and same and s['speed']>.1:
                self.record('equipment_clears_and_task_resumes')
        faults={id_:v['fault'] for id_,v in self.status['vehicles'].items() if v['fault']}
        if self.status['finished'] or faults:
            result=dict(passed=self.status['finished'] and all(self.checks.values()) and not faults,
                        checks=self.checks,evidence=self.evidence,final=self.status,faults=faults,
                        mode='realtime Unity, external equipment handshakes, physical AGX material fixture')
            self.output.parent.mkdir(parents=True,exist_ok=True)
            self.output.write_text(json.dumps(result,indent=2)+'\n')
            print(json.dumps({'passed':result['passed'],'checks':self.checks,'faults':faults},indent=2),flush=True)
            self.passed=result["passed"]
            self.done=True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rclpy.init();node=EquipmentProbe(args.output);started=time.monotonic()
    try:
        while rclpy.ok() and not node.done and time.monotonic()-started<1800:
            rclpy.spin_once(node,timeout_sec=.02)
    finally:
        if not node.done:
            args.output.write_text(json.dumps(dict(passed=False,error='Interrupted or wall timeout',checks=node.checks),indent=2))
        node.destroy_node();rclpy.shutdown()
    raise SystemExit(0 if node.passed else 1)


if __name__=='__main__':main()
