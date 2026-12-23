#!/usr/bin/python3
"""Pause and restart only the gateway belonging to a supplied simulation launch log."""
import argparse
import json
import os
from pathlib import Path
import re
import signal
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger


class Probe(Node):
    def __init__(self):
        super().__init__('truck_acceptance_probe')
        self.scene = self.status = None
        self.create_subscription(String, '/truck_scene', self.on_scene, 1)
        self.create_subscription(String, '/truck_fleet/status', self.on_status, 1)

    def on_scene(self, msg):
        self.scene = json.loads(msg.data)

    def on_status(self, msg):
        self.status = json.loads(msg.data)

    def wait(self, predicate, timeout=30):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=.02)
            if self.scene and self.status and predicate():
                return
        raise TimeoutError('Timed out waiting for measured condition')

    def call(self, name):
        client = self.create_client(Trigger, '/truck_fleet/' + name)
        if not client.wait_for_service(timeout_sec=3):
            raise RuntimeError('Service unavailable: ' + name)
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(self, future, timeout_sec=3)
        if not future.done() or not future.result().success:
            raise RuntimeError('Service rejected: ' + name)
        self.destroy_client(client)

    def transit(self):
        return (not self.status['automatic_hold'] and not self.status['paused'] and
                any(v['phase'] == 'DriveToDumpWaiting' and
                    abs(next(s['speed'] for s in self.scene['trucks'] if s['id'] == id_)) > .15
                    for id_, v in self.status['vehicles'].items()))

    def snapshot(self):
        return dict(status=self.status, trucks=self.scene['trucks'], session=self.scene['session'])


def gateway_pid(path):
    values = re.findall(r'\[gateway-\d+\]: process started with pid \[(\d+)\]', path.read_text())
    if not values:
        raise RuntimeError('No gateway PID in supplied launch log')
    pid = int(values[-1])
    command = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode()
    if 'truck_unity_bridge' not in command or '/gateway' not in command:
        raise RuntimeError('PID no longer belongs to the simulation gateway')
    return pid


def restored(probe, before):
    old = before['status']
    return (probe.status['time'] > old['time'] + 2 and
            not probe.status['automatic_hold'] and not probe.status['paused'] and
            probe.scene['session'] == before['session'] and
            all(not v['fault'] for v in probe.status['vehicles'].values()) and
            all(probe.status['vehicles'][id_]['task'] == value['task'] for id_, value in old['vehicles'].items()) and
            all(probe.status['resources'].get(key) == value for key, value in old['resources'].items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launch-log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rclpy.init()
    probe = Probe()
    checks = []
    try:
        probe.wait(probe.transit, timeout=180)
        before = probe.snapshot()
        probe.call('pause')
        probe.wait(lambda: probe.status['paused'] and
                   all(s['brake'] and abs(s['speed']) < .02 for s in probe.scene['trucks']))
        stopped = probe.snapshot()
        assert all(stopped['status']['resources'].get(k) == v for k,v in before['status']['resources'].items())
        probe.call('resume')
        probe.wait(lambda: restored(probe, before))
        checks.append(dict(name='pause_resume_checkpoint_and_resources', passed=True,
                           before=before, stopped=stopped, after=probe.snapshot()))

        probe.wait(probe.transit, timeout=180)
        before = probe.snapshot()
        pid = gateway_pid(args.launch_log)
        event_path=args.output.parent/'events.jsonl'
        events_before=event_path.read_text().count('pose_revalidated')
        os.kill(pid, signal.SIGSTOP)
        try:
            start = time.monotonic()
            while time.monotonic() - start < .8:
                rclpy.spin_once(probe, timeout_sec=.02)
            held = dict(wall_without_gateway=time.monotonic()-start,
                        last_state_sequence=probe.scene['sequence'],last_simulation_time=probe.scene['time'])
        finally:
            os.kill(pid, signal.SIGCONT)
        probe.wait(lambda: restored(probe, before))
        assert event_path.read_text().count('pose_revalidated')>events_before, 'No stopped pose revalidation event'
        checks.append(dict(name='pose_stream_pause_and_revalidation', passed=True,
                           before=before, held=held, after=probe.snapshot()))

        probe.wait(probe.transit, timeout=180)
        before = probe.snapshot()
        pid = gateway_pid(args.launch_log)
        os.kill(pid, signal.SIGTERM)
        probe.wait(lambda: restored(probe, before))
        checks.append(dict(name='gateway_process_restart', passed=True, old_pid=pid,
                           before=before, after=probe.snapshot()))
        assert all(s['obstacle_contacts'] == 0 for s in probe.scene['trucks'])
        result = dict(passed=True, checks=checks)
    except Exception as error:
        result = dict(passed=False, checks=checks, error=str(error), last=probe.snapshot() if probe.scene else None)
    finally:
        probe.destroy_node()
        rclpy.shutdown()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'passed': result['passed'], 'checks': [v['name'] for v in checks], 'error': result.get('error')}, indent=2))
    raise SystemExit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
