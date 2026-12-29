"""Opt-in instrumentation for Unity's simulation-only lockstep bridge."""
import os

from shantui_planning.entry import EntryPlanner


class Pilot:
    """Use the same geometric entry and admittance law at every station.

    Only consumes the approved route, measurements and pre-control supervisor
    state. A new Leg is serialized once, before the first action that uses it.
    """
    def __init__(self, controller, mode):
        if not controller.sim or not controller.mission.steps or mode != 'off':
            raise ValueError('V3 requires an isolated, fixed-plan simulation')
        mission = controller.mission
        mission.planner = EntryPlanner()
        mission.bite_controls = {}
        self.teacher = 'common-admittance-v1'
        empty = os.getenv('YARD_V3_EMPTY')
        self.short = None
        if os.getenv('YARD_V3_SHORT') or empty == 'short':
            from .v3_short import CASES, ShortMotion
            case = os.environ.get('YARD_V3_SHORT')
            if (empty != 'short' or case not in CASES or
                    os.getenv('YARD_TRAFFIC') != '0' or os.getenv('YARD_V3_BALLAST_KG') or
                    not os.getenv('YARD_V3_NOMINAL') or not os.getenv('YARD_V3_BC') or
                    len(mission.steps) != 1 or os.getenv('YARD_SPAWN') != '-10,-12.8,0'):
                raise ValueError('Short tests require the designated isolated empty scene and frozen models')
            self.short = controller.mission = ShortMotion(mission, case)
            self.teacher = 'isolated-short-test-v1'
        elif empty:
            from .v3_empty import EmptyMotion
            controller.mission = EmptyMotion(mission, empty)
            self.teacher = 'empty-motion-v1'
        self.mission = controller.mission
        self.leg = None
        self.revision = 0

    def capture(self, record, gyro):
        m = self.mission
        stage = record['stage_pre']
        entry = m.entry if stage in ('Approach', 'Probe', 'Cut', 'Fill', 'Breakout', 'Reverse') else None
        record['supervisor'] = dict(
            teacher=self.teacher, lane=float(m.lanes[m.cycle-1]), dock_y=float(m.dock_y),
            entry=None if entry is None else [float(entry.x), float(entry.y), float(entry.yaw)],
            arrival_yaw_rate=float(gyro), hopper_verified=record['obs']['hopper_id'] == m.receiver)
        path = record['path_pre']
        if path is None:
            self.leg = None
            return
        leg = m.tracker._leg
        if self.leg is not leg:
            self.revision += 1
            self.leg = leg
            path['geometry'] = dict(arc=leg.s.tolist(), poses=leg.states.tolist())
        path['revision'] = self.revision
        path['stop_at_end'] = stage not in ('EnterBay', 'EnterDock')
