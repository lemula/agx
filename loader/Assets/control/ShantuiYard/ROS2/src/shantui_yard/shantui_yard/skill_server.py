"""ROS interface for a controller-owned SkillSession. Same executor as Controller."""
import json
from concurrent.futures import ThreadPoolExecutor
from shantui_interfaces.msg import SkillEvent
from shantui_interfaces.srv import CallSkill, GetEnvironment
from .skills import SkillSession


class Journal:
    """One writer, in event order. No disk flush on the control thread."""

    def __init__(self, path):
        self.stream = open(path, 'w', encoding='utf-8')
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='skill-journal')
        self.error = None

    def _append(self, line):
        try:
            self.stream.write(line)
            self.stream.flush()
        except OSError as exc:
            self.error = exc

    def write(self, line):
        self.pool.submit(self._append, line)

    def check(self):
        if self.error:
            raise RuntimeError('Skill journal write failed') from self.error

    def close(self):
        self.pool.shutdown(wait=True)
        self.stream.close()
        self.check()


class SkillServer:
    def __init__(self, node, flexible, log):
        self.mission = node.mission
        self.log = log
        self.events = node.create_publisher(SkillEvent, 'task/events', 64)
        self.session = SkillSession(self.mission.steps, flexible, self.publish)
        self.mission.skills = self.session
        node.create_service(GetEnvironment, 'agent/environment', self.environment)
        node.create_service(CallSkill, 'agent/call_skill', self.submit)

    def publish(self, record):
        event = SkillEvent()
        for key in event.get_fields_and_field_types():
            if key in record:
                setattr(event, key, record[key])
        self.events.publish(event)
        self.log.write(json.dumps(record, allow_nan=False)+'\n')


    def submit(self, request, response):
        response.reason = self.session.submit(request)
        response.queued = not response.reason
        return response

    def environment(self, request, out):
        job = self.session
        if job.state is None:
            return out
        out.ready, out.run_id, out.stage = True, job.run_id, job.stage
        out.state, out.active_hopper = job.state, job.measured_hopper
        out.cycle, out.delivered = self.mission.cycle, job.delivered
        out.revision, out.flexible = job.revision, job.flexible
        out.last_source, out.last_gain_kg = job.last_source, job.last_gain
        out.stone_left, out.sand_left = job.remaining['S01'], job.remaining['S02']
        out.stone_received_kg = float(job.totals['S01'])
        out.sand_received_kg = float(job.totals['S02'])
        out.stone_tick, out.stone_profile = job.faces.get('S01', (0, []))
        out.sand_tick, out.sand_profile = job.faces.get('S02', (0, []))
        w = job.pending
        out.awaiting = bool(w and not job.queued and not job._expired(w))
        out.skill = job.current
        if out.awaiting:
            job.event('query', cycle=self.mission.cycle, skill=w.skill, snapshot_tick=w.tick,
                      state_tick=job.state.tick, last_gain_kg=job.last_gain)
            out.decision_id, out.snapshot_tick, out.expires_tick = w.number, w.tick, w.expires
            out.decision_h03_kg, out.decision_h04_kg = w.weights
            out.skill, out.choices = w.skill, list(w.choices)
        return out

    def hud(self):
        job = self.session
        label = job.stage if job.terminal else 'Review' if job.pending else job.current or job.stage
        return dict(capacity_hopper=job.capacity_hopper, skill_source=job.steps[self.mission.cycle-1]['source'],
                    skill_status=f'{label}  {job.provider}  {job.target}',
                    skill_revision=job.revision)
