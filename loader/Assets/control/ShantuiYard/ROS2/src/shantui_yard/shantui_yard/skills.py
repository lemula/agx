"""Execution-side authorization for one haul at a time. No ROS or model calls."""
from collections import Counter
from dataclasses import dataclass
import math
import time
from uuid import uuid4


@dataclass(frozen=True)
class Window:
    number: int
    revision: int
    tick: int
    expires: int
    deadline: float
    skill: str
    choices: tuple
    weights: tuple


class SkillSession:
    """The approved queue is private. Only reorder its unserved suffix at rest."""
    def __init__(self, steps, flexible, emit, clock=time.monotonic):
        self.run_id = uuid4().hex
        self.steps = steps
        self.flexible = flexible
        self.emit, self.clock = emit, clock
        self.remaining = Counter(s['source'] for s in steps)
        self.totals = Counter()
        self.last_source, self.last_gain = '', 0.
        self.pending = self.queued = None
        self.number = self.revision = self.seq = self.delivered = 0
        self.current = self.provider = self.target = ''
        self.stage = 'Prepare'
        self.terminal = False
        self.state = None
        self.faces = {}
        self.measured_hopper = self.capacity_hopper = ''

    def event(self, kind, **data):
        self.seq += 1
        self.emit(dict(run_id=self.run_id, sequence=self.seq, kind=kind, tick=self.state.tick,
                       decision_id=self.number, revision=self.revision, stage=self.stage,
                       delivered=self.delivered, **data))

    def observe(self, m, measured_hopper=''):
        self.measured_hopper = measured_hopper
        self.state = m
        if m.profile and m.face_source and m.face_tick == m.tick:
            self.faces[m.face_source] = (m.tick, list(m.profile))

    def feedback(self, c):
        if self.terminal:
            return
        changed = self.stage != c.stage
        self.stage = c.stage
        if c.done:
            self.terminal = True
            self.pending = self.queued = None
            self.event('terminal', cycle=c.cycle, skill=self.current, reason=c.reason)
        elif changed:
            cycle = self.delivered+1 if self.current == 'HAUL_ONE' else c.cycle
            self.event('progress', cycle=cycle, skill=self.current,
                       source=self.target, provider=self.provider)

    def receipt(self, cycle, gain):
        step = self.steps[cycle-1]
        if (cycle != self.delivered+1 or self.current != 'HAUL_ONE'
                or self.target != step['source'] or not math.isfinite(gain) or gain <= 0):
            raise RuntimeError('Inconsistent haul receipt')
        self.last_source, self.last_gain = self.target, float(gain)
        self.remaining[self.target] -= 1
        self.totals[self.target] += gain
        self.delivered = cycle
        self.event('receipt', cycle=cycle, source=self.target, hopper=step['hopper'],
                   gain_kg=self.last_gain, skill=self.current, provider=self.provider)
        self.current = self.target = ''

    def capacity_return(self, cycle):
        self.capacity_hopper = self.capacity_hopper or self.steps[cycle-1]['hopper']
        if self.pending:
            self.event('cancelled', cycle=cycle, reason='capacity', skill=self.pending.skill)
        self.queued = self.pending = None
        self.current, self.target, self.provider = 'RETURN_PARK', '', 'interlock'
        self.event('interlock', cycle=cycle, skill=self.current, reason='capacity', hopper=self.capacity_hopper)

    def _expired(self, w):
        return self.state.tick >= w.expires or self.clock() >= w.deadline

    def submit(self, req):
        """The service callback can only queue a candidate, never actuate it."""
        w = self.pending
        if not w or self.terminal or self.queued:
            return 'No open decision'
        if (req.run_id, req.decision_id, req.revision, req.snapshot_tick) != (
                self.run_id, w.number, w.revision, w.tick) or self._expired(w):
            return 'Stale or foreign decision'
        if req.skill != w.skill or req.source not in (w.choices or ('',)):
            return 'Unauthorized skill or source'
        if req.provider not in ('codex','forced','rules','fallback'):
            return 'Unknown provider'
        if (req.provider == 'forced') != (len(w.choices) <= 1):
            return 'Provider incompatible with available choices'
        if req.provider == 'fallback' and (not w.choices or req.source != w.choices[0]):
            return 'Fallback cannot reorder'
        self.queued = req.source, req.provider
        return ''

    @staticmethod
    def _scale(source, weights):
        return weights[1] if source == 'S01' else weights[0]

    def authorize(self, m, lanes):
        """Called at a stationary boundary on the control thread, after interlocks."""
        if self.current or self.terminal:
            raise RuntimeError('Skill already active')
        weights = (m.h03_kg, m.h04_kg)
        if not m.scales_ready or not all(math.isfinite(v) and v >= -25. for v in weights):
            raise RuntimeError('Invalid dual receiver scales')
        if abs(m.speed) >= .025 or abs(m.lift-.070) > .002 or abs(m.curl-.095) > .002:
            raise RuntimeError('Unsafe review pose')
        k = self.delivered
        if not self.pending:
            candidates = tuple(dict.fromkeys(s['source'] for s in self.steps[k:]))
            if not self.flexible or not k:
                candidates = candidates[:1]
            skill = 'HAUL_ONE' if candidates else 'RETURN_PARK'
            # Never divert a fixed job. The current hopper is checked independently
            # by Mission. A newly selected receiver is checked again before cutting.
            available = tuple(s for s in candidates if self._scale(s, weights) <= 3150.)
            if candidates and not available:
                self.capacity_hopper = self.steps[k]['hopper']
                return 'FULL'
            self.number += 1
            self.pending = Window(self.number, self.revision, m.tick, m.tick+4000,
                                  self.clock()+40., skill, available, weights)
            self.event('request', cycle=min(k+1,len(self.steps)), skill=skill,
                       choices=list(available), h03_kg=weights[0], h04_kg=weights[1],
                       stone_left=self.remaining['S01'], sand_left=self.remaining['S02'],
                       last_gain_kg=self.last_gain, flexible=self.flexible)
            return None
        w = self.pending
        if w.choices and all(self._scale(s, weights) > 3150. for s in w.choices):
            self.capacity_hopper = self.steps[k]['hopper']
            return 'FULL'
        if self._expired(w):
            raise RuntimeError('Skill decision expired')
        if not self.queued:
            return None
        source, provider = self.queued
        if source and self._scale(source, weights) > 3150.:
            self.capacity_hopper = 'H04' if source == 'S01' else 'H03'
            return 'FULL'
        if any(abs(a-b) > 25. for a,b in zip(w.weights, weights)):
            raise RuntimeError('Receiver changed during review')
        if source:
            if self.remaining[source] < 1:
                raise RuntimeError('Selected receiver unavailable')
            i = next(i for i in range(k,len(self.steps)) if self.steps[i]['source'] == source)
            if i != k:
                if not self.flexible or k == 0:
                    raise RuntimeError('Attempt to change fixed task')
                self.steps.insert(k, self.steps.pop(i))
                lanes.insert(k, lanes.pop(i))
                self.revision += 1
        self.current, self.target, self.provider = w.skill, source, provider
        self.pending = self.queued = None
        self.event('accepted', cycle=min(k+1,len(self.steps)), skill=w.skill,
                   choices=list(w.choices), source=source, provider=provider,
                   snapshot_tick=w.tick, h03_kg=weights[0], h04_kg=weights[1])
        return w.skill
