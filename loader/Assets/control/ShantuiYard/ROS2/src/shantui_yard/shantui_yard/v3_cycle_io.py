"""Single-cycle deployment boundary for offline Unity batch work only.

The recorder receives the previous Unity setpoint and white-listed observations.
Everything below CycleShadow, including the measured phase, is outside the actor.
"""
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

from .v3_cycle_actor import CycleActor
from .v3_observation import Encoder, interval, normalize
from .v3_pilot import Pilot
from .v3_shadow import Shadow


# All terminal sets are static for the corresponding geometry or permission.
# There is no progress-dependent position reference in the supervisor.
TARGET = {
    'Prepare': (.070, .095), 'Weigh': (.070, .095), 'Reverse': (.070, .095),
    'Seal': (.070, .112), 'Raise': (.400, .095), 'Dock': (.400, .095),
    'Tip': (.400, -.140), 'RollBack': (.400, .095), 'BackClear': (.270, .095),
    'LowerClear': (.070, .095), 'Verify': (.070, .095), 'Parking': (.070, .095),
    'Start': (-.048, -.035), 'Lower': (-.048, -.035), 'Scan': (-.048, -.035),
    'Approach': (-.048, -.035), 'Probe': (-.048, -.035),
}


class CycleEncoder(Encoder):
    """Keep all 160 fields, with tight admissible sets and a measured reverse band."""
    def __init__(self, model):
        super().__init__(model, travel=True)

    def step(self, frame, previous=None, corrected=False):
        obs = super().step(frame, previous, corrected)
        x = obs.si
        stage = frame['stage_pre']
        if stage == 'Reverse' and x[75]:
            # The ordinary machine's minimum *integrated* retreat is 1.75 m.
            # Measure the distance independently of localization projection.
            # Modifying only the distance of a guide would leave the previews
            # inconsistent. Use the same displacement for the visible points.
            missing = 1.81 + self.work.distance - self.contact_distance
            x[68] = max(0., missing)
            from .v3_geometry import LOOKAHEAD, path_vector
            from math import cos, sin
            nx, ny = self.work.normal
            m = frame['obs']
            px, py, yaw = frame['supervisor']['entry']
            s = (m['x']-px)*nx + (m['y']-py)*ny
            poses = np.column_stack((px+(s-LOOKAHEAD)*cos(yaw), py+(s-LOOKAHEAD)*sin(yaw),
                                     np.full(8, yaw), np.zeros(8)))
            preview, task = path_vector(m, (poses, x[68], -1, .68, True))
            x[:64], x[64:72] = preview, task
        if self.work.contact_tick == frame['tick']:
            self.contact_distance = self.work.distance
        if stage in TARGET and x[154] and not x[120]:
            lift, curl = TARGET[stage]
            if stage in ('Approach', 'Probe') and x[156]:
                curl = np.clip(-.035 + .013*(x[110]-.66), -.0365, -.032)
            x[72] = interval(x[82], lift-.0001, lift+.0001)
            x[73] = interval(x[83], curl-.0001, curl+.0001)
        if x[121] and stage == 'Breakout':
            x[72] = interval(x[82], .0699, .0701)
            x[73] = interval(x[83], .0949, .0951)
        obs.actor = normalize(x)
        return obs

class CycleShadow(Shadow):
    def __init__(self, prefix, nominal, bc_path=None, *, travel=None, sample=None):
        if not travel or bc_path:
            raise ValueError('One cycle checkpoint is required')
        super().__init__(prefix, nominal)
        self.travel = True
        self.encoder = CycleEncoder(self.encoder.model)
        self.seed = int(sample) if sample else None
        goal = os.environ.get('YARD_V3_GOAL')
        self.actor = CycleActor(travel, self.digest, self.seed, goal_lock=float(goal) if goal else None)
        self.bc_digest = sha256(Path(travel).read_bytes()).hexdigest()
        self.cycle = None
        self.proposals, self.reset, self.inference_ms = [], [], []
        self.mu, self.z, self.logp = [], [], []
        self.masks, self.goals, self.rises, self.sigma = [], [], [], []

    def capture(self, before, ack):
        state, action = super().capture(before, ack)
        if action is not None:
            a = self.actor
            self.masks.append(a.mask)
            self.sigma.append(a.log_std)
            self.goals.append((a.prediction, a.goal))
            self.rises.append(a.rise)
        return state, action

    def close(self):
        with self.path.open('xb') as f:
            np.savez_compressed(f, tick=self.ticks, observation=self.obs, elapsed_ms=self.elapsed_ms,
                                nominal_sha256=self.digest, action=self.proposals, reset=self.reset,
                                actor_sha256=self.bc_digest, inference_ms=self.inference_ms,
                                mu=self.mu, z=self.z, logp=self.logp, mask=self.masks,
                                log_std=self.sigma, goals=self.goals, rise=self.rises,
                                sample=-1 if self.seed is None else self.seed)


class CyclePilot(Pilot):
    def __init__(self, controller, mode):
        from .v3_cycle_motion import CycleMotion
        super().__init__(controller, mode)
        if (self.travel is None or self.travel.name != 'circuit' or self.travel.mode != 'policy'
                or os.getenv('YARD_V3_CONTACT') != '1' or os.getenv('YARD_V3_RECORD') != '1'
                or any(os.getenv(k) for k in ('YARD_V3_SITE', 'YARD_V3_MEDIUM', 'YARD_V3_SCENE',
                                              'YARD_V3_HEIGHT', 'YARD_V3_BALLAST_KG'))):
            raise ValueError('Cycle actor requires blinded single-bucket lockstep simulation')
        self.teacher = 'isolated-cycle-v1'
        self.travel = CycleMotion(self.travel.base, os.environ['YARD_V3_CYCLE'],
                                  os.environ.get('YARD_V3_DISABLE', ''))
        self.mission = controller.mission = self.travel
