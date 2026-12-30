"""Online V3 observation and proposal recorder for the isolated simulation pilot."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .v3_observation import Encoder, pre_control
from .v3_dynamics import Nominal


class Shadow:
    def __init__(self, prefix, nominal, bc_path=None, *, travel=None, sample=None):
        self.path = Path(prefix+'.shadow.npz')
        if self.path.exists():
            raise FileExistsError(self.path)
        if (travel and bc_path) or (sample and not travel):
            raise ValueError('Ambiguous shadow actor')
        self.travel = bool(travel)
        self.encoder = Encoder(Nominal.load(nominal), travel=self.travel)
        self.digest = sha256(Path(nominal).read_bytes()).hexdigest()
        self.ticks, self.obs, self.elapsed_ms = [], [], []
        self.corrected = False
        self.actor = None
        if bc_path or travel:
            from .v3_bc_actor import Actor
            if travel:
                from .v3_rl_actor import TravelActor
                self.seed = int(sample) if sample else None
                self.actor = TravelActor(travel, self.digest, self.seed)
                self.mu, self.z, self.logp = [], [], []
            else:
                self.actor = Actor(bc_path, self.digest)
            self.bc_digest = sha256(Path(bc_path or travel).read_bytes()).hexdigest()
            self.cycle = None
            self.proposals, self.reset, self.inference_ms = [], [], []

    def capture(self, before, ack):
        started = perf_counter_ns()
        k = before['tick']
        if (k and (not ack or len(ack) != 5 or ack[0] != k-1)) or (not k and ack is not None):
            raise ValueError('Missing or stale Unity receipt')
        result = self.encoder.step(pre_control(before), ack[1:] if k else None, self.corrected)
        if k % 5 == 0:
            self.obs.append(result.actor)
            self.ticks.append(k)
            if self.actor is not None:
                infer = perf_counter_ns()
                reset = self.cycle != before['cycle_pre']
                if reset:
                    self.actor.reset()
                    self.cycle = before['cycle_pre']
                self.proposals.append(self.actor.step(result.actor))
                if self.travel:
                    self.mu.append(self.actor.mu)
                    self.z.append(self.actor.z)
                    self.logp.append(self.actor.logp)
                self.reset.append(reset)
                self.inference_ms.append((perf_counter_ns()-infer)/1.e6)
        self.elapsed_ms.append((perf_counter_ns()-started)/1.e6)
        return result.si, self.proposals[-1] if self.actor is not None and k % 5 == 0 else None

    def feedback(self, command):
        self.corrected = bool(command.waiting or command.reason)

    def close(self):
        extra = {}
        if self.travel:
            extra.update(action=self.proposals, reset=self.reset, actor_sha256=self.bc_digest,
                         inference_ms=self.inference_ms, mu=self.mu, z=self.z, logp=self.logp,
                         sample=-1 if self.seed is None else self.seed)
        elif self.actor is not None:
            extra.update(bc=self.proposals, reset=self.reset, bc_sha256=self.bc_digest,
                         inference_ms=self.inference_ms)
        with self.path.open('xb') as f:
            np.savez_compressed(f, tick=self.ticks, observation=self.obs, elapsed_ms=self.elapsed_ms,
                                nominal_sha256=self.digest, **extra)
