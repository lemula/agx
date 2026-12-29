"""Online V3 observation and proposal recorder for the isolated simulation pilot."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from .v3_observation import Encoder, pre_control
from .v3_dynamics import Nominal


class Shadow:
    def __init__(self, prefix, nominal, bc_path=None):
        self.path = Path(prefix+'.shadow.npz')
        if self.path.exists():
            raise FileExistsError(self.path)
        self.encoder = Encoder(Nominal.load(nominal))
        self.digest = sha256(Path(nominal).read_bytes()).hexdigest()
        self.ticks, self.obs, self.elapsed_ms = [], [], []
        self.corrected = False
        self.actor = None
        if bc_path:
            from .v3_bc_actor import Actor
            self.actor = Actor(bc_path, self.digest)
            self.bc_digest = sha256(Path(bc_path).read_bytes()).hexdigest()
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
                self.reset.append(reset)
                self.inference_ms.append((perf_counter_ns()-infer)/1.e6)
        self.elapsed_ms.append((perf_counter_ns()-started)/1.e6)
        return result.si, self.proposals[-1] if self.actor is not None and k % 5 == 0 else None

    def feedback(self, command):
        self.corrected = bool(command.waiting or command.reason)

    def close(self):
        extra = {}
        if self.actor is not None:
            extra.update(bc=self.proposals, reset=self.reset, bc_sha256=self.bc_digest,
                         inference_ms=self.inference_ms)
        with self.path.open('xb') as f:
            np.savez_compressed(f, tick=self.ticks, observation=self.obs, elapsed_ms=self.elapsed_ms,
                                nominal_sha256=self.digest, **extra)
