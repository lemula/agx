"""100 Hz feasibility projection of one four-channel command every 50 ms."""
import numpy as np

from .v3_short import BUDGET, SCALE, vector


class CycleRamp:
    """No reference generation. Direction reversal needs two signed proposals."""
    masks = ('speed', 'rate', 'lift', 'curl')

    def __init__(self, disable=''):
        if disable not in ('', 'all', *self.masks):
            raise ValueError('Unknown negative control')
        self.disable = disable
        self.previous_gear = self.gear = 0
        self.confirm = 2
        self.last = self.tick = None

    def step(self, tick, receipt, proposal, gear, cap, measured):
        phase = tick % 5
        prev = vector(receipt)
        if (gear not in (-1, 0, 1) or not 0. <= cap <= 1.32001 or (gear == 0) != (cap == 0.)
                or (proposal is None) != bool(phase) or (phase and gear != self.gear)):
            raise ValueError('Bad speed, gear or policy clock')
        if (self.tick is None and tick != 0 or
                self.tick is not None and (tick != self.tick+1 or max(abs(prev-self.last)) > 2.e-6)):
            raise ValueError('Missing setpoint or stale command acknowledgement')
        limits = BUDGET.copy()
        # Precision steering, reduced acceleration in the local approach bands.
        rate_limit = .28 if cap > .9 else .08
        if cap < .9:
            limits[0] = .0085 if .46 <= cap < .50 or cap < .3 else .012
        if not phase:
            a = vector(proposal).copy()
            if abs(a).max() > 1.:
                raise ValueError('Normalized proposal out of range')
            if self.disable == 'all':
                a[:] = 0.
            elif self.disable:
                a[self.masks.index(self.disable)] = 0.
            self.origin = prev.copy()
            goal = a*SCALE
            goal[2:] += prev[2:]
            self.request = goal.copy()
            if gear and self.previous_gear and self.previous_gear != gear:
                if abs(prev[0]) > BUDGET[0]+1.e-6:
                    raise RuntimeError('Attempt to reverse under traction')
                self.confirm = 0
            self.gear = gear
            if gear:
                self.previous_gear = gear
                if self.confirm < 2:
                    self.confirm = self.confirm+1 if gear*goal[0] > .001 else 0
            self.locked = bool(gear and self.confirm < 2)
            self.opposite = bool(gear*goal[0] < 0.)
            if not gear:
                goal[:2] = 0.
            if self.opposite or self.locked:
                goal[0] = 0.
            self.delta = np.clip(goal-prev, -5*limits, 5*limits)
            self.slew = bool(abs(goal-prev-self.delta).max() > 1.e-6)
        fraction = (phase+1)/5.
        raw = self.origin + fraction*(self.request-self.origin)
        ramp = self.origin + fraction*self.delta
        lim = rate_limit if gear else 0.
        lo = np.array([-cap if gear < 0 else 0., -lim, -.05, -.15])
        hi = np.array([cap if gear > 0 else 0., lim, .52, .115])
        mech = np.asarray(measured, dtype=float)
        if mech.shape != (2,) or not np.isfinite(mech).all():
            raise ValueError('Missing servo measurement')
        lead = np.array([.009, .014])
        lo[2:] = np.maximum(lo[2:], mech - lead)
        hi[2:] = np.minimum(hi[2:], mech + lead)
        if self.locked:
            lo[0] = hi[0] = 0.
        projected = np.clip(ramp, lo, hi)
        out = prev + np.clip(projected-prev, -limits, limits)
        if np.any(lo > hi) or np.any(out < lo-1.e-6) or np.any(out > hi+1.e-6):
            raise RuntimeError('Incompatible cycle constraints')
        self.tick, self.last = tick, out.copy()
        return out, dict(raw=raw.tolist(), ramp=ramp.tolist(), projected=projected.tolist(),
                         lock=self.locked, opposite=self.opposite, slew=self.slew,
                         changed=bool(abs(raw-out).max() > 1.e-6))
