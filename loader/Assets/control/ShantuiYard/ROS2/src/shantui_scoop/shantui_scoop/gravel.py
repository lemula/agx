"""Gravel-specific soft limits upstream of the unchanged hardware interlocks."""
from math import isfinite


class GravelControl:
    """One bite at 100 Hz. Traction and cylinder load have separate feedback."""

    def __init__(self, slope):
        if not isfinite(slope) or not .24 < slope < 1.12:
            raise ValueError('Invalid gravel slope')
        self.steep = slope >= .74
        self.probe_speed = .52 if self.steep else .41
        self.stress = self.loss = 0.
        self.engage_at = .12

    def observe(self, m, slip):
        # Rise promptly on sustained overload, decay slowly to avoid cycling.
        peak = max(abs(m.left_n)/105000., abs(m.right_n)/105000., abs(m.curl_n)/109000.)
        force = min(1., max(0., (peak-.84)/.16))
        spin = min(1., max(0., (slip-.12)/.22))
        self.stress += (.36 if force > self.stress else .06)*(force-self.stress)
        self.loss += (.45 if spin > self.loss else .08)*(spin-self.loss)

    def probe(self, penetration):
        # Do not ram a deeply recessed toe while waiting for force confirmation.
        v = self.probe_speed
        if self.steep and penetration > .26:
            v = min(v, max(.29, v-1.45*(penetration-.26)))
        return v*(1.-.65*max(self.stress, self.loss))

    def contact(self, penetration):
        self.engage_at = min(.12, max(0., .43-penetration))

    def limit(self, advance, rates):
        engage, feed, lift, curl = rates
        if self.steep:
            engage |= advance >= self.engage_at
            if advance < .60 and self.loss < .12:
                feed = min(self.probe_speed, feed+.10*min(1., (.60-advance)/.20))
                lift, curl = max(.031, lift), max(.030, curl)
        if max(self.loss, self.stress) > .14:
            engage = True
            feed = min(feed, .42*(1.-.85*max(self.loss, self.stress)))
            # Release the bite on slip. Avoid asking a saturated actuator
            # for a large extra stroke when traction loss and high force coincide.
            lift = min(max(lift, .038*self.loss), .052-.033*self.stress)
            curl = min(max(curl, .035*self.loss), .065-.040*self.stress)
        return engage, feed, lift, curl
