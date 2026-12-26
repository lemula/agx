"""Map-frame bite selection. Pure geometry, independent of ROS and actuators."""
from dataclasses import dataclass
from math import atan, isfinite, pi, tan
from statistics import median


@dataclass(frozen=True)
class Entry:
    x: float
    y: float
    yaw: float
    curl: float
    slope: float
    tick: int

    def line(self, north):
        return self.x - (north-self.y)*tan(self.yaw-pi/2)


def _band(profile, x):
    """Require support across the bucket, including both shoulders."""
    rows = [r for r in profile if abs(r.x-x) <= 1.11]
    if (len(rows) < 8 or rows[0].x > x-.70 or rows[-1].x < x+.70 or
            any(b.x-a.x > .61 for a, b in zip(rows, rows[1:]))):
        return None
    return rows


class EntryPlanner:
    """Choose a return gate from the post-cut survey, then refit at the gate."""

    def __init__(self):
        self.surveys = {}
        self.tracks = {}

    @staticmethod
    def _check(m, source):
        if m.face_source != source or m.face_tick != m.tick or not m.profile:
            raise RuntimeError('Missing current pile profile for '+source)
        last = -float('inf')
        for r in m.profile:
            if not (isfinite(r.x) and r.x > last and 1.95 <= r.toe_y <= 7. and
                    .24 < r.slope < 1.12 and .30 <= r.height <= 2.5):
                raise RuntimeError('Invalid pile profile')
            last = r.x

    def survey(self, m, source, cut_x):
        self._check(m, source)
        self.surveys[source] = tuple(m.profile)
        self.tracks.setdefault(source, []).append(cut_x)

    def gate(self, source, center, initial):
        if source not in self.surveys:
            return initial
        profile = self.surveys[source]
        scores = []
        for i in range(-51, 52):
            x = center + i/20.
            band = _band(profile, x)
            if not band:
                continue
            toes = [r.toe_y for r in band]
            toe = median(toes)
            spread = sum(abs(y-toe) for y in toes)/len(toes)
            # Prefer a high, even, protruding face. Stay off the most recent
            # wheel ruts when a comparably supported alternative exists.
            cover = sum(min(1.2, r.height) for r in band)/len(band)
            # Cutting a new lane with one wheel over an old spill strip
            # can yaw the vehicle under traction. Either clear the full
            # bucket width or re-enter the centre of a supported old cut.
            separation = min(abs(x-t) for t in self.tracks[source])
            rut = min(2.*separation, max(0., 2.55-separation))
            repeat = max(0., 1.-separation)
            recent = max(0., 1.-abs(x-self.tracks[source][-1]))
            score = (cover - (toe-2.2) - 2.*spread - .80*rut - .25*repeat
                     - .15*recent - .012*abs(x-center))
            # On steep recuts prefer a shoulder with one side clear of the disturbed central apron.
            if median(r.slope for r in band) >= .74:
                score += .32*min(1., abs(x-center)/2.5)
            scores.append((score, x))
        if not scores:
            raise RuntimeError('No supported entry across bucket width for '+source)
        return max(scores)[1]

    def monitor(self, m, source, entry):
        """Do not steer toward a moving face after committing to the cut."""
        self._check(m, source)
        band = _band(m.profile, entry.x)
        if not band or abs(median(r.toe_y for r in band)-entry.y) > .42:
            raise RuntimeError('Pile changed during approach')

    def refine(self, m, source, gate, center, toe_y):
        self._check(m, source)
        rows = _band(m.profile, gate)
        if not rows:
            raise RuntimeError('Insufficient support at entry gate')
        toe = median(r.toe_y for r in rows)
        if not isfinite(toe_y) or abs(toe_y-toe) > .42:
            raise RuntimeError('Pile face and blade ranges disagree')
        # Normal to the local toe in plan view. Project to the reachable
        # steering cone from this gate and keep the blade off the side wall.
        mean_x = sum(r.x for r in rows)/len(rows)
        cross = sum((r.x-mean_x)*(r.toe_y-toe) for r in rows)/sum((r.x-mean_x)**2 for r in rows)
        delta = max(-.010, min(.010, atan(cross)))
        run = toe_y-m.y
        x = max(center-2.59, min(center+2.59, gate-run*tan(delta)))
        slope = median(r.slope for r in rows)
        # Calibrated electric tilt-cylinder stroke. Roll back slightly on
        # steep, previously excavated faces, keeping both edges near grade.
        curl = max(-.0365, min(-.032, -.035 + .013*(slope-.66)))
        return Entry(x, toe_y, pi/2+atan((gate-x)/run), curl, slope, m.tick)
